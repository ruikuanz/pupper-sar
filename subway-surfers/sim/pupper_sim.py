"""MuJoCo Pupper running the walking policy the game drives (sar_walk), jump slot included.

    PUPPER_XML=.../pupper_v3_complete.position.xml PUPPER_POLICY=.../default_policy.json \
        python3 sim/pupper_sim.py          # checks the reference against the golden files

The controller side is a port of pupper_gait_deploy/src/neural_controller.cpp (update())
and gait_reference.hpp, as sar_walk runs it (walk_controller.py): the default policy
(default_policy.json, md5 f43c95fa...), speed_cap 1.5, max_vx_forward/backward 1.5,
game buttons off, reference tricks on, max_body_angle 1.0 rad. It includes the
jump slot (compute_mixed_jump_reference_offset) and the reference-trick path
(/sar_walk/reference_trick: the table replaces the slot's and starts at once, refused
while a slot is busy).

The physics follows what the policy was trained on (pupper-mjlab): 4 ms Euler steps,
pyramidal cone, impratio 10, 2 solver iterations, 50 Hz control, kp 5.5 / kd 0.25 /
3 N m, joint frictionloss 0.125, soft contacts, foot priority.

Nothing here talks to a robot.
"""
from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path

import mujoco
import numpy as np

MONO = Path.home() / "pupperv3-monorepo"
MODEL_XML = Path(os.environ.get("PUPPER_XML", MONO / "ros2_ws/src/pupper_v3_description/description/"
                                "mujoco_xml/pupper_v3_complete.position.xml"))
POLICY_JSON = Path(os.environ.get("PUPPER_POLICY", MONO / "ros2_ws/src/neural_controller/launch/default_policy.json"))
JOINTS = ["leg_front_r_1", "leg_front_r_2", "leg_front_r_3", "leg_front_l_1", "leg_front_l_2",
          "leg_front_l_3", "leg_back_r_1", "leg_back_r_2", "leg_back_r_3", "leg_back_l_1",
          "leg_back_l_2", "leg_back_l_3"]
SPEED_CAP = 1.5        # sar_walk (walk_controller.WALK_SPEED_CAP)
MAX_BODY_ANGLE = 1.0   # rad: the controller's tilt e-stop


class Policy:
    """RTNeural dense stack: weights[0] is (in, out), ELU alpha 1."""

    def __init__(self, path=POLICY_JSON):
        d = json.loads(Path(path).read_text())
        self.meta = d
        self.layers = [(np.asarray(L["weights"][0], np.float32), np.asarray(L["weights"][1], np.float32),
                        L["activation"]) for L in d["layers"]]
        self.in_size = int(d["in_shape"][1])

    def __call__(self, x):
        h = np.asarray(x, np.float32)
        for W, b, act in self.layers:
            h = h @ W + b
            if act == "elu":
                h = np.where(h > 0, h, np.expm1(np.minimum(h, 0)))
            elif act == "tanh":
                h = np.tanh(h)
            elif act not in ("", None, "linear"):
                raise ValueError(act)
        return h


class GaitReference:
    """compute_gait_reference_offset() and compute_mixed_jump_reference_offset() (gait_reference.hpp)."""

    def __init__(self, g, default):
        self.n = int(g["n_samples"])
        self.freq = float(g["frequency"])
        self.blend_speed = float(g["blend_speed"])
        self.gallop_speed = float(g["gallop_speed"])
        self.gallop_mult = float(g["gallop_freq_mult"])
        self.dir_threshold = float(g["dir_threshold"])
        self.trot = np.asarray(g["trot_table"], float).reshape(self.n, -1)
        self.gallop = np.asarray(g["gallop_table"], float).reshape(self.n, -1)
        self.lift = np.asarray(g["lift_table"], float).reshape(self.n, -1) if g.get("lift_table") else None
        self.gallop_back = (np.asarray(g["gallop_back_table"], float).reshape(self.n, -1)
                            if g.get("gallop_back_table") else None)
        self.default = np.asarray(default, float)

    def mode(self, vx, yaw):
        if abs(vx) >= self.gallop_speed:
            return "fast"
        return "trot" if abs(vx) >= self.dir_threshold or self.lift is None else "lift"

    def offset(self, t, vx, vy, yaw):
        galloping = abs(vx) >= self.gallop_speed
        x = t * self.freq * (self.gallop_mult if galloping else 1.0)
        phase = x - math.trunc(x)
        translating = abs(vx) >= self.dir_threshold
        dir_signal = vx if translating else yaw
        pos = (phase if dir_signal >= 0.0 else -phase) * self.n
        pf = math.floor(pos)
        i0 = int(pf) % self.n
        i1 = (i0 + 1) % self.n
        a = pos - pf
        slow = self.trot if (translating or self.lift is None) else self.lift
        fast = self.gallop if (dir_signal >= 0.0 or self.gallop_back is None) else self.gallop_back
        table = fast if galloping else slow
        blend = min(max(math.sqrt(vx * vx + vy * vy + yaw * yaw) / self.blend_speed, 0.0), 1.0)
        return blend * (table[i0] * (1 - a) + table[i1] * a - self.default)

    def with_slot(self, slot: "Slot", t, vx, vy, yaw, slot_start):
        out = self.offset(t, vx, vy, yaw)
        t_in = t - slot_start
        if not (0.0 <= t_in < slot.active_s):
            return out
        pos = min(max(t_in / slot.playback_s, 0.0), 1.0) * slot.n
        pf = math.floor(pos)
        i0 = int(pf) % slot.n
        i1 = (i0 + 1) % slot.n
        a = pos - pf
        fade = min(max(min(t_in, slot.active_s - t_in) / slot.cross_fade_s, 0.0), 1.0)
        jump_off = slot.table[i0] * (1 - a) + slot.table[i1] * a - self.default
        return fade * jump_off + (1.0 - fade) * out


@dataclass
class Slot:
    """The controller's JumpSlot, as a reference trick leaves it."""
    playback_s: float
    active_s: float
    cross_fade_s: float
    table: np.ndarray            # n x 12 absolute joint angles
    busy_s: float = 1.0

    @property
    def n(self):
        return len(self.table)

    @staticmethod
    def from_message(data, busy_s=1.0):
        """The Float64MultiArray robot_io.load_reference makes: playback_s, active_s, cross_fade_s, rows."""
        n = (len(data) - 3) // 12
        if n <= 0 or len(data) != 3 + 12 * n:
            raise ValueError("expected 3 + n x 12 values")
        return Slot(float(data[0]), float(data[1]), float(data[2]),
                    np.asarray(data[3:], float).reshape(n, 12), max(busy_s, float(data[1])))


POSE_HIDE_FROM_POLICY = True


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


class PoseOffset:
    """A joint offset the controller adds to the policy's command (neural_controller.cpp, pose_offsets):
    message = down_s, hold_s, up_s, then 12 offsets (rad); eased in, held, eased out."""

    def __init__(self, down, hold, up, offsets, start):
        self.down, self.hold, self.up = float(down), float(hold), float(up)
        self.offsets = np.asarray(offsets, float)
        self.start = start
        self.total = self.down + self.hold + self.up

    @staticmethod
    def from_message(data, start):
        d = list(data)
        if len(d) != 15:
            raise ValueError("pose offset: expected 3 + 12 values")
        return PoseOffset(d[0], d[1], d[2], d[3:], start)

    def envelope(self, t) -> float:
        x = t - self.start
        if x <= 0.0 or x >= self.total:
            return 0.0
        if x < self.down:
            return smoothstep(x / self.down)
        if x < self.down + self.hold:
            return 1.0
        return 1.0 - smoothstep((x - self.down - self.hold) / self.up)


def wrap_to_pi(a):
    w = math.fmod(a + math.pi, 2 * math.pi)
    if w < 0:
        w += 2 * math.pi
    return w - math.pi


class HeadingHold:
    def __init__(self, hh):
        self.kp, self.clip = float(hh["kp"]), float(hh["clip"])
        self.yaw_th, self.walk_th = float(hh["yaw_threshold"]), float(hh["walk_threshold"])
        self.target, self.prev = 0.0, False

    def apply(self, heading, vx, vy, raw_yaw):
        active = abs(raw_yaw) < self.yaw_th and math.hypot(vx, vy) > self.walk_th
        if active and not self.prev:
            self.target = heading
        self.prev = active
        if not active:
            return raw_yaw
        return min(max(self.kp * wrap_to_pi(self.target - heading), -self.clip), self.clip)


@dataclass
class SimCfg:
    friction: float = 0.8
    act_latency: float = 0.016        # s, policy output -> motor (training: 16 ms)
    imu_lag_p: float = 0.5
    obs_noise: bool = True
    kp_scale: tuple = (1.0,) * 12
    torque_limit: tuple = (3.0,) * 12
    kd_scale: float = 1.0
    mass_scale: float = 1.0
    extra_mass: float = 0.0           # kg on the head
    com_x: float = 0.0
    seed: int = 0


def randomized(seed: int, base: SimCfg | None = None) -> SimCfg:
    """One robot out of the spread the walking-policy report used (falls-mujoco)."""
    r = np.random.default_rng(10_000 + seed)
    b = base or SimCfg()
    return replace(b, seed=seed, friction=float(r.uniform(0.4, 0.8)), act_latency=float(r.uniform(0.020, 0.040)),
                   kp_scale=tuple(r.uniform(0.85, 1.05, 12)), torque_limit=tuple(r.uniform(2.6, 3.0, 12)),
                   kd_scale=float(r.uniform(0.9, 1.2)), mass_scale=float(r.uniform(0.97, 1.12)),
                   com_x=float(r.uniform(-0.01, 0.01)), extra_mass=float(r.uniform(0.0, 0.15)))


def build_model(cfg: SimCfg):
    spec = mujoco.MjSpec.from_file(str(MODEL_XML))
    o = spec.option
    o.timestep = 0.004
    o.integrator = mujoco.mjtIntegrator.mjINT_EULER
    o.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    o.impratio = 10.0
    o.iterations = 2
    o.ls_iterations = 5
    o.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    for j in spec.joints:
        if j.name in JOINTS:
            j.frictionloss = 0.125
            j.armature = 0.0016
    for b in spec.bodies:
        if b.name and b.name != "world" and b.mass > 0 and cfg.mass_scale != 1.0:
            b.mass *= cfg.mass_scale
            b.inertia = [v * cfg.mass_scale for v in b.inertia]
    base = spec.body("base_link")
    if cfg.com_x:
        base.ipos = [base.ipos[0] + cfg.com_x, base.ipos[1], base.ipos[2]]
    if cfg.extra_mass > 0:
        eb = base.add_body(name="extra_mass", pos=[0.055, 0.0, 0.10])
        eb.mass = cfg.extra_mass
        eb.inertia = [1e-5] * 3
        eb.explicitinertial = True
    for g in spec.geoms:
        if g.conaffinity == 1 and g.contype == 0:
            g.condim = 3
            g.solimp = [0.015, 1.0, 0.031] + list(g.solimp[3:])
            g.friction = [0.8, 0.02, 0.01]
            if g.type == mujoco.mjtGeom.mjGEOM_SPHERE:   # the feet
                g.priority = 1
                g.friction = [cfg.friction, 0.02, 0.01]
        elif g.name == "floor":
            g.friction = [cfg.friction, 0.02, 0.01]
    return spec.compile()


@dataclass
class Sample:
    t: float
    height: float     # base_link above the floor, m
    tilt: float       # deg from upright
    yaw: float        # deg
    x: float
    y: float
    feet_down: int    # feet touching the floor
    cmd: tuple
    pitch: float = 0.0   # deg, nose down positive
    front: float = 0.0   # m: height of the front of the body (10 cm ahead of the centre)


class PupperSim:
    """One simulated Pupper with sar_walk running, already faded in and standing."""

    CONTROL_HZ = 50.0

    def __init__(self, cfg: SimCfg | None = None, policy: Policy | None = None):
        self.cfg = cfg or SimCfg()
        self.pol = policy or Policy()
        meta = self.pol.meta
        self.default = np.asarray(meta["default_joint_pos"], float)
        self.lo = np.asarray(meta["joint_lower_limits"], float)
        self.hi = np.asarray(meta["joint_upper_limits"], float)
        self.action_scale = float(meta["action_scale"])
        self.H = int(meta["observation_history"])
        self.off, o = {}, 0
        for c in meta["obs_spec"]["components"]:
            self.off[c["name"]] = o
            o += int(c["size"])
        self.F = o
        clip = meta["command_clip"]
        self.clip = (clip["vx"], clip["vy"], clip["wz"])
        self.gait = GaitReference(meta["gait_reference"], self.default)
        js = meta["jump_slot"]
        self.slot = Slot(float(js["playback_s"]), float(js["active_s"]), float(js["cross_fade_s"]),
                         np.asarray(js["jump_table"], float).reshape(-1, 12), float(js["busy_s"]))
        self.hold = HeadingHold(meta["heading_hold"])
        self.rng = np.random.default_rng(self.cfg.seed)
        self.m = build_model(self.cfg)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.qadr = np.array([m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in JOINTS])
        self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINTS])
        self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
        self.gyro_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "body_gyro")]
        self.quat_adr = m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, "body_quat")]
        self.feet = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE
                     and m.geom_conaffinity[g] == 1]
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        kp = float(meta["kp"]) * np.asarray(self.cfg.kp_scale)
        kd = float(meta["kd"]) * self.cfg.kd_scale * np.ones(12)
        tau = np.asarray(self.cfg.torque_limit)
        m.actuator_forcerange[self.act, 0] = -tau
        m.actuator_forcerange[self.act, 1] = tau
        m.actuator_gainprm[self.act, 0] = kp
        m.actuator_biasprm[self.act, 1] = -kp
        m.actuator_biasprm[self.act, 2] = -kd
        self.dt = m.opt.timestep
        self.decim = int(round(1.0 / self.CONTROL_HZ / self.dt))
        self.lat_steps = int(round(self.cfg.act_latency / self.dt))
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[0:3] = [0, 0, 0.16]
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[self.qadr] = self.default
        d.ctrl[self.act] = self.default
        mujoco.mj_forward(m, d)
        self.obs = np.zeros(self.H * self.F, np.float32)
        for i in range(self.H):
            self.obs[i * self.F + self.off["projected_gravity"] + 2] = -1.0
        self.pending = []
        self.k = 0
        self.t = 4.0            # the policy's clock (time since fade-in); the controller fades in over 4 s
        self.slot_start = math.inf
        self.pose: PoseOffset | None = None   # /sar_walk/pose_offset playing, if any
        self.prev_imu = None
        self.estop = False
        self.cmd = (0.0, 0.0, 0.0)
        self.desired_z = (0.0, 0.0, 1.0)   # /cmd_pose: world up, seen from the body
        self.trace: list[Sample] = []
        self.refused = 0
        # Stand for 2 s at a zero command: the robot is standing when the game starts.
        for _ in range(int(2.0 * self.CONTROL_HZ)):
            self.step()
        self.trace.clear()

    def quat(self):
        return self.d.sensordata[self.quat_adr:self.quat_adr + 4].copy()

    def tilt_deg(self):
        R = self.d.xmat[self.base].reshape(3, 3)
        return math.degrees(math.acos(max(-1.0, min(1.0, R[2, 2]))))

    def yaw(self):
        w, x, y, z = self.quat()
        return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def feet_down(self):
        n = 0
        touching = set()
        for i in range(self.d.ncon):
            c = self.d.contact[i]
            for g in (c.geom1, c.geom2):
                if g in self.feet and self.floor in (c.geom1, c.geom2):
                    touching.add(g)
        n = len(touching)
        return n

    # ------------------------------------------------------------------ the robot's inputs
    def send_speed(self, vx, vy, wz):
        self.cmd = (float(vx), float(vy), float(wz))

    def send_pose(self, pitch: float = 0.0, roll: float = 0.0):
        """/cmd_pose as the controller reads it: the world's up axis in the commanded body frame.
        pitch > 0 is nose down (rad)."""
        q = np.empty(4)
        mujoco.mju_euler2Quat(q, np.array([roll, pitch, 0.0]), "xyz")
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, q)
        self.desired_z = tuple(R.reshape(3, 3).T @ np.array([0.0, 0.0, 1.0]))

    def play_pose(self, data) -> bool:
        """/sar_walk/pose_offset: refused while one is still playing (as on the robot)."""
        if self.pose is not None and self.t < self.pose.start + self.pose.total:
            self.refused += 1
            return False
        self.pose = PoseOffset.from_message(data, self.t)
        return True

    def play_reference(self, data) -> bool:
        """/sar_walk/reference_trick: refused while a slot is busy (as on the robot)."""
        if math.isfinite(self.slot_start) and self.t <= self.slot_start + self.slot.busy_s:
            self.refused += 1
            return False
        self.slot = Slot.from_message(data, self.slot.busy_s)
        self.slot_start = self.t
        return True

    # ------------------------------------------------------------------ one control step (20 ms)
    def step(self):
        cfg = self.cfg
        if not self.estop:
            vx, vy, wz = self.cmd
            vx = min(max(vx, self.clip[0][0]), self.clip[0][1])
            vy = min(max(vy, self.clip[1][0]), self.clip[1][1])
            wz = min(max(wz, self.clip[2][0]), self.clip[2][1])
            u = self.pose.envelope(self.t) if self.pose is not None else 0.0
            if self.pose is not None and self.t >= self.pose.start + self.pose.total:
                self.pose = None
            if u > 0.0:
                vx = vy = wz = 0.0   # the controller stands the policy still while the legs bend
            vx = min(max(vx, -SPEED_CAP), SPEED_CAP)
            vy = min(max(vy, -SPEED_CAP), SPEED_CAP)
            if math.isfinite(self.slot_start) and self.t > self.slot_start + self.slot.busy_s:
                self.slot_start = math.inf
            q = self.quat()
            R = np.empty(9)
            mujoco.mju_quat2Mat(R, q)
            grav = R.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
            if -grav[2] < math.cos(MAX_BODY_ANGLE):
                self._estop()
            else:
                wz = self.hold.apply(self.yaw(), vx, vy, wz)
                ang = self.d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()
                jp = self.d.qpos[self.qadr] - self.default
                if u > 0.0 and POSE_HIDE_FROM_POLICY:
                    jp = jp - u * self.pose.offsets   # the policy sees the legs where it put them
                if cfg.obs_noise:
                    ang = ang + self.rng.uniform(-0.1, 0.1, 3)
                    grav = grav + self.rng.uniform(-0.05, 0.05, 3)
                    grav /= max(np.linalg.norm(grav), 1e-6)
                    jp = jp + self.rng.uniform(-0.05, 0.05, 12)
                imu_now = np.concatenate([ang, grav])
                imu = self.prev_imu if (self.prev_imu is not None and self.rng.random() < cfg.imu_lag_p) else imu_now
                self.prev_imu = imu_now
                o, f = self.obs, self.off
                o[f["base_ang_vel"]:f["base_ang_vel"] + 3] = imu[:3]
                o[f["projected_gravity"]:f["projected_gravity"] + 3] = imu[3:]
                o[f["command"]:f["command"] + 3] = (vx, vy, wz)
                o[f["desired_world_z"]:f["desired_world_z"] + 3] = self.desired_z
                o[f["joint_pos_rel"]:f["joint_pos_rel"] + 12] = jp
                o[f["gait_reference"]:f["gait_reference"] + 12] = self.gait.with_slot(
                    self.slot, self.t, vx, vy, wz, self.slot_start)
                np.clip(o, -100.0, 100.0, out=o)
                a = self.pol(o)
                self.obs = np.roll(o, self.F)
                la = a + (self.rng.uniform(-0.01, 0.01, 12).astype(np.float32) if cfg.obs_noise else 0)
                self.obs[f["last_action"]:f["last_action"] + 12] = la
                target = a * self.action_scale + self.default
                if u > 0.0:
                    target = target + u * self.pose.offsets
                target = np.clip(target, self.lo, self.hi)
                self.pending.append((self.k + self.lat_steps, target))
        for _ in range(self.decim):
            while self.pending and self.pending[0][0] <= self.k:
                _, tgt = self.pending.pop(0)
                if not self.estop:
                    self.d.ctrl[self.act] = tgt
            mujoco.mj_step(self.m, self.d)
            self.k += 1
        self.t += self.decim * self.dt
        p = self.d.xpos[self.base]
        R = self.d.xmat[self.base].reshape(3, 3)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[2, 0]))))
        self.trace.append(Sample(self.t, float(p[2]), self.tilt_deg(), math.degrees(self.yaw()), float(p[0]),
                                 float(p[1]), self.feet_down(), self.cmd, pitch, float(p[2] + 0.1 * R[2, 0])))

    def _estop(self):
        self.estop = True
        self.pending.clear()
        self.m.actuator_gainprm[self.act, 0] = 0.0
        self.m.actuator_biasprm[self.act, 1] = 0.0
        self.m.actuator_biasprm[self.act, 2] = -0.1
        self.d.ctrl[self.act] = 0.0


def check_golden(path: Path) -> float:
    """Worst error of GaitReference against pupper_gait_deploy/test/mixed_jump_golden.json."""
    g = json.loads(path.read_text())
    ref = GaitReference(g["gait_reference"], g["default_joint_pos"])
    worst = 0.0
    for c in g["cases"]:
        worst = max(worst, float(np.abs(ref.offset(c["t"], c["vx"], c["vy"], c["yaw"]) - c["expected"]).max()))
    js = g["jump_slot"]
    slot = Slot(js["playback_s"], js["active_s"], js["cross_fade_s"], np.asarray(js["jump_table"]).reshape(-1, 12))
    for c in g["slot_cases"]:
        out = ref.with_slot(slot, c["t"], c["vx"], c["vy"], c["yaw"], c["slot_start"])
        worst = max(worst, float(np.abs(out - c["expected"]).max()))
    return worst


if __name__ == "__main__":
    if len(sys.argv) > 1:
        print("worst error against", sys.argv[1], check_golden(Path(sys.argv[1])))
    s = PupperSim()
    print("standing: height %.3f m, tilt %.1f deg, %d feet down" % (s.trace and s.trace[-1].height or
          s.d.xpos[s.base][2], s.tilt_deg(), s.feet_down()))

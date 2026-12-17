"""Build the squat: a reference table the walking policy plays like its jump.

    python3 surfer/squat_reference.py               # writes surfer/references/squat.json
    python3 surfer/squat_reference.py --depth 16    # deeper: further into the jump's wind-up
    python3 surfer/squat_reference.py --ik --drop 0.045    # the old, kinematic squat

Pupper jumps by feeding its running walking policy a table of joint angles
(playback_s, active_s, cross_fade_s, then n rows of 12 absolute angles) on
/sar_walk/reference_trick. The controller hands the policy the table's offset
from the default pose as one of its observations (pupper_gait_deploy,
gait_reference.hpp); the policy decides what the legs do. A squat is the same
kind of table: ease down to a crouch, hold, ease back up.

Which crouch matters. The policy does not copy the table: it acts on what it
was trained to see, its gaits and its own jump. A crouch it has never seen is
ignored. On the robot (2026-11-29), the kinematic crouch below (every foot
4.5 cm straight up) made no visible squat at all, and the simulation agrees
(sim/moves_sim.py: 0.1 cm). So the squat is made of the jump's own wind-up,
where the body sinks before take-off: down along the jump's own rows to row
DEPTH_ROW, held there, then back up the same rows in reverse.

How deep (measured in simulation, 30 Nov, 30 robots each). The policy never
holds a crouch: it dips, and the deeper the dip the more it goes on into a
hop. Row 12 (the squat until 30 Nov): a 5.9 cm dip, then all four feet off
the floor for 0.16 s, and falls in sequences with a jump (on the robot it fell
over just after a squat). Row 9: a 4.1 cm dip, no hop worth the name (at most
a toe lifting), and no falls in 60 jump-then-squat runs. Row 8: 3.4 cm.

.. warning::
   A real squat (body held low for half a second) needs a policy trained on
   one. This table is the best the walking policy does: a quick, clean dip.
   On the robot (1 Dec) it bent into the wind-up but came up too soon, so the
   table now stays down for STAY_S = 0.70 s (was 0.30). Whether the policy
   follows the longer hold, or rises early anyway, is for the robot (or
   sim/moves_sim.py --tables) to show.

The kinematic squat (--ik) is kept: forward kinematics of each leg, and
inverse kinematics that moves every foot straight up toward the body by DROP_M
while keeping it under the same spot.

The leg geometry is the Pupper v3 MuJoCo model's (pupperv3-monorepo,
pupper_v3_description/description/mujoco_xml/pupper_v3_complete.xml): each
joint turns about its own z axis, and the feet are the model's foot sites.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent / "references" / "squat.json"
JUMP = Path(__file__).resolve().parent.parent / "pupper" / "references" / "jump.json"

# The squat from the jump's wind-up (the default).
DEPTH_ROW = 9       # of the jump's 100 rows: 0.08 s into the jump (12 hopped; see above)
DOWN_S = 0.25       # going down (the jump does it in 0.11 s)
STAY_S = 0.70       # staying down: 0.30 until 1 Dec looked like a bob into the jump's wind-up, not a squat
UP_S = 0.25         # coming back up

# The kinematic squat (--ik).
DROP_M = 0.045      # how far the body comes down (the hips stand 14 cm above the feet)
EASE_S = 0.25       # going down, and coming back up
HOLD_S = 0.50       # staying down
CROSS_FADE_S = 0.06  # the controller's blend at each end of the table (the jump's value)
SAMPLES = 100

# In the policy's joint order: front right, front left, back right, back left.
LEGS = ["front_r", "front_l", "back_r", "back_l"]
# Standing: the policy's default pose (default_policy.json, default_joint_pos).
STANDING = np.array([0.26, 0.0, -0.52, -0.26, 0.0, 0.52, 0.26, 0.0, -0.52, -0.26, 0.0, 0.52])
JOINT_LOW = np.array([-1.22, -0.42, -2.79, -2.51, -3.14, -0.71] * 2)
JOINT_HIGH = np.array([2.51, 3.14, 0.71, 1.22, 0.42, 2.79] * 2)

S = 0.7071068
# For each leg: (position, quaternion w x y z) of joints 1, 2, 3 in their parent, and the foot in link 3.
GEOMETRY = {
    "front_r": ([((0.075, -0.0835, 0.0), (S, S, 0, 0)), ((0, 0, 0), (S, 0, -S, 0)), ((0, -0.0494, 0.0685), (S, 0, S, 0))],
                (0.06231, -0.06216, 0.018)),
    "front_l": ([((0.075, 0.0835, 0.0), (S, -S, 0, 0)), ((0, 0, 0), (0, S, 0, -S)), ((0, -0.0494, 0.0685), (0, -S, 0, S))],
                (0.06231, 0.06216, 0.018)),
    "back_r": ([((-0.075, -0.0725, 0.0), (S, S, 0, 0)), ((0, 0, 0), (S, 0, -S, 0)), ((0, -0.0494, 0.0685), (S, 0, S, 0))],
               (0.06231, -0.06216, 0.018)),
    "back_l": ([((-0.075, 0.0725, 0.0), (S, -S, 0, 0)), ((0, 0, 0), (0, S, 0, -S)), ((0, -0.0494, 0.0685), (0, -S, 0, S))],
               (0.06231, 0.06216, 0.018)),
}


def rotation_from_quaternion(q) -> np.ndarray:
    w, x, y, z = np.array(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def rotation_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def transform(rotation: np.ndarray, position) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = rotation
    m[:3, 3] = position
    return m


def foot_position(leg: str, angles) -> np.ndarray:
    """Forward kinematics: the foot in the body frame (m), for one leg's three joint angles."""
    joints, foot = GEOMETRY[leg]
    m = np.eye(4)
    for (position, quaternion), angle in zip(joints, angles):
        m = m @ transform(rotation_from_quaternion(quaternion), position) @ transform(rotation_z(angle), (0, 0, 0))
    return (m @ np.array([*foot, 1.0]))[:3]


def inverse_kinematics(leg: str, target, guess, iterations: int = 200, tolerance: float = 1e-6) -> np.ndarray:
    """Joint angles that put the foot at target: Newton steps on a finite-difference Jacobian."""
    angles = np.array(guess, dtype=float)
    for _ in range(iterations):
        error = foot_position(leg, angles) - target
        if np.linalg.norm(error) < tolerance:
            break
        jacobian = np.zeros((3, 3))
        for k in range(3):
            step = np.zeros(3)
            step[k] = 1e-5
            jacobian[:, k] = (foot_position(leg, angles + step) - foot_position(leg, angles - step)) / 2e-5
        angles -= np.linalg.solve(jacobian.T @ jacobian + 1e-8 * np.eye(3), jacobian.T @ error)
    return angles


def crouch_pose(drop: float) -> np.ndarray:
    """The 12 joint angles with every foot `drop` m closer to the body than standing."""
    pose = []
    for i, leg in enumerate(LEGS):
        standing = STANDING[3 * i:3 * i + 3]
        target = foot_position(leg, standing) + np.array([0.0, 0.0, drop])
        angles = inverse_kinematics(leg, target, standing)
        miss = np.linalg.norm(foot_position(leg, angles) - target)
        if miss > 1e-3:
            raise ValueError(f"{leg} can't reach a {drop} m crouch (off by {1000 * miss:.1f} mm)")
        pose.extend(angles)
    pose = np.array(pose)
    if np.any(pose < JOINT_LOW) or np.any(pose > JOINT_HIGH):
        raise ValueError(f"a {drop} m crouch is outside the joint limits")
    return pose


def smoothstep(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * (3 - 2 * x)


def build(depth: int = DEPTH_ROW, down: float = DOWN_S, stay: float = STAY_S, up: float = UP_S) -> dict:
    """The squat from the jump's wind-up: down the jump's rows 0..depth, stay, back up them."""
    jump = np.array(json.loads(JUMP.read_text())["table"])
    if not 1 <= depth < len(jump) // 4:
        raise ValueError(f"depth must be a row of the wind-up (1 to {len(jump) // 4 - 1})")
    total = down + stay + up
    table = []
    for i in range(SAMPLES):
        t = total * i / (SAMPLES - 1)
        if t < down:
            u = smoothstep(t / down)
        elif t < down + stay:
            u = 1.0
        else:
            u = 1.0 - smoothstep((t - down - stay) / up)
        x = u * depth                       # a fractional row of the jump table
        lo = int(np.floor(x))
        hi = min(lo + 1, depth)
        row = jump[lo] + (x - lo) * (jump[hi] - jump[lo])
        table.append([round(float(a), 5) for a in row])
    return {
        "about": "A squat for the default walking policy: the jump's own wind-up (rows 0 to "
                 f"{depth} of pupper/references/jump.json), held, and back. Absolute joint angles in the "
                 "policy's joint order, played once through the jump slot. Built by surfer/squat_reference.py.",
        "depth_row": depth,
        "playback_s": total,
        "active_s": total,
        "cross_fade_s": CROSS_FADE_S,
        "table": table,
    }


def body_height(row) -> float:
    """How far the feet are below the body (m, the mean of the four), for one row of 12 angles."""
    return -float(np.mean([foot_position(leg, row[3 * i:3 * i + 3])[2] for i, leg in enumerate(LEGS)]))


def build_ik(drop: float = DROP_M, ease: float = EASE_S, hold: float = HOLD_S) -> dict:
    """The kinematic reference: stand -> crouch (ease) -> stay (hold) -> stand (ease)."""
    total = 2 * ease + hold
    table = []
    for i in range(SAMPLES):
        t = total * i / (SAMPLES - 1)
        down = min(t / ease, (total - t) / ease, 1.0)      # 0 standing .. 1 fully down
        smooth = down * down * (3 - 2 * down)
        # IK at every sample (not a blend of joint angles): the feet move straight up and down.
        table.append([round(float(a), 5) for a in crouch_pose(smooth * drop)])
    return {
        "about": "A squat for the default walking policy: joint angles (the policy's joint order), "
                 "played once over playback_s through the jump slot. Built by surfer/squat_reference.py.",
        "drop_m": drop,
        "playback_s": total,
        "active_s": total,
        "cross_fade_s": CROSS_FADE_S,
        "table": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--depth", type=int, default=DEPTH_ROW, help="row of the jump's wind-up to sink to (default %(default)s)")
    parser.add_argument("--ik", action="store_true", help="the kinematic squat instead (--drop, --ease, --hold)")
    parser.add_argument("--drop", type=float, default=DROP_M, help="--ik: m the body comes down (default %(default)s)")
    parser.add_argument("--ease", type=float, default=EASE_S, help="--ik: s going down, and coming up")
    parser.add_argument("--hold", type=float, default=HOLD_S, help="--ik: s staying down")
    args = parser.parse_args()
    reference = build_ik(args.drop, args.ease, args.hold) if args.ik else build(args.depth)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(reference))
    low = np.array(reference["table"][SAMPLES // 2])
    first = np.array(reference["table"][0])
    print(f"wrote {OUT}: {reference['playback_s']:.2f} s, body down {100 * (body_height(first) - body_height(low)):.1f} cm")
    print("standing :", np.round(first, 2).tolist())
    print("crouched :", np.round(low, 2).tolist())
    for i, leg in enumerate(LEGS):
        print(f"  {leg:8s} foot {np.round(foot_position(leg, first[3 * i:3 * i + 3]), 3).tolist()}"
              f" -> {np.round(foot_position(leg, low[3 * i:3 * i + 3]), 3).tolist()}")


if __name__ == "__main__":
    main()

"""The five moves, on the dog.

    game move (phone)      Pupper
    ---------------------  ---------------------------------------------------
    nothing                RUN      run in place, in one of three spots
    swipe left / right     SHUFFLE  sidestep one lane (LANE_SPACING_M)
    swipe up               JUMP     a quick bob: knees bend and spring back, feet stay down
    swipe down             SQUAT    knees bend a little, hold, come back up

Everything goes through the walking policy (the sar_walk controller,
pupper/walk_controller.py), which is what makes the moves fast enough for a
game: no controller switch, so no 4-second stand-up between moves.

  - RUN and SHUFFLE are speed commands. With no forward speed and a
    command of at least 0.1, the policy plays the *lift gait*: it steps in
    place (its own gait, one step cycle every 0.75 s). Running in place is a
    small *turn* that flips direction once a step cycle (JOG_WZ_DEG_S,
    RUN_SWITCH_S): the feet keep stepping, the nose swings a couple of degrees
    either side, and no sideways or forward speed is ever asked for (see
    "running in place" below for why). A shuffle is the same gait with a real
    sideways speed.
  - JUMP and SQUAT are *knee bends* (pose_offsets.py): the controller adds a
    small joint offset on top of the policy's command, eased in and out, and
    stands the policy still meanwhile. Pupper never leaves the floor: a real
    jump was hard on the joints and tipped it over once. A controller without
    the patch (pupper/controller/) gets the old reference tables instead
    (jump_reference.py, squat_reference.py), with their own timings below.
    During either one Pupper holds the heading it had when the move began
    (see "keeping its heading" below).

The timings below were measured on the simulated Pupper (sim/moves_sim.py: the
same policy, controller and physics it was trained in, 40 robots with the spread
of real ones). The game is told about a move so that its runner is in the air
(or down) at the same moment as the dog, not when the table is sent: the dog's
legs need a few tenths of a second to wind up first.

Surfer is a state machine with a clock: tick() runs
50 times a second, sends one speed command, and moves on when a phase is over.
It never sleeps, so it never blocks the server (or the stop button).

Signs are the robot's: +vy is LEFT, +wz is counter-clockwise (a left turn).
Lanes are the game's: 0 left, 1 centre, 2 right.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Callable

import pose_offsets
import squat_reference
from policy import Timing

# --- the three spots ----------------------------------------------------------
LANE_SPACING_M = 0.25   # m between two lanes on the floor
SHUFFLE_VY = 0.40       # m/s sideways during a shuffle (the policy's cap is 0.5)
SHUFFLE_S = 0.80        # s one shuffle takes: LANE_SPACING_M / SHUFFLE_VY, plus getting going
# Tune SHUFFLE_S on the floor: put tape at the three spots, shuffle left and
# right a few times, and change it until Pupper lands on the tape.

SHUFFLE_RAMP_S = 0.15   # s to ease the sideways speed in and out (sim: 15% less bounce)

# --- running in place ---------------------------------------------------------
# Why a twist and not a sideways sway. Until 1 Dec running in place was a sideways
# speed (RUN_VY) flipping left and right. On the robot that crept back and to the
# right however it was tuned, and nothing can see the creep to undo it: without
# the camera (--hold) Pupper does not know where it stands. Two reasons, both in
# the controller (pupper_gait_deploy command_filter.hpp, gait_reference.hpp):
#   - a sideways speed is an order to move. Any difference between how well the
#     policy steps left and steps right adds up, every cycle, into drift.
#   - with no forward speed the stepping reference plays forwards or backwards
#     by the sign of the turn command, and while Pupper walks sideways the
#     controller's heading hold writes that turn from the IMU's wobble. So the
#     step pattern flipped direction at random, many times a second.
# A turn in place asks for zero sideways and zero forward speed, so the policy
# holds its position (that is what it was trained to do with a turn-only command),
# and the stepping reference flips exactly once per swing. The left-right
# difference now shows up as heading, which the IMU measures: the twist is steered
# around the heading the game started with (JOG_KP), so it cannot creep round.
JOG = "twist"           # "twist" (default) or "sway" (the old sideways speed, kept to compare on the robot)
JOG_WZ_DEG_S = 7.0      # deg/s: 0.12 rad/s, over the 0.1 where the lift gait is fully on
JOG_KP = 1.5            # deg/s per degree off the twist's heading (the controller's own hold gain)
RUN_SWITCH_S = 0.75     # s between flips: one step cycle each way, so Pupper steps instead of wiggling.
RUN_RAMP_S = 0.30       # sway: s to swing from +RUN_VY to -RUN_VY, and to ease back in after a move
JOG_TWIST_DEG = JOG_WZ_DEG_S * RUN_SWITCH_S / 2   # 2.6 degrees either side of straight ahead
# The sway (JOG = "sway"):
RUN_VY = 0.08           # m/s: still steps (57% of the time in sim) with 35% less sway than 0.10
# Until 30 Nov: 0.12 m/s flipped every 0.4 s, out of step with the gait: in simulation it swayed and wandered
# twice as far (10 cm in 5 s against 5 cm).

# --- jump (the bob) and squat ---------------------------------------------------
# Stand still for SETTLE_S, send the move, leave the legs alone while it plays
# and for RECOVER_S after. The peak is the moment the game's runner is shown up
# (or down), from the moment the move is sent: for the bob, when it springs back
# up (measured in simulation, sim/moves_sim.py); for the squat, the middle of
# the hold, LEG_LAG_S after the controller gets there (measured: 0.50 s for the
# 0.20 s + 0.40 s / 2 knee bend).
JUMP_SETTLE_S = 0.10
JUMP_RECOVER_S = 0.15
JUMP_APEX_S = 0.26
SQUAT_SETTLE_S = 0.10
SQUAT_RECOVER_S = 0.15
LEG_LAG_S = 0.10
_SQUAT = pose_offsets.BENDS["squat"]
SQUAT_LOW_S = _SQUAT.down_s + _SQUAT.hold_s / 2 + LEG_LAG_S
# The old reference tables, for a controller without pose offsets. The controller
# refuses a new table for 1.0 s after the last one started, so playback + recover
# + settle must stay above 1.0 there. The squat table's peak is the middle of its
# hold (squat_reference.DOWN_S, STAY_S); the policy reaches the bottom about 0.03 s
# after the table does (sim: 0.28 s for the 0.25 s way down).
TABLE_TIMING = {   # name: (settle, recover, peak)
    "jump": (0.0, 0.30, 0.48),     # the trained jump at 0.6: top of the jump
    "squat": (0.10, 0.20, squat_reference.DOWN_S + squat_reference.STAY_S / 2 + 0.03),
}
# The game's runner jumps for SHOW_S, centred on the peak. It ducks for as long
# as the dog stays down: the hold, plus SHOW_EASE_S for the runner's own way down
# and up (it is fully down for the middle 70% of the time it is told).
SHOW_S = 0.6
SHOW_EASE_S = 0.3


def move_timing(name: str, poses: bool) -> tuple[float, float, float]:
    """(settle, recover, peak) of the jump or squat, for knee bends (poses) or the old tables."""
    if not poses:
        return TABLE_TIMING[name]
    if name == "jump":
        return JUMP_SETTLE_S, JUMP_RECOVER_S, JUMP_APEX_S
    return SQUAT_SETTLE_S, SQUAT_RECOVER_S, SQUAT_LOW_S


def show_seconds(name: str, poses: bool) -> float:
    """How long the game's runner is told the move lasts: in the air for a jump, down for a squat."""
    if name == "jump":
        return SHOW_S
    hold = _SQUAT.hold_s if poses else squat_reference.STAY_S
    return max(SHOW_S, hold + SHOW_EASE_S)

# --- keeping its heading (the IMU) --------------------------------------------
# The walking controller holds a heading of its own, but only while it is told
# to walk (a sideways or forward speed over 0.05 m/s): it captures the heading
# when the hold engages and steers the policy's turn command back to it. For a
# jump or a squat Pupper is sent zero speed (and a knee bend zeroes the command
# inside the controller too), so the hold lets go: nothing at all pushed back
# while the jump turned Pupper, and on landing the hold re-engaged on whatever
# way Pupper then faced. Only then did turn_back() below swing it back: the
# "turns during the jump, corrects after landing" seen on the robot (1 Dec).
#
# So during a jump or squat Pupper holds the heading it had when the move began
# (hold_trick_heading): the same law as the controller's own hold (turn =
# HEADING_KP x error), sent as the turn command, with no forward or sideways
# speed. Facing the same way it sends exactly zero; it only ever pushes against
# a turn, never starts one. It is the closed loop the policy was trained against
# while walking. With the knee-bend patch the controller zeroes every command
# during the bend, so there it does nothing; the bob keeps its feet on the
# floor. It is the table jump (no patch) that needs it.
#
# Between moves Pupper also remembers the heading it started the game with and
# turns back to it while shuffling (and the twist above is steered around it).
# Inside the deadband a shuffle sends no turn, and the controller's own hold
# takes over from there.
HEADING_KP = 1.5           # deg/s of turn per degree off the heading (the controller's hold: kp 1.5)
HEADING_DEADBAND_DEG = 4.0
HEADING_MIN_DEG_S = 6.0    # the controller treats a turn under 0.1 rad/s (5.7 deg/s) as no turn
HEADING_MAX_DEG_S = 30.0
TRICK_DEADBAND_DEG = 1.0   # jump/squat: closer than this to the heading it began with, no turn at all (IMU noise)

# --- holding the spot with the camera (off unless --hold) ----------------------
# When Pupper sees the game's frame it knows where it stands (screen_finder.py).
# Then a shuffle ends where the lane really is, not after a fixed time, and
# running in place steers back to the spot.
KP_LANE = 2.0           # m/s of sideways speed per m of error
HOLD_VY_MAX = 0.30      # m/s
LANE_TOLERANCE_M = 0.04
KP_DISTANCE = 1.0       # m/s forward per m too far from the screen
HOLD_VX_MAX = 0.15
DISTANCE_TOLERANCE_M = 0.06
KP_YAW = 1.0            # deg/s of turn per degree of facing error
YAW_DEADBAND_DEG = 6.0
YAW_MAX_DEG_S = 25.0
SHUFFLE_TIMEOUT = 1.8   # x SHUFFLE_S: give up steering to the lane after this long


def ramp(t: float, total: float, ramp_s: float) -> float:
    """0..1: eased up over the first ramp_s of total, down over the last ramp_s (1 throughout if ramp_s is 0)."""
    if ramp_s <= 0.0:
        return 1.0
    return max(0.0, min(1.0, t / ramp_s, (total - t) / ramp_s))


def run_vy(elapsed: float) -> float:
    """Running in place: +RUN_VY for RUN_SWITCH_S, then -RUN_VY, swinging across over RUN_RAMP_S."""
    phase = elapsed % (2.0 * RUN_SWITCH_S)
    sign = 1.0 if phase < RUN_SWITCH_S else -1.0
    into = phase if phase < RUN_SWITCH_S else phase - RUN_SWITCH_S   # time since the last flip
    if RUN_RAMP_S > 0.0 and elapsed >= RUN_SWITCH_S and into < RUN_RAMP_S:
        return sign * RUN_VY * (2.0 * into / RUN_RAMP_S - 1.0)
    return sign * RUN_VY


def twist(elapsed: float) -> tuple[float, float]:
    """Running in place (JOG "twist"), on the game's clock: (turn in deg/s, heading offset in deg).

    The heading swings like a triangle wave between -JOG_TWIST_DEG and +JOG_TWIST_DEG around
    the heading the game started with. It starts straight ahead, turning left, and turns
    round every RUN_SWITCH_S. The turn is the triangle's slope, +-JOG_WZ_DEG_S.
    """
    period = 2.0 * RUN_SWITCH_S
    u = ((elapsed + 0.5 * RUN_SWITCH_S) % period) / period   # 0.25 at the start: straight ahead, turning left
    if u < 0.5:
        return JOG_WZ_DEG_S, JOG_TWIST_DEG * (4.0 * u - 1.0)
    return -JOG_WZ_DEG_S, JOG_TWIST_DEG * (3.0 - 4.0 * u)


class State(Enum):
    IDLE = 0      # not playing: silent, so the joystick still works
    RUN = 1       # running in place, ready for a move
    SHUFFLE = 2   # changing lane
    JUMP = 3
    SQUAT = 4


@dataclass
class Position:
    """Where Pupper stands, from the game's frame in its camera."""

    left: float       # m to the left of the frame's centre line (+ is Pupper's left)
    distance: float   # m in front of the screen
    facing_right_deg: float  # degrees Pupper is turned clockwise away from square-on


def clamp(value: float, limit: float) -> float:
    return max(-limit, min(limit, value))


class Surfer:
    def __init__(self, robot, emit: Callable[[dict], None], hold: bool = False, jog: str = JOG):
        """robot: send_speed(vx, vy, wz_deg), play_move(name), move_seconds(name),
        uses_poses() and yaw_deg() (robot_io.py). emit: called with each move's
        message for the game, the moment the move starts. hold: steer to the
        lane with the camera (Position) instead of by the clock. jog: how to run
        in place, "twist" or "sway" (see JOG)."""
        if jog not in ("twist", "sway"):
            raise ValueError(f"jog must be 'twist' or 'sway', not {jog!r}")
        self.robot = robot
        self.emit = emit
        self.hold = hold
        self.jog = jog
        self.state = State.IDLE
        self.lane = 1
        self.since = 0.0          # when the current state began
        self.sent_table = False   # jump/squat: has the table been sent yet?
        self.direction = 0        # shuffle: +1 left, -1 right
        self.came_from = 1        # shuffle: the lane it left
        self.home: Position | None = None  # where the centre lane is (set when a game starts)
        self.heading: float | None = None  # IMU heading at the start of the game (degrees)
        self.trick_heading: float | None = None  # IMU heading when the current jump/squat began
        self.show: tuple[float, dict] | None = None  # (when, message): the game hears of a trick then
        self.run_clock = 0.0      # when the game began: the run-in-place sway keeps this one rhythm
        self.last_run_tick = 0.0  # twist: the last tick spent running in place (its clock stands still during moves)

    # -------------------------------------------------------------- timing
    def timing(self) -> Timing:
        """How long the moves take, for the policy: when must it decide?"""
        poses = self.poses()
        jump, squat = move_timing("jump", poses), move_timing("squat", poses)
        return Timing(
            shuffle_s=SHUFFLE_S,
            jump_lead_s=jump[0] + jump[2],
            squat_lead_s=squat[0] + squat[2],
        )

    def poses(self) -> bool:
        uses = getattr(self.robot, "uses_poses", None)
        return bool(uses()) if uses else True

    # -------------------------------------------------------------- start, stop
    def start(self, now: float) -> None:
        """Begin a game: this spot is the centre lane."""
        self.state, self.since, self.lane, self.home = State.RUN, now, 1, None
        self.run_clock = self.last_run_tick = now
        self.heading = None   # taken on the first tick, from the IMU

    def stop(self) -> None:
        """Stand still. (One zero command: after that, IDLE says nothing.)"""
        if self.state != State.IDLE:
            self.robot.send_speed(0.0, 0.0, 0.0)
        self.state = State.IDLE
        self.show = None

    @property
    def lanes(self) -> tuple[int, ...]:
        """The lane(s) the runner on screen is in: two of them during a shuffle."""
        return (self.came_from, self.lane) if self.state == State.SHUFFLE else (self.lane,)

    @property
    def free(self) -> bool:
        """Can a new move start right now?"""
        return self.state == State.RUN

    # -------------------------------------------------------------- the moves
    def begin(self, move: str, now: float) -> bool:
        """Start one of the moves. Returns False if it can't start (busy, or no lane there)."""
        if not self.free or move == "run":
            return False
        if move in ("left", "right"):
            target = self.lane + (-1 if move == "left" else 1)
            if not 0 <= target <= 2:
                return False
            self.came_from, self.lane = self.lane, target
            self.direction = 1 if move == "left" else -1
            self.state = State.SHUFFLE
            # The game's runner starts across now, and takes as long as the dog does.
            self.emit({"type": "move", "move": move, "duration": SHUFFLE_S, "lane": self.lane})
        elif move in ("jump", "squat"):
            self.state = State.JUMP if move == "jump" else State.SQUAT
            self.sent_table = False
            self.trick_heading = self.robot.yaw_deg()   # held until the move is over (None: taken on the first tick)
        else:
            return False
        self.since = now
        return True

    def target_left(self) -> float:
        """Where the current lane is, in m left of the screen's centre line."""
        home = self.home.left if self.home else 0.0
        return home + (1 - self.lane) * LANE_SPACING_M

    def steer(self, position: Position | None) -> tuple[float, float, float] | None:
        """(vx, vy, wz_deg) that brings Pupper back to its spot, or None without a position."""
        if not self.hold or position is None:
            return None
        if self.home is None:
            self.home = position
        error = self.target_left() - position.left
        vy = clamp(KP_LANE * error, HOLD_VY_MAX) if abs(error) > LANE_TOLERANCE_M else 0.0
        too_far = position.distance - self.home.distance
        vx = clamp(KP_DISTANCE * too_far, HOLD_VX_MAX) if abs(too_far) > DISTANCE_TOLERANCE_M else 0.0
        facing = position.facing_right_deg
        wz = clamp(KP_YAW * facing, YAW_MAX_DEG_S) if abs(facing) > YAW_DEADBAND_DEG else 0.0
        return vx, vy, wz

    def turn_back(self) -> float:
        """wz (deg/s) that turns Pupper back to the heading it started the game with, from the IMU."""
        yaw = self.robot.yaw_deg()
        if yaw is None:
            return 0.0
        if self.heading is None:
            self.heading = yaw
        error = self.heading - yaw          # + : turned clockwise, so turn left (+wz)
        if abs(error) <= HEADING_DEADBAND_DEG:
            return 0.0
        wz = clamp(HEADING_KP * error, HEADING_MAX_DEG_S)
        return wz if abs(wz) >= HEADING_MIN_DEG_S else (HEADING_MIN_DEG_S if wz > 0 else -HEADING_MIN_DEG_S)

    def back_to_run(self, now: float) -> None:
        """A move is over: running in place again. The twist carries on from where the move cut in
        (its clock stood still meanwhile, as Pupper's heading did), so even without the IMU it stays
        centred; the sway keeps the game's own rhythm."""
        if self.jog == "twist":
            self.run_clock += now - self.last_run_tick   # the next tick follows on from the last one in RUN
        self.state, self.since = State.RUN, now

    def jog_turn(self, elapsed: float) -> float:
        """wz (deg/s) for running in place: the twist, steered around the game's starting heading (IMU)."""
        turn, offset = twist(elapsed)
        wz = turn
        yaw = self.robot.yaw_deg()
        if yaw is not None:
            if self.heading is None:
                self.heading = yaw
            wz += JOG_KP * (self.heading + offset - yaw)
        return clamp(wz, HEADING_MAX_DEG_S)

    def hold_trick_heading(self) -> float:
        """wz (deg/s) during a jump or squat: push back against any turn, toward the heading it began with."""
        yaw = self.robot.yaw_deg()
        if yaw is None:
            return 0.0
        if self.trick_heading is None:
            self.trick_heading = yaw
        error = self.trick_heading - yaw    # + : turned clockwise, so push left (+wz)
        if abs(error) <= TRICK_DEADBAND_DEG:
            return 0.0
        return clamp(HEADING_KP * error, HEADING_MAX_DEG_S)

    def tick(self, now: float, position: Position | None = None) -> None:
        """Run 50 times a second: send this moment's speed command."""
        if self.state == State.IDLE:
            return
        if self.show and now >= self.show[0] - 1e-6:
            self.emit(self.show[1])
            self.show = None
        elapsed = now - self.since
        vx = vy = wz = 0.0
        steer = self.steer(position)
        # Without the camera's view of the screen, the IMU keeps Pupper facing the way it started.
        turn = self.turn_back() if steer is None and self.state in (State.RUN, State.SHUFFLE) else 0.0

        if self.state == State.RUN:
            # Stepping without going anywhere. The rhythm never restarts after a move: restarting it
            # always began the same way, so a busy game drifted that way (0.6 m of sideways command in
            # 20 s with the sway). The sway eases back in after a move; the twist's 7 deg/s needs no easing.
            if self.jog == "twist":
                wz = self.jog_turn(now - self.run_clock)     # no forward, no sideways speed
                self.last_run_tick = now
            else:
                ease = min(1.0, elapsed / RUN_RAMP_S) if RUN_RAMP_S > 0 else 1.0
                vy = run_vy(now - self.run_clock) * ease
                wz = turn
            if steer and any(steer):
                vx, vy, wz = steer

        elif self.state == State.SHUFFLE:
            if steer:
                error = self.target_left() - position.left
                done = abs(error) <= LANE_TOLERANCE_M and elapsed >= 0.5 * SHUFFLE_S
                vx, vy, wz = steer[0], clamp(KP_LANE * error * 2.0, SHUFFLE_VY), steer[2]
                if done or elapsed >= SHUFFLE_TIMEOUT * SHUFFLE_S:
                    self.back_to_run(now)
            else:
                vy = self.direction * SHUFFLE_VY * ramp(elapsed, SHUFFLE_S, SHUFFLE_RAMP_S)
                wz = turn
                if elapsed >= SHUFFLE_S:
                    self.back_to_run(now)
                    vy = 0.0

        else:  # JUMP or SQUAT: no forward or sideways speed, the heading held; send the move once, wait for it
            name = "jump" if self.state == State.JUMP else "squat"
            wz = self.hold_trick_heading()
            settle, recover, peak = move_timing(name, self.poses())
            seconds = self.robot.move_seconds(name)
            if not self.sent_table and elapsed >= settle:
                self.robot.play_move(name)
                self.sent_table = True
                # The runner on screen is up (or down) when the dog is: show_seconds() around the peak, or
                # from now if that is sooner.
                start = max(0.0, peak - 0.5 * show_seconds(name, self.poses()))
                duration = 2.0 * (peak - start)
                self.show = (now + start, {"type": "move", "move": name, "duration": round(duration, 3), "lane": self.lane})
            if elapsed >= settle + seconds + recover:
                self.back_to_run(now)

        self.robot.send_speed(vx, vy, wz)

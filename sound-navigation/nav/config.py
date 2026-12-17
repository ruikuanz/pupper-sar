"""Every number of the demo, in one place.

The defaults below are the demo. config/demo.yaml overrides them, section by
section, so a number changed for the room lives in that file and nowhere else.
Unknown keys in the file are an error: a mistyped name must not be ignored
silently on demo day.

Angles are degrees in the file and in these classes (people read them);
nav/ converts to radians where it does the maths.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).resolve().parent.parent / "config" / "demo.yaml"


@dataclass
class Course:
    """The room as laid out on the demo floor, measured along the line from the start mark (metres).

    The survivor's place (cover_near, length) is for the simulation, the live view (tools/pupper watch) and the cues
    for people only. Navigation never reads it: Pupper finds the survivor by sound and sight
    (tests/test_mission.py checks this). It reads refix_at, and throw_from/throw_to only when
    gauntlet.team_signal is off."""
    length: float = 5.10            # Pupper's body centre when it stands in front of the cover (simulation, goto)
    # The first 2 m are open floor: terrain agility walks around anything in the way (mode "avoid").
    refix_at: float = 2.00          # second listen: not before this
    throw_from: float = 3.00        # throw window, by Pupper's body centre
    throw_to: float = 5.00
    cover_near: float = 5.52        # cover, near face: the survivor (5.97 m, measured 29 Nov) is 0.45 m behind it
    cover_width: float = 1.20
    thrower_along: float = 4.00     # throwers stand level with this
    thrower_side: float = 3.00      # and this far either side of the line


@dataclass
class Sound:
    """What the sound module is taken to give (see robot/sound_adapter.py)."""
    moe_deg: float = 5.0            # its margin of error, as given: about +-5 degrees
    # Since 2026-11-30 Pupper sets off on ONE bearing (step and listen, `seek`). min_bearings is how many must
    # agree, heard at its stops, before it commits to its line and walks on without stepping.
    min_bearings: int = 3           # bearings that must agree before Pupper commits to its line
    spread_deg: float = 15.0        # they agree if they are within this of one another
    window_s: float = 30.0          # bearings older than this are forgotten (one bearing per call)
    # 0 since 30 Nov evening: every bearing above the script's RMS threshold is acted on; the dji checks only label it
    min_confidence: float = 0.0     # bearings reported with less confidence are logged, not used (0 = use all)
    still_s: float = 0.6            # Pupper must have stood still this long for a bearing to count
    no_sound_after_s: float = 20.0  # say "I can't hear anyone yet"
    turn_after_s: float = 60.0      # then turn a quarter and listen again


@dataclass
class Seek:
    """Step and listen (2026-11-30): from the first usable bearing Pupper turns toward it and walks a short
    step, stops, listens, takes the new bearing into what it believes, and steps again, until min_bearings
    agree (sound.spread_deg) or it has taken max_steps. Before, it stood still until two bearings agreed (or
    12 s after one), then turned and listened once more: in the room two good bearings in a row often
    never came, and it stood there."""
    step_m: float = 0.3             # m walked toward the voice between two listens (about 2 s of walking)
    listen_s: float = 6.0           # s standing still to listen at most (the survivor calls every 5 s); ends at the first good bearing
    # 30 Nov evening, from the live demo: the search had too many stages and stops to follow the voice. Now
    # (until_told) Pupper only listens, turns to what it heard, walks step_m, and does it again, for as long as
    # the run lasts. It never commits to a line by itself (no relisten stops, no second listen at 2 m). It stops
    # stepping while dodging is armed (gauntlet.stand_for_throws), and for good on `pupper straight` (it then
    # walks straight on, stopping for the cover) or `found` / `end`. False: the step-and-listen of 30 Nov
    # afternoon, which commits after sound.min_bearings agree or max_steps.
    until_told: bool = True
    blend: float = 1.0              # weight of the newest bearing (1.0: turn fully to what it just heard)
    accept_deg: float = 45.0        # further than this from where it is heading a bearing is an echo, unless it repeats
    max_steps: int = 6              # until_told false only: then it commits to its line anyway


@dataclass
class Dji:
    """How robot/sound_node.py starts the script sound-localization/localize_angle.py.

    Every value is passed to it on its command line; the defaults are the script's own defaults.
    """
    script: str = "sound-localization/localize_angle.py"   # relative to sound-navigation/
    python: str = "python3"         # the interpreter that has numpy and sounddevice (on the Pupper: system python3)
    device: str = "pulse"           # through PipeWire, shared with Gemini; "" = its auto-select (a name with "DJI" or "Wireless Mic Rx"); or an index or name part
    rate: int = 48000
    width_mm: float = 120.0         # left/right spacing of the transmitters, CH1-CH2 and CH3-CH4
    height_mm: float = 234.0        # front/back spacing, CH1-CH3 and CH2-CH4
    threshold: float = 0.01         # RMS (0..1, all four channels) a sound must reach to be located
    frame_seconds: float = 0.35
    deadband_samples: float = 1.5
    # Checks made on its numbers (robot/dji_bearing.py): a bearing failing one gets a lower confidence (logged;
    # rejected only when sound.min_confidence is above it)
    fit_low: float = 0.5            # fit magnitude is cos(elevation); the script warns below 0.15, the course never goes below 0.8
    fit_high: float = 1.25          # the script's own limit
    caution_confidence: float = 0.3  # confidence of a bearing whose fit is outside fit_low..fit_high
    max_residual_samples: float = 6.0  # |CH4 - (CH2 + CH3)| above this: a pair is wrong, confidence 0 (tuned on the Pupper, 29 Nov)
    restart_s: float = 3.0          # if the script exits (receiver unplugged), start it again after this


@dataclass
class Orient:
    turn_rate: float = 0.8          # rad/s, in place
    min_rate: float = 0.25          # rad/s: slower than this the legs do not turn
    gain: float = 2.0               # 1/s
    done_deg: float = 5.0           # the quarter turn when nothing is heard
    timeout_s: float = 14.0         # a quarter turn, or the turn at the start of a step, gives up after this


@dataclass
class Walk:
    # Commanded speeds. Both are 0.30 because that is the one speed the legs' real speed has been measured
    # at (see reckon.forward_factor): on the floor Pupper then moves at about 0.16 m/s.
    cruise: float = 0.30            # m/s commanded in zone 1
    gauntlet: float = 0.30          # m/s commanded in zone 2
    look_ahead: float = 1.0         # m: aim at the point this far ahead on the line
    max_off_line_deg: float = 25.0  # never point further than this from the line to get back to it
    yaw_gain: float = 1.5           # 1/s
    max_yaw_rate: float = 0.6       # rad/s
    turn_in_place_deg: float = 35.0  # heading error beyond which it stops walking and turns
    min_forward: float = 0.10       # m/s while walking and turning at once
    brake_s: float = 0.5            # s of zero commands when stopping, before going silent
    # Since 2026-11-30 Pupper never walks around anything and never walks backwards: terrain agility only
    # reports, and a tall thing in the lane stops Pupper for good (gauntlet.obstacle_stop_range).


@dataclass
class Reckon:
    """Position from the commands the legs were sent. Calibrate the factors on the demo floor."""
    # MEASURED ONCE, 2026-11-26, on our demo floor: 0.80 m in 5 s from standing with 0.30 m/s commanded.
    # Re-measure over 4 m at walk.cruise before trusting any distance (README, "First time on the robot").
    forward_factor: float = 0.53    # actual / commanded, forwards, at the speeds above
    sideways_factor: float = 0.53   # not measured: taken to be the same
    lag_s: float = 0.2              # the legs follow a command about this late


@dataclass
class Refix:
    enabled: bool = True
    min_bearings: int = 1           # the survivor calls twice; one good bearing is enough
    gather_s: float = 2.5           # after the first bearing, wait this long for the second
    accept_deg: float = 20.0        # a bearing further than this from where the survivor should be is an echo
    timeout_s: float = 6.0          # nothing heard: keep the old line


@dataclass
class Relisten:
    """Listening stops on the way (2026-11-29): Pupper turns toward the voice as it goes.

    Every `every_m` along the line it stands for `stop_s` and listens (bearings only count while it stands
    still, and it says nothing so its own voice is not heard). A voice within `accept_deg` of the line turns
    the line toward it, by at most `max_change_deg` a stop. Not during a dodge or the team's throws,
    and not once the cover is seen (it homes on the cover then)."""
    enabled: bool = True
    every_m: float = 1.0            # m along the line between stops (about 6 s of walking)
    stop_s: float = 6.0             # s at most: longer than the survivor's 5 s between calls. Ends at the first good bearing
    accept_deg: float = 25.0        # within this of the line, one bearing turns it (echoes are mostly 30-90 off)
    far_deg: float = 120.0          # up to this, two that agree do (the line may be wrong); beyond: an echo
    max_change_deg: float = 45.0    # the line turns by at most this at one stop
    keep: float = 0.3               # weight of the old line against what was heard (0 = turn fully to the voice)


@dataclass
class Gauntlet:
    arm_dodge: bool = True
    # True: the dodge node is armed only between the team's "projectiles" and "projectiles over" signals
    # (`tools/pupper dodge arm|disarm`), in whichever walking stage Pupper is in. False: armed for
    # all of zone 2, by distance, as before 2026-11-29.
    team_signal: bool = True
    # True (29 Nov, the team's choice): from "projectiles" to "projectiles over" Pupper stands where it is and
    # only dodges; after "projectiles over" it listens once (a relisten stop), turns toward the voice and walks
    # on. False: it keeps walking to the voice while dodging. Only with team_signal.
    stand_for_throws: bool = True
    # Something tall this close in the lane (the cover, or anything else): Pupper stands still where it is, in
    # the stage it was in, and walks on by itself once the lane has been clear for lane_clear_s. Never walks
    # around it. It never takes this for arriving (30 Nov evening): only the operator's "found" ends the search.
    obstacle_stop_range: float = 0.60   # m from the lens
    lane_half: float = 0.20
    lane_clear_s: float = 1.0           # s the lane must stay clear before it walks on
    # Tall things nearer than this to the lens are ignored: part of Pupper (a cable, a microphone) in the
    # camera's view. Anything real in the way is seen further out first, while Pupper walks toward it.
    min_obstacle_range: float = 0.25


@dataclass
class Arrive:
    # Navigation is never told where the survivor is (2026-11-29): no distance, no direction. It walks the
    # line from its own sound fix and finds the cover by seeing it, at whatever distance it turns up.
    # The search ends only with the operator's "found" (`tools/pupper found`):
    # the phrase detector ("You found me, Pupper!") is no longer part of the mission (2026-11-30).
    cover_min_width: float = 0.8    # m: a tall thing ahead at least this wide is the cover; narrower ones are obstacles
    cover_cone_deg: float = 35.0
    stop_range: float = 0.45        # m from the lens to the cover at which to stop
    home_on_cover: bool = True      # steer at the middle of the cover once it is seen
    home_max_deg: float = 20.0
    hard_stop: float = 7.2          # m: the end of the floor. A room limit for safety, not where the survivor is
    repeat_s: float = 10.0          # say "I'm here" again this often while waiting for the operator
    give_up_s: float = 30.0         # then tell the team and wait for the operator


@dataclass
class Comfort:
    """What happens when the search ends: the comfort state, then the subway-surfers game."""
    # Run once by robot/nav_node.py when the comfort state starts: the subway-surfers player
    # (robot/start_game.sh; it moves nothing until Start is pressed on the game's page).
    # Empty: nothing is run; the game's own code can watch /mission/mode instead (it reads "comfort").
    # Empty since 29 Nov evening: the operator runs tools/play_game.sh (laptop) or tools/pupper game start in comfort.
    command: str = ""
    cwd: str = ""                   # folder to run it in (empty: sound-navigation/)


@dataclass
class Safety:
    stale_s: float = 1.0            # a component not heard from for this long is not alive
    tilt_deg: float = 25.0          # more than this: fallen or being carried, pause
    joystick_release_s: float = 1.0  # carry on this long after the joystick lets go
    require: list = field(default_factory=lambda: ["imu", "walking", "sound", "terrain"])
    # True: during a run, whenever navigation has nothing else to send it sends zeros instead of nothing, so
    # the input below it (/llm_cmd_vel: Gemini's motion tools) cannot walk Pupper off mid-run. Not in comfort.
    hold_still: bool = True
    # Walking (stepping, zone 1, zone 2) only on a fresh look at what is in front: with the newest
    # /terrain/obstacles older than scan_stale_s Pupper stands still until one comes, and after scan_hold_s
    # without one it says HOLD. Before the 30 Nov afternoon change only terrain's /terrain/state was watched, so a camera that
    # stopped while terrain agility kept talking let Pupper walk blind into a carton and the cover (soak).
    scan_stale_s: float = 0.75
    scan_hold_s: float = 10.0
    # No IMU reading for stale_s: Pupper stands still where it is (same stage) and carries on once one comes;
    # HOLD only after imu_hold_s of it. Until 1 Dec the first stale second was HOLD, and a Pi busy enough to
    # hold navigation's process up for a second stopped the run although the IMU itself was fine.
    imu_hold_s: float = 3.0


@dataclass
class Topics:
    """ROS names. /sound/bearing and /sound/status are published by robot/sound_node.py, which runs the
    module's localize_angle.py and passes on its numbers unchanged: degrees, positive to the RIGHT."""
    cmd: str = "/nav_cmd_vel"
    sound: str = "/sound/bearing"
    sound_type: str = "json"        # json | float32 | float64 | vector3
    sound_units: str = "deg"        # deg | rad
    sound_positive: str = "right"   # left (ROS) | right (compass). localize_angle.py prints positive to the right
    sound_zero_deg: float = 0.0     # where the module's zero points, measured from the nose, left positive
    sound_json_key: str = "bearing"
    sound_status: str = "/sound/status"
    walking_controllers: list = field(default_factory=lambda: [
        "gemini_walk", "neural_controller", "neural_controller_default", "neural_controller_default_alt",
        "neural_controller_student"])
    robot_server: str = "http://127.0.0.1:8000"


@dataclass
class DemoConfig:
    course: Course = field(default_factory=Course)
    sound: Sound = field(default_factory=Sound)
    seek: Seek = field(default_factory=Seek)
    dji: Dji = field(default_factory=Dji)
    orient: Orient = field(default_factory=Orient)
    walk: Walk = field(default_factory=Walk)
    reckon: Reckon = field(default_factory=Reckon)
    refix: Refix = field(default_factory=Refix)
    relisten: Relisten = field(default_factory=Relisten)
    gauntlet: Gauntlet = field(default_factory=Gauntlet)
    arrive: Arrive = field(default_factory=Arrive)
    comfort: Comfort = field(default_factory=Comfort)
    safety: Safety = field(default_factory=Safety)
    topics: Topics = field(default_factory=Topics)
    source: str = "built-in defaults"

    def to_dict(self) -> dict:
        return asdict(self)


def apply(cfg: DemoConfig, raw: dict) -> DemoConfig:
    """Lay a {section: {key: value}} dictionary over the defaults. Unknown names raise."""
    sections = {f.name: f for f in fields(cfg) if is_dataclass(getattr(cfg, f.name))}
    for name, values in (raw or {}).items():
        if name not in sections:
            raise KeyError(f"demo config: no section called '{name}' (have {sorted(sections)})")
        target = getattr(cfg, name)
        known = {f.name: f for f in fields(target)}
        for key, value in (values or {}).items():
            if key not in known:
                raise KeyError(f"demo config: '{name}.{key}' is not a setting (have {sorted(known)})")
            current = getattr(target, key)
            if isinstance(current, bool):
                value = bool(value)
            elif isinstance(current, float):
                value = float(value)
            elif isinstance(current, int):
                value = int(value)
            setattr(target, key, value)
    return cfg


def load_config(path=None, overrides: dict | None = None) -> DemoConfig:
    """config/demo.yaml over the defaults. Without PyYAML the defaults are used and `source` says so."""
    cfg = DemoConfig()
    p = Path(path) if path else DEFAULT_PATH
    if p.exists():
        try:
            import yaml
        except ImportError:
            cfg.source = f"built-in defaults (PyYAML is not installed, so {p.name} was NOT read)"
        else:
            apply(cfg, yaml.safe_load(p.read_text()) or {})
            cfg.source = str(p)
    if overrides:
        apply(cfg, overrides)
    return cfg

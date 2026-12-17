"""The whole run in simulation (sim/course_sim.py): the real mission and the real terrain-agility
state machine against a simulated room. Skipped where numpy or terrain-agility is missing."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
pytest.importorskip("numpy")
try:
    from sim.course_sim import CourseSim, SimOptions
except ImportError as exc:                              # terrain-agility not beside this folder
    pytest.skip(f"course simulator not importable: {exc}", allow_module_level=True)

from nav.config import DemoConfig, apply  # noqa: E402


def line():
    """The step-and-listen of 30 Nov afternoon, which commits to a line. The tests that name a line, a second
    listen or zone 2 check that flow; the demo itself steps until told (seek.until_told)."""
    return apply(DemoConfig(), {"seek": {"until_told": False, "blend": 0.25, "accept_deg": 35.0}})

ORDER = ["start", "heard", "line_set", "refix", "blocked", "saved"]
CARTON = {"name": "carton", "depth": 0.348, "width": 0.455}


def test_until_told_one_run_steps_to_the_voice_and_stops_at_the_cover():
    res = CourseSim(DemoConfig(), SimOptions(seed=2)).run()
    names = [n for _, n in res["events"]]
    assert names.index("heard") < names.index("step") < names.index("blocked") < names.index("saved"), names
    assert names.count("step") >= 10 and "line_set" not in names and "relisten" not in names and "refix" not in names
    assert res["reached"] and res["found_by"] == "found" and not res["touched_cover"]


def test_one_run_goes_through_every_stage_in_order():
    res = CourseSim(line(), SimOptions(seed=1)).run()
    names = [n for _, n in res["events"]]
    at = [names.index(n) for n in ORDER]
    assert at == sorted(at), names
    assert res["reached"] and res["throws"] >= 3 and res["found_by"] == "found"
    # since 2026-11-27 the first stretch is open floor: nothing to stop for but the cover
    assert res["stops"] == 0 and not res["touched_cover"]
    assert "step" in names and res["first_move"] < 15.0           # a step toward the first bearing heard


def test_something_in_the_way_stops_it_until_the_operator_clears_it():
    """Not in the demo (open floor). Since 30 Nov Pupper never walks round anything: a carton laid on its way
    stops it, it stands still, the (simulated) operator takes the carton away, and it walks on by itself."""
    results = [CourseSim(DemoConfig(), SimOptions(seed=k, obstacles=[dict(CARTON, near=1.2)])).run() for k in range(8)]
    # 59/60 over seeds 0-59 (30 Nov evening): the one miss is a wrong line from echoes, not the carton
    assert sum(r["reached"] for r in results) >= 7, [(r["state"], r["reason"], r["x"], r["y"]) for r in results]
    # a step or a listening stop can turn its way past the carton, so not every run meets it
    assert sum(r["stops"] >= 1 for r in results) >= 5, [r["stops"] for r in results]
    assert min(r["clear_tall"] for r in results) > 0.12                 # never touched the carton
    assert not any(r["touched_cover"] for r in results)


def test_it_ends_in_front_of_the_cover_in_nearly_every_room():
    results = [CourseSim(DemoConfig(), SimOptions(seed=k)).run() for k in range(30)]
    reached = sum(r["reached"] for r in results)
    assert reached >= 29, [(k, r["state"], r["reason"], r["x"], r["y"]) for k, r in enumerate(results) if not r["reached"]]
    assert max(abs(r["y"]) for r in results if r["reached"]) < 0.6       # inside a 1.2 m cover
    assert not any(r["touched_cover"] for r in results)                 # stopped short of it, every time


def test_it_finds_the_survivor_wherever_they_are():
    """The room's survivor moved nearer and farther: navigation is not told (it never reads the
    course's cover_near), and still ends in front of the cover by sound and sight."""
    for cover_near in (3.6, 7.0):
        cfg = line()
        cfg.course.cover_near, cfg.course.length = cover_near, cover_near - 0.4
        if cover_near < 5.0:        # the (simulated) team ends the throws before Pupper reaches the cover
            cfg.course.throw_from, cfg.course.throw_to = 2.2, 2.9
        results = [CourseSim(cfg, SimOptions(seed=k)).run() for k in range(6)]
        assert sum(r["reached"] for r in results) >= 5, (cover_near, [(r["state"], r["reason"], r["x"]) for r in results])


def test_without_the_operator_it_stops_at_the_cover_and_waits():
    sim = CourseSim(line(), SimOptions(seed=3, operator=False))
    res = sim.run(max_time=420.0)
    c = sim.cfg.course
    # it stands in front of the cover, in its walking stage, and never decides it has arrived (30 Nov evening)
    assert res["state"] == "ZONE2" and sim.mission.lane_wait and "cover" in sim.mission.blocked_why
    assert c.cover_near - 1.1 < res["x"] < c.cover_near and res["clear_cover"] > 0.1
    names = [n for _, n in res["events"]]
    assert "blocked" in names and "arrived" not in names and "saved" not in names
    sim.command("found")                                # the operator: tools/pupper found
    for _ in range(40):
        sim.step()
    assert sim.mission.state == "RESCUE"


def test_without_the_second_call_it_keeps_its_first_line():
    res = CourseSim(line(), SimOptions(seed=4, second_call=False, keeps_calling=False)).run()
    names = [n for _, n in res["events"]]
    assert "refix_timeout" in names and res["state"] == "RESCUE"


def test_dodging_is_armed_only_while_the_team_throws_and_terrain_never_steers():
    sim = CourseSim(line(), SimOptions(seed=5))
    sim.step(); sim.command("motion_on"); sim.command("start!")
    seen = set()
    while sim.t < 400 and sim.mission.state != "RESCUE":
        sim.step()
        seen.add((sim.mission.state, sim.board.wanted["arm_dodge"], sim.board.wanted["terrain_mode"]))
        assert sim.board.mux_source != "/terrain_cmd_vel"
    armed_in = {s for s, armed, _ in seen if armed}
    assert armed_in <= {"ORIENT", "CONFIRM", "ZONE1", "REFIX", "ZONE2", "ARRIVE"} and "ZONE2" in armed_in
    assert "avoid" not in {m for _, _, m in seen}
    assert {m for s, _, m in seen if s == "ZONE1"} == {"report"}           # straight at the voice: open floor
    assert {m for s, _, m in seen if s == "SEEK"} == {"off"}


def test_a_tap_on_the_joystick_pauses_and_the_run_carries_on():
    sim = CourseSim(line(), SimOptions(seed=6, throws=False))
    sim.step(); sim.command("motion_on"); sim.command("start!")
    while sim.mission.state != "ZONE2" and sim.t < 300:
        sim.step()
    sim.command("nudge:0,0.3")
    states = set()
    for _ in range(80):
        sim.step(); states.add(sim.mission.state)
    assert "PAUSED" in states and sim.mission.state == "ZONE2"
    res = sim.run(max_time=400.0, start="resume")
    assert res["state"] == "RESCUE"


def test_snapshot_has_what_a_page_draws():
    import json
    sim = CourseSim(DemoConfig(), SimOptions(seed=7))
    sim.step(); sim.command("motion_on"); sim.command("start!")
    for _ in range(600):
        sim.step()
    snap = json.loads(json.dumps(sim.snapshot()))
    assert "keyword" not in snap and "phrase" not in snap
    for key in ("mode", "nav", "course", "sound", "terrain", "dodge", "mux", "events", "truth", "limits", "alive", "said"):
        assert key in snap, key
    assert snap["nav"]["cue"]["text"] and snap["limits"]["require"]

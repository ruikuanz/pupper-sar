// Tests of the game's rules and of the body-pose controls. No browser needed:
//
//   node tests/game_test.mjs

import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { BEAM, Course, FREE, Game, HURDLE, WALL, reachable } from "../game/js/engine.js";
import { PoseMoves } from "../game/js/pose_moves.js";

const ROOT = join(dirname(fileURLToPath(import.meta.url)), "..");
const config = JSON.parse(readFileSync(join(ROOT, "game/config.json"), "utf8"));
let failed = 0, count = 0;

function check(name, ok, got, want) {
  count += 1;
  if (ok) {
    console.log(`  ok    ${name}`);
  } else {
    failed += 1;
    console.log(`  FAIL  ${name}\n          got:    ${JSON.stringify(got)}\n          wanted: ${JSON.stringify(want)}`);
  }
}

// ------------------------------------------------------------------ the course
console.log("the course");
{
  const a = new Course(7, config.presets.medium), b = new Course(7, config.presets.medium), c = new Course(8, config.presets.medium);
  const rows = (course) => JSON.stringify(Array.from({ length: 40 }, (_, i) => course.row(i).cells));
  check("the same seed gives the same course (the two views are replicas)", rows(a) === rows(b), "different", "same");
  check("another seed gives another course", rows(a) !== rows(c), "same", "different");

  let unfair = null, kinds = new Set();
  for (let seed = 1; seed <= 30 && !unfair; seed++) {
    const course = new Course(seed, config.presets.medium);
    for (let i = 0; i < 200; i++) {
      const row = course.row(i);
      row.cells.forEach((cell) => kinds.add(cell));
      const prev = i ? course.row(i - 1).cells : [FREE, FREE, FREE];
      if (!reachable(prev, row.cells) || row.cells.every((cell) => cell === WALL)) unfair = { seed, i, prev, cells: row.cells };
    }
  }
  check("every row can be passed by changing at most one lane since the row before (30 seeds x 200 rows)", !unfair, unfair, null);
  check("hurdles, beams, walls and free lanes all appear", kinds.size === 4, [...kinds], [FREE, HURDLE, BEAM, WALL]);
  const first = Array.from({ length: 4 }, (_, i) => a.row(i).cells.join(" "));
  check("the first rows make a demo use every move: jump, squat, then two lane changes",
    first[0] === "hurdle hurdle hurdle" && first[1] === "beam beam beam" && first[2] === "free wall free" && first[3] === "wall free wall", first, "the intro");
}

// ------------------------------------------------------------------ the rules
console.log("the rules");
{
  // Play one player through the intro with moves made at chosen times.
  const play = (script, seconds = 16) => {
    const game = new Game(config, { seed: 1, preset: "medium" });
    game.human.endless = true;
    game.start();
    const events = [];
    const todo = [...script];
    for (let t = 0; t < seconds + config.timing.countdown_s; t += 1 / 60) {
      while (todo.length && game.playTime >= todo[0][0] && game.state === "running") {
        const [, move, opts] = todo.shift();
        game.pupper.command(move, game.t, opts);
      }
      for (const e of game.update(1 / 60)) if (e.player === "pupper") events.push(e);
    }
    return { game, crashes: events.filter((e) => e.type === "crash"), passes: events.filter((e) => e.type === "pass") };
  };
  // Rows arrive at 4, 7, 10, 13 s: hurdles, beams, a wall in the centre, walls at the sides.
  const idle = play([]);
  check("doing nothing crashes into the first hurdle, and costs a life", idle.crashes[0]?.cell === HURDLE && idle.game.pupper.lives < 3, idle.crashes[0], "a crash into a hurdle");
  const good = play([[3.65, "jump"], [6.65, "squat"], [8, "left"], [11, "right"]]);
  check("jump, squat, left, right at the right times: no crash", good.crashes.length === 0 && good.passes.length >= 4, { crashes: good.crashes, passes: good.passes.length }, "no crashes, 4 rows passed");
  const early = play([[2.5, "jump"]], 5);
  check("a jump that has landed before the hurdle arrives does not count", early.crashes.length === 1, early.crashes.length, 1);
  const wrong = play([[3.65, "squat"]], 5);
  check("squatting does not clear a hurdle", wrong.crashes.length === 1, wrong.crashes.length, 1);
  const slow = play([[3.25, "jump", { duration: 0.94 }], [6.5, "squat", { duration: 1.0 }], [8, "left", { duration: 0.8 }], [11, "right", { duration: 0.8 }]]);
  check("Pupper's slower moves (0.94 s jump, 0.8 s shuffle) clear the same course", slow.crashes.length === 0, slow.crashes, []);
  const late = play([[3.65, "jump"], [6.65, "squat"], [9.9, "left", { duration: 0.8 }]], 11);
  check("a shuffle started too late is still in the old lane when the wall arrives", late.crashes[0]?.cell === WALL, late.crashes[0], "a crash into the wall");
  const edge = new Game(config, { seed: 1 });
  edge.start();
  edge.pupper.command("left", 0);
  check("no lane beyond the left lane", edge.pupper.command("left", 0) === false && edge.pupper.lane === 0, edge.pupper.lane, 0);
  const over = play([], 40);
  check("three crashes end the run", !over.game.pupper.alive && over.game.pupper.crashes === 3, over.game.pupper.crashes, 3);
}

// ------------------------------------------------------------------ body pose
console.log("body pose -> moves");
{
  // A stick figure: shoulders and hips, in the camera's (unmirrored) picture.
  // Also knees (knee: "left" or "right" is raised), wrists (arms: "up") and ankles (wide).
  const body = ({ x = 0.5, up = 0, crouch = 0, knee = null, arms = "down", wide = false, hips = true } = {}) => {
    const lm = Array.from({ length: 33 }, () => ({ x: 0, y: 0, visibility: 0 }));
    const shoulderY = 0.35 - up + crouch, hipY = 0.6 - up + 0.3 * crouch;
    const v = (px, py, visibility = 0.99) => ({ x: px, y: py, visibility });
    // The person's LEFT shoulder (11) is on the picture's right.
    lm[11] = v(x + 0.08, shoulderY);
    lm[12] = v(x - 0.08, shoulderY);
    lm[23] = v(x + 0.06, hipY, hips ? 0.99 : 0.1);
    lm[24] = v(x - 0.06, hipY, hips ? 0.99 : 0.1);
    lm[25] = v(x + 0.06, hipY + 0.2 - (knee === "left" ? 0.07 : 0));
    lm[26] = v(x - 0.06, hipY + 0.2 - (knee === "right" ? 0.07 : 0));
    lm[27] = v(x + (wide ? 0.2 : 0.05), hipY + 0.4);
    lm[28] = v(x - (wide ? 0.2 : 0.05), hipY + 0.4);
    const wristY = arms === "up" ? shoulderY - 0.15 : hipY;
    lm[15] = v(x + 0.12, wristY);
    lm[16] = v(x - 0.12, wristY);
    return lm;
  };
  const calibrated = () => {
    const pose = new PoseMoves();
    pose.startCalibration(0);
    for (let t = 0; t <= 1.6; t += 1 / 30) pose.update(body(), t);
    return pose;
  };
  // Frames 1/30 s apart; the clock carries on from one feed to the next.
  const feed = (pose, frames) => frames.flatMap((f) => {
    pose.clock = (pose.clock ?? 2) + 1 / 30;
    return pose.update(body(f), pose.clock);
  });

  check("standing still after calibration: no moves", feed(calibrated(), Array(30).fill({})).length === 0, "moves", "none");
  // A step to the person's right moves them toward the picture's LEFT (smaller x).
  let got = feed(calibrated(), [{ x: 0.45 }, { x: 0.4 }, { x: 0.35 }, { x: 0.35 }]);
  check("a step to the person's right (picture left) is one move right", JSON.stringify(got) === '["right"]', got, ["right"]);
  got = feed(calibrated(), [{ x: 0.65 }, { x: 0.65 }]);
  check("a step to the person's left is one move left", JSON.stringify(got) === '["left"]', got, ["left"]);
  got = feed(calibrated(), [{ x: 0.35 }, { x: 0.36 }, { x: 0.37 }, { x: 0.36 }, { x: 0.38 }]);
  check("swaying at the edge of a lane does not flicker", JSON.stringify(got) === '["right"]', got, ["right"]);
  got = feed(calibrated(), [{ x: 0.35 }, { x: 0.5 }, { x: 0.65 }]);
  check("right, back to the centre, then left: right, left, left", JSON.stringify(got) === '["right","left","left"]', got, ["right", "left", "left"]);
  got = feed(calibrated(), [{ up: 0.02 }, { up: 0.06 }, { up: 0.07 }, { up: 0.03 }, {}, {}]);
  check("a jump is one jump", JSON.stringify(got) === '["jump"]', got, ["jump"]);
  got = feed(calibrated(), [{ crouch: 0.05 }, { crouch: 0.12 }, { crouch: 0.12 }, { crouch: 0.05 }, {}]);
  check("a squat is one squat", JSON.stringify(got) === '["squat"]', got, ["squat"]);
  got = feed(calibrated(), [{ up: 0.07 }, { up: 0.02 }, { crouch: 0.04 }, {}]);
  check("landing from a jump (a small dip) is not a squat", JSON.stringify(got) === '["jump"]', got, ["jump"]);
  const hidden = calibrated();
  const lm = body({ x: 0.3 });
  lm[23].visibility = 0.1;
  check("hips out of view: no moves rather than a guess", hidden.update(lm, 3).length === 0, "moves", "none");

  // The levels' rules (config.json presets: human).
  const ruled = (rules) => {
    const pose = calibrated();
    pose.setRules(rules);
    return pose;
  };
  const jogFrames = (n) => Array.from({ length: n }, (_, i) => ({ knee: Math.floor(i / 5) % 2 ? "left" : "right" }));  // a step every 1/6 s
  let pose = ruled({ idle: "jog" });
  feed(pose, Array(30).fill({}));
  check("medium: standing still is not jogging", !pose.jogging, pose.jogging, false);
  pose = ruled({ idle: "jog" });
  got = feed(pose, jogFrames(40));
  check("medium: knees taking turns is jogging, and makes no moves", pose.jogging && got.length === 0, { jogging: pose.jogging, got }, { jogging: true, got: [] });
  feed(pose, Array(45).fill({}));
  check("medium: a second and a half after the jogging stops, it is not jogging any more", !pose.jogging, pose.jogging, false);
  pose = ruled({ idle: "jog" });
  got = feed(pose, [{ up: 0.07 }, { up: 0.07 }, {}, {}, { up: 0.07 }, {}]);
  check("medium: jumping (both knees up together) is not jogging", !pose.jogging, pose.jogging, false);

  const hard = { idle: "jog", squat: "pushup", jump: "star" };
  got = feed(ruled(hard), [{ crouch: 0.05 }, { crouch: 0.12 }, { crouch: 0.12 }, { crouch: 0.05 }, {}]);
  check("hard: an ordinary squat does nothing", got.length === 0, got, []);
  got = feed(ruled(hard), [{ crouch: 0.15 }, { crouch: 0.3, hips: false }, { crouch: 0.4, hips: false }, { crouch: 0.4, hips: false }, { crouch: 0.2 }, {}]);
  check("hard: down to the floor (hips hidden) is one push-up, which rolls", JSON.stringify(got) === '["squat"]', got, ["squat"]);
  got = feed(ruled(hard), [{ up: 0.02 }, { up: 0.06 }, { up: 0.07 }, { up: 0.03 }, {}, {}]);
  check("hard: an ordinary jump does nothing", got.length === 0, got, []);
  got = feed(ruled(hard), [{ arms: "up" }, { arms: "up" }, {}]);
  check("hard: hands up with the feet together is not a star jump", got.length === 0, got, []);
  got = feed(ruled(hard), [{ up: 0.03, arms: "up", wide: true }, { up: 0.03, arms: "up", wide: true }, {}, {}, { arms: "up", wide: true }, {}]);
  check("hard: hands up and feet wide is a star jump; two of them are two jumps", JSON.stringify(got) === '["jump","jump"]', got, ["jump", "jump"]);
  got = feed(ruled({}), [{ crouch: 0.05 }, { crouch: 0.12 }, { crouch: 0.12 }, { crouch: 0.05 }, {}]);
  check("easy: an ordinary squat still squats", JSON.stringify(got) === '["squat"]', got, ["squat"]);
}

console.log(`\n${count - failed} of ${count} checks passed${failed ? `; FAILED: ${failed}` : ""}`);
process.exit(failed ? 1 : 0);

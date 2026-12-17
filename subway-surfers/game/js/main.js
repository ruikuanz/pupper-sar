// The page: one Game, two views of it, and the three ways moves come in
// (the robot link, the webcam, the keyboard).

import { Game } from "./engine.js";
import { ViewRenderer } from "./render.js";
import { RobotLink } from "./link.js";
import { PoseCamera } from "./pose_camera.js";
import { Sound } from "./sound.js";

const $ = (id) => document.getElementById(id);
const config = await (await fetch("config.json")).json();

const game = new Game(config, { seed: 1, preset: "medium" });
const views = {
  pupper: new ViewRenderer($("pupper-view"), config, "pupper"),
  human: new ViewRenderer($("human-view"), config, "human"),
};

// ---------------------------------------------------------------- sound
const sound = new Sound();
try {
  $("sound").checked = localStorage.getItem("laneHoundSound") !== "off";
} catch {}
sound.setOn($("sound").checked);
$("sound").onchange = () => {
  sound.unlock();
  sound.setOn($("sound").checked);
  try {
    localStorage.setItem("laneHoundSound", $("sound").checked ? "on" : "off");
  } catch {}
};
// Browsers allow sound only after the person clicks or presses a key.
window.addEventListener("pointerdown", () => sound.unlock(), true);

// Every move goes through here, so each accepted move makes its sound.
function command(player, move, opts) {
  const ok = player.command(move, game.t, opts);
  if (ok && move !== "run" && (game.state === "running" || game.state === "countdown")) sound.move(player.name, move);
  return ok;
}

for (const [key, preset] of Object.entries(config.presets)) {
  $("preset").add(new Option(preset.label, key));
}
$("preset").value = "medium";

// ---------------------------------------------------------------- the level
// The level sets the course's speed (config.json) and what the person's body
// has to do (pose_moves.js rules). On a level that asks for jogging, a person
// on the webcam who stands still for JOG_GRACE_S stumbles: it costs a life,
// like hitting an obstacle. Keys never have to jog.
const JOG_WARN_S = 0.6;
const JOG_GRACE_S = 2.0;
const BUSY_S = 1.2;      // after a move, this long before jogging is asked for again
let idleSince = null;

function level() {
  return config.presets[$("preset").value];
}

function showLevel() {
  const rules = level().human ?? {};
  pose.moves.setRules(rules);
  const say = { stand: "stand still", jog: "jog on the spot" };
  const squat = { squat: "squat", pushup: "push-up" };
  const jump = { jump: "jump", star: "star jump" };
  $("level-rules").textContent =
    `${level().label}: ${say[rules.idle] ?? "stand still"} to keep running, step to change lane, ` +
    `${squat[rules.squat] ?? "squat"} to roll, ${jump[rules.jump] ?? "jump"} to jump.`;
}

function checkJogging(now) {
  const rules = game.preset.human ?? {};
  let warning = null;
  const asked = rules.idle === "jog" && pose.running && pose.moves.ready && game.state === "running" && game.human.alive;
  const busy = pose.moves.crouched || pose.moves.airborne || game.t - game.human.lastMoveAt < BUSY_S;
  if (!asked || busy || pose.moves.jogging) {
    idleSince = null;
  } else {
    idleSince ??= now;
    if (!pose.moves.kneesVisible(now)) warning = "KNEES NOT IN VIEW";
    else if (now - idleSince > JOG_WARN_S) warning = "KEEP JOGGING!";
    if (now - idleSince > JOG_GRACE_S) {
      if (game.human.stumble(game.t)) {
        views.human.crash(now);
        sound.crash("human");
      }
      idleSince = now;
    }
  }
  views.human.warning = warning;
}

// ---------------------------------------------------------------- the robot
let robot = { state: "", ready: false, mode: "" };  // the last status it sent
let waitingForRobot = null;                          // timer while "start" waits for Pupper to stand

const link = new RobotLink({
  onOpen: () => showLink(),
  onClose: () => {
    robot = { state: "", ready: false, mode: "" };
    showLink();
  },
  // A move Pupper has just started. Its duration is how long the move takes
  // the real body, so the runner on screen moves as fast as the dog does.
  onMove: (m) => command(game.pupper, m.move, { duration: m.duration }),
  onReady: (m) => {
    if (!waitingForRobot) return;
    clearTimeout(waitingForRobot);
    waitingForRobot = null;
    if (m.ok) game.start();
    else $("robot-status").textContent = `Pupper can't start: ${m.message}`;
  },
  onStatus: (s) => {
    robot = s;
    showLink();
  },
  onDebugImage: (blob) => {
    const img = $("pupper-eye");
    if (img.src) URL.revokeObjectURL(img.src);
    img.src = URL.createObjectURL(blob);
  },
});

function showLink() {
  if (!link.connected) {
    $("link-status").textContent = "not connected";
    $("robot-status").textContent = "Start surfer/server.py to let Pupper play. Keys A D W S play this view by hand.";
    return;
  }
  const lanes = ["left", "centre", "right"];
  $("link-status").textContent = `${robot.mode || "robot"}: ${robot.state || "connecting"}`;
  const bits = [];
  if (robot.lane !== undefined) bits.push(`lane ${lanes[robot.lane]}`);
  if (robot.source) bits.push(`eyes: ${robot.source}${robot.screen === false ? " (screen not found)" : ""}`);
  if (robot.fps) bits.push(`${robot.fps.toFixed(0)} fps`);
  if (robot.position) bits.push(`${(100 * robot.position.left).toFixed(0)} cm left, ${(100 * robot.position.distance).toFixed(0)} cm away`);
  if (robot.message) bits.push(robot.message);
  $("robot-status").textContent = bits.join(" · ");
}

// Pupper's view as its vision gets it when it is not looking through its
// camera: the inside of the green frame, shrunk, as a JPEG.
const streamCanvas = document.createElement("canvas");
streamCanvas.width = config.view.stream_width;
streamCanvas.height = config.view.stream_height;
const streamCtx = streamCanvas.getContext("2d");
let lastFrameAt = 0;

function streamFrame(now) {
  if (!link.connected || robot.source !== "stream") return;
  if (now - lastFrameAt < 1 / config.view.stream_fps) return;
  lastFrameAt = now;
  const { width: W, height: H, border: B } = config.view;
  streamCtx.drawImage($("pupper-view"), B, B, W, H, 0, 0, streamCanvas.width, streamCanvas.height);
  const drawnAt = performance.now();
  // The robot allows for how old the picture is when it reads it: the encoding (said here)
  // and the trip (it times that itself, with pings).
  streamCanvas.toBlob((blob) => blob && link.sendFrame(blob, (performance.now() - drawnAt) / 1000), "image/jpeg", 0.8);
}

// ---------------------------------------------------------------- the human
const pose = new PoseCamera($("webcam"), $("skeleton"), (move) => command(game.human, move));
showLevel();
$("preset").onchange = showLevel;

$("camera").onclick = async () => {
  if (pose.running) {
    pose.stop();
    $("camera").textContent = "Use webcam";
    $("calibrate").disabled = true;
    return;
  }
  try {
    $("camera").disabled = true;
    await pose.start();
    $("camera").textContent = "Webcam off";
    $("calibrate").disabled = false;
  } catch (error) {
    pose.status = `webcam failed: ${error.message}`;
  } finally {
    $("camera").disabled = false;
  }
};
$("calibrate").onclick = () => pose.calibrate();

// ---------------------------------------------------------------- controls
function start() {
  sound.unlock();
  showLevel();
  idleSince = null;
  const seed = Math.max(1, parseInt($("seed").value, 10) || 1);
  game.newCourse(seed, $("preset").value);
  game.pupper.endless = game.human.endless = $("endless").checked;
  game.state = "ready";
  clearTimeout(waitingForRobot);
  waitingForRobot = null;
  if (!link.connected) {
    game.start();
    return;
  }
  // Pupper has to be standing before the countdown: ask, and wait for "ready".
  $("robot-status").textContent = "waking Pupper…";
  link.send({ type: "control", action: "start", preset: $("preset").value, speed: game.preset.speed });
  waitingForRobot = setTimeout(() => {
    waitingForRobot = null;
    $("robot-status").textContent = "Pupper did not answer; starting without it.";
    game.start();
  }, 15000);
}

function stop() {
  clearTimeout(waitingForRobot);
  waitingForRobot = null;
  game.stop();
  link.send({ type: "control", action: "stop" });
}

$("start").onclick = start;
$("stop").onclick = stop;
$("stand").onclick = () => link.send({ type: "control", action: "stand_up" });
$("lie").onclick = () => link.send({ type: "control", action: "lie_down" });
$("endless").onchange = () => (game.pupper.endless = game.human.endless = $("endless").checked);
$("focus").onchange = () => document.body.classList.toggle("focus-pupper", $("focus").checked);

const HUMAN_KEYS = { ArrowLeft: "left", ArrowRight: "right", ArrowUp: "jump", ArrowDown: "squat" };
const PUPPER_KEYS = { KeyA: "left", KeyD: "right", KeyW: "jump", KeyS: "squat" };

window.addEventListener("keydown", (event) => {
  sound.unlock();
  if (event.target.matches("input, select")) return;
  if (event.code === "Space") {
    event.preventDefault();
    start();
  } else if (event.code === "Escape") {
    stop();
  } else if (event.code === "KeyF") {
    $("focus").checked = !$("focus").checked;
    $("focus").onchange();
  } else if (event.code === "KeyM") {
    $("sound").checked = !$("sound").checked;
    $("sound").onchange();
  } else if (HUMAN_KEYS[event.code]) {
    event.preventDefault();
    if (!event.repeat) command(game.human, HUMAN_KEYS[event.code]);
  } else if (PUPPER_KEYS[event.code] && !event.repeat) {
    // By hand, for trying the game without a robot. Ignored while Pupper plays.
    if (!link.connected || robot.state !== "playing") command(game.pupper, PUPPER_KEYS[event.code]);
  }
});

// ---------------------------------------------------------------- the loop
let last = performance.now() / 1000;
let lastStateAt = 0;
let pupperWasAlive = true;
let lastState = game.state;
let lastCount = 0;

// The music plays from the countdown to the end of the run; 3, 2, 1 beep.
function soundtrack() {
  const state = game.state;
  if (state === "countdown") {
    const count = Math.ceil(game.startsAt - game.t);
    if (lastState !== "countdown") sound.startMusic();
    if (count !== lastCount && count > 0) sound.countdown();
    lastCount = count;
  } else if (state === "running" && lastState === "countdown") {
    sound.go();
  } else if (state === "over" && (lastState === "running" || lastState === "countdown")) {
    sound.stopMusic();
    if (game.players.every((p) => !p.alive)) sound.over();
  }
  if (state !== "countdown") lastCount = 0;
  lastState = state;
}

function frame() {
  const now = performance.now() / 1000;
  const dt = Math.min(0.05, now - last);
  last = now;

  // A person who stays crouched keeps squatting.
  if (pose.running && pose.moves.crouched && !game.human.squat) command(game.human, "squat");

  for (const event of game.update(dt)) {
    if (event.type === "crash") {
      views[event.player].crash(now);
      sound.crash(event.player);
    } else if (event.type === "bolt") {
      sound.bolt(event.player);
    }
  }
  soundtrack();
  checkJogging(now);
  views.pupper.draw(game, game.pupper, now);
  views.human.draw(game, game.human, now);
  streamFrame(now);

  // Tell the robot when its run is over, and keep it posted (it stands still
  // if this page goes quiet).
  const pupperAlive = game.pupper.alive && (game.state === "running" || game.state === "countdown");
  if (pupperWasAlive && !pupperAlive && game.state !== "ready") link.send({ type: "control", action: "stop" });
  pupperWasAlive = pupperAlive;
  if (now - lastStateAt > 0.25) {
    lastStateAt = now;
    link.send({
      type: "state", game: game.state, alive: game.pupper.alive, t: game.playTime, speed: game.speed,
      lane: game.pupper.lane, score: game.pupper.score, crashes: game.pupper.crashes,
    });
    $("pose-status").textContent = pose.status === "off" ? "webcam off" : pose.status;
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// For tests and for poking around in the console.
window.laneHound = { game, views, link, pose, config, sound };

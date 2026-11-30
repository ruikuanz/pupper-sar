// Body pose -> the five moves. No DOM and no MediaPipe in this file: it takes
// the landmark list a pose model returns and says which moves the person just
// made, so it can be tested with made-up landmarks (tests/pose_test.mjs).
//
// The person plays the way Pupper does, with three places to stand:
//   step left / right   -> the lane follows where the body is (left, centre, right)
//   jump                -> hips and shoulders both rise
//   squat               -> shoulders drop
//   run in place        -> the "do nothing" move
//
// The level (setRules) makes some of these harder:
//   idle  "stand"   standing still is fine
//         "jog"     the person must jog on the spot: `jogging` says whether
//                   they are (the knees take turns being higher); the page
//                   decides what happens if they stop
//   squat "squat"   shoulders drop, as above
//         "pushup"  down to the floor: the shoulders drop to about where a
//                   push-up puts them (only the shoulders are needed: on the
//                   floor the hips are often hidden or level with them)
//   jump  "jump"    the whole body goes up, as above
//         "star"    a star jump: both hands above the shoulders and the feet
//                   wide apart at the same moment
//
// Everything is measured against a calibration pose (standing in the centre),
// in units of the person's own shoulder width and torso length, so it does not
// matter how far they stand from the camera.
//
// Landmarks are MediaPipe Pose's: x to the right and y down, both 0..1 of the
// camera image. 11/12 are the shoulders, 15/16 the wrists, 23/24 the hips,
// 25/26 the knees, 27/28 the ankles.

const L_SHOULDER = 11, R_SHOULDER = 12, L_WRIST = 15, R_WRIST = 16, L_HIP = 23, R_HIP = 24;
const L_KNEE = 25, R_KNEE = 26, L_ANKLE = 27, R_ANKLE = 28;

export const RULES = { idle: "stand", squat: "squat", jump: "jump" };

export const POSE_DEFAULTS = {
  min_visibility: 0.5,
  calibrate_s: 1.5,
  lane_enter: 0.75,   // shoulder widths off centre to step into a side lane
  lane_leave: 0.4,    // ... and to come back to the centre (smaller: hysteresis)
  jump_rise: 0.16,    // torso lengths the hips AND shoulders rise in a jump
  jump_rearm: 0.06,
  squat_drop: 0.3,    // torso lengths the shoulders drop in a squat
  squat_rearm: 0.15,
  jog_step: 0.08,     // torso lengths one knee is above the other in a jogging step
  jog_steps: 2,       // this many steps (alternations) ...
  jog_window_s: 1.2,  // ... in this long counts as jogging
  pushup_drop: 1.3,   // torso lengths the shoulders drop to be down for a push-up
  pushup_rearm: 0.7,  // ... and back up to here before the next one counts
  star_arms: 0.3,     // torso lengths both wrists are above the shoulders in a star jump
  star_feet: 1.4,     // shoulder widths between the ankles in a star jump
  star_knees: 1.0,    // ... or between the knees, when the ankles are out of view
};

const seen = (p, minVisibility) => p && (p.visibility ?? 1) >= minVisibility;

const median = (values) => {
  const v = [...values].sort((a, b) => a - b);
  return v[Math.floor(v.length / 2)];
};

// What we measure in one frame, or null if the body is not clearly in view.
export function measure(landmarks, minVisibility = POSE_DEFAULTS.min_visibility) {
  if (!landmarks || landmarks.length <= R_HIP) return null;
  const pts = [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP].map((i) => landmarks[i]);
  if (pts.some((p) => !p || (p.visibility ?? 1) < minVisibility)) return null;
  const [ls, rs, lh, rh] = pts;
  const shoulderY = (ls.y + rs.y) / 2;
  const hipY = (lh.y + rh.y) / 2;
  return {
    // The camera image is not mirrored: a step to the person's right moves
    // them toward smaller x. Flip it, so bodyX grows to the person's right.
    bodyX: 1 - (lh.x + rh.x) / 2,
    shoulderY,
    hipY,
    shoulderWidth: Math.abs(ls.x - rs.x),
    torso: hipY - shoulderY,
  };
}

export class PoseMoves {
  constructor(options = {}) {
    this.opt = { ...POSE_DEFAULTS, ...options };
    this.base = null;      // the calibration pose
    this.samples = null;   // collected while calibrating
    this.calibrateUntil = 0;
    this.lane = 1;         // where the body is: 0 left, 1 centre, 2 right
    this.airborne = false;
    this.crouched = false;
    this.last = null;      // the last measurement, in calibrated units (for the UI)
    this.rules = { ...RULES };
    this.steps = [];       // times of the jogging steps lately
    this.kneeSide = 0;     // which knee was last the higher one: -1, 0 (not known), +1
    this.kneesSeenAt = -10;
  }

  setRules(rules = {}) {
    this.rules = { ...RULES, ...rules };
    this.airborne = this.crouched = false;
  }

  // Is the person jogging on the spot right now?
  get jogging() {
    return this.steps.length >= this.opt.jog_steps;
  }

  // Can the knees be seen (jogging can only be checked then)?
  kneesVisible(now) {
    return now - this.kneesSeenAt < 0.5;
  }

  startCalibration(now) {
    this.samples = [];
    this.calibrateUntil = now + this.opt.calibrate_s;
    this.base = null;
  }

  get calibrating() {
    return this.samples !== null;
  }

  get ready() {
    return this.base !== null;
  }

  // Feed one frame. Returns the moves made since the last frame: a list drawn
  // from "left", "right", "jump", "squat" (usually empty).
  update(landmarks, now) {
    while (this.steps.length && now - this.steps[0] > this.opt.jog_window_s) this.steps.shift();
    const m = measure(landmarks, this.opt.min_visibility);
    if (!this.samples && this.base) {
      const moves = this.pushup(landmarks);
      if (!m || m.torso <= 0.02 || m.shoulderWidth <= 0.02) return moves;
      return moves.concat(this.standing(landmarks, m, now));
    }
    if (!m || m.torso <= 0.02 || m.shoulderWidth <= 0.02) return [];

    if (this.samples) {
      this.samples.push(m);
      if (now >= this.calibrateUntil && this.samples.length >= 5) {
        const pick = (key) => median(this.samples.map((s) => s[key]));
        this.base = {
          bodyX: pick("bodyX"), shoulderY: pick("shoulderY"), hipY: pick("hipY"),
          shoulderWidth: pick("shoulderWidth"), torso: pick("torso"),
        };
        this.samples = null;
        this.lane = 1;
        this.airborne = this.crouched = false;
      }
      return [];
    }
    return [];
  }

  // Push-ups (squat rule "pushup"): from the shoulders alone.
  pushup(landmarks) {
    if (this.rules.squat !== "pushup" || !landmarks) return [];
    const ls = landmarks[L_SHOULDER], rs = landmarks[R_SHOULDER];
    if (!seen(ls, 0.3) || !seen(rs, 0.3)) return [];
    const drop = ((ls.y + rs.y) / 2 - this.base.shoulderY) / this.base.torso;
    if (!this.crouched && drop > this.opt.pushup_drop) {
      this.crouched = true;
      return ["squat"];
    }
    if (this.crouched && drop < this.opt.pushup_rearm) this.crouched = false;
    return [];
  }

  // Everything else, from a frame in which shoulders and hips are clear.
  standing(landmarks, m, now) {
    const b = this.base;
    const side = (m.bodyX - b.bodyX) / b.shoulderWidth;   // + is the person's right
    const hipRise = (b.hipY - m.hipY) / b.torso;           // + is up
    const shoulderRise = (b.shoulderY - m.shoulderY) / b.torso;
    this.last = { side, hipRise, shoulderRise };
    const moves = [];

    // Lanes: where the body is, with hysteresis so the edge of a zone doesn't flicker.
    let zone = this.lane;
    if (this.lane === 1) {
      if (side > this.opt.lane_enter) zone = 2;
      else if (side < -this.opt.lane_enter) zone = 0;
    } else if (this.lane === 2) {
      if (side < -this.opt.lane_enter) zone = 0;
      else if (side < this.opt.lane_leave) zone = 1;
    } else {
      if (side > this.opt.lane_enter) zone = 2;
      else if (side > -this.opt.lane_leave) zone = 1;
    }
    if (!(this.rules.squat === "pushup" && this.crouched)) {   // on the floor, where the body is says nothing
      while (this.lane < zone) { this.lane += 1; moves.push("right"); }
      while (this.lane > zone) { this.lane -= 1; moves.push("left"); }
    }

    if (this.rules.jump === "star") {
      // Star jump: both hands up and the feet wide, at the same moment.
      const o = this.opt;
      const lw = landmarks[L_WRIST], rw = landmarks[R_WRIST];
      const armsUp = seen(lw, o.min_visibility) && seen(rw, o.min_visibility) &&
        (m.shoulderY - lw.y) / b.torso > o.star_arms && (m.shoulderY - rw.y) / b.torso > o.star_arms;
      const la = landmarks[L_ANKLE], ra = landmarks[R_ANKLE], lk = landmarks[L_KNEE], rk = landmarks[R_KNEE];
      let wide = false;
      if (seen(la, o.min_visibility) && seen(ra, o.min_visibility)) wide = Math.abs(la.x - ra.x) / b.shoulderWidth > o.star_feet;
      else if (seen(lk, o.min_visibility) && seen(rk, o.min_visibility)) wide = Math.abs(lk.x - rk.x) / b.shoulderWidth > o.star_knees;
      if (!this.airborne && armsUp && wide) {
        this.airborne = true;
        moves.push("jump");
      } else if (this.airborne && !armsUp) {
        this.airborne = false;
      }
    } else {
      // Jump: the whole body goes up. (Standing on tiptoe raises both too, but less.)
      const rise = Math.min(hipRise, shoulderRise);
      if (!this.airborne && rise > this.opt.jump_rise) {
        this.airborne = true;
        moves.push("jump");
      } else if (this.airborne && rise < this.opt.jump_rearm) {
        this.airborne = false;
      }
    }

    if (this.rules.squat === "squat") {
      // Squat: the shoulders come down. Landing from a jump dips them a little,
      // which is why the squat threshold is well above the jump's.
      const drop = -shoulderRise;
      if (!this.crouched && !this.airborne && drop > this.opt.squat_drop) {
        this.crouched = true;
        moves.push("squat");
      } else if (this.crouched && drop < this.opt.squat_rearm) {
        this.crouched = false;
      }
    }

    this.jog(landmarks, now);
    return moves;
  }

  // Jogging on the spot: the knees take turns being the higher one.
  jog(landmarks, now) {
    const lk = landmarks[L_KNEE], rk = landmarks[R_KNEE];
    if (!seen(lk, this.opt.min_visibility) || !seen(rk, this.opt.min_visibility)) return;
    this.kneesSeenAt = now;
    const lead = (rk.y - lk.y) / this.base.torso;   // + : the left knee is higher (y grows downward)
    const side = lead > this.opt.jog_step ? 1 : lead < -this.opt.jog_step ? -1 : 0;
    if (side !== 0 && side !== this.kneeSide) {
      if (this.kneeSide !== 0) this.steps.push(now);
      this.kneeSide = side;
    }
  }
}

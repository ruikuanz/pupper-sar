// Sound for Lane Hound: background music, and a sound for every move and
// every coin and crash, for both players.
//
// Everything is made in the browser with the Web Audio API, from oscillators
// and noise, so no sound files are needed and nothing is copied from another
// game. The music is an original loop in the style of an endless-runner theme:
// a hip-hop beat, a bass line and a short lead tune in D minor.
//
// The human's sounds come from the left speaker and Pupper's from the right,
// the same sides as their views, so you can hear who moved.
//
// Your own sound files can replace any of the sounds: put them in game/sounds/
// and name them in game/sounds/sounds.json (see game/sounds/README.md).
//
// Browsers only let a page make sound after a click or a key press, so the
// sound starts with the first press (Start, Space, an arrow key).

const PAN = { human: -0.55, pupper: 0.55 };
const BPM = 100;
const STEP_S = 60 / BPM / 4;   // one sixteenth note
const SWING_S = 0.025;         // every other sixteenth a little late: the beat swings
const LOOKAHEAD_S = 0.15;      // music is scheduled this far ahead
const MUSIC_LEVEL = 0.32;
const EFFECTS_LEVEL = 0.8;
const NAMES = ["music", "left", "right", "jump", "squat", "bolt", "crash", "countdown", "go", "over"];

// The music, one bar is 16 sixteenths. MIDI note numbers; 0 is a rest.
// Bass: D minor, B flat, C, A minor.
const BASS_ROOTS = [38, 34, 36, 33];
const BASS_STEPS = { 0: 0, 3: 0, 6: 12, 8: 0, 11: 7, 14: 0 };   // step: interval above the root
// Lead: four bars on the D minor pentatonic (D F G A C).
const LEAD = [
  { 0: 74, 3: 77, 6: 79, 8: 81, 11: 79, 14: 77 },
  { 0: 74, 2: 72, 4: 69, 8: 74, 10: 77 },
  { 0: 79, 3: 81, 6: 84, 8: 81, 11: 79, 13: 77 },
  { 0: 74, 4: 77, 6: 74, 8: 72, 12: 74 },
];
const KICK = new Set([0, 7, 10]);
const SNARE = new Set([4, 12]);

const freq = (midi) => 440 * 2 ** ((midi - 69) / 12);

export class Sound {
  constructor() {
    this.ctx = null;
    this.on = true;
    this.files = {};          // name -> AudioBuffer, for the sounds replaced by files
    this.playing = false;     // is the music on
    this.step = 0;            // the music's next sixteenth, counted from its start
    this.nextAt = 0;          // when that sixteenth plays (audio clock)
    this.timer = null;
    this.musicSource = null;  // the music file, when there is one
  }

  // Call on a click or key press: makes the audio context (or wakes it up).
  unlock() {
    if (!this.ctx) {
      const Context = window.AudioContext || window.webkitAudioContext;
      if (!Context) return;
      this.ctx = new Context();
      const ctx = this.ctx;
      this.out = ctx.createDynamicsCompressor();
      this.out.connect(ctx.destination);
      this.master = ctx.createGain();
      this.master.gain.value = this.on ? 1 : 0;
      this.master.connect(this.out);
      this.musicBus = ctx.createGain();
      this.musicBus.gain.value = MUSIC_LEVEL;
      this.musicBus.connect(this.master);
      this.effects = ctx.createGain();
      this.effects.gain.value = EFFECTS_LEVEL;
      this.effects.connect(this.master);
      this.noise = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
      const data = this.noise.getChannelData(0);
      for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
      this.loadFiles();
    }
    if (this.ctx.state === "suspended") this.ctx.resume();
  }

  setOn(on) {
    this.on = on;
    if (this.master) this.master.gain.setTargetAtTime(on ? 1 : 0, this.ctx.currentTime, 0.03);
  }

  async loadFiles() {
    let list = {};
    try {
      const response = await fetch("sounds/sounds.json");
      if (response.ok) list = await response.json();
    } catch {
      return;
    }
    for (const name of NAMES) {
      if (typeof list[name] !== "string" || !list[name]) continue;
      try {
        const bytes = await (await fetch(`sounds/${list[name]}`)).arrayBuffer();
        this.files[name] = await this.ctx.decodeAudioData(bytes);
      } catch (error) {
        console.warn(`sound ${name}: could not load sounds/${list[name]} (${error.message}); using the built-in one`);
      }
    }
    if (this.files.music && this.playing) {   // the file arrived after the music started
      this.stopMusic(0);
      this.startMusic();
    }
  }

  // ------------------------------------------------------------ the pieces
  // A gain that rises to `level` at `t` and dies away over `decay` seconds.
  envelope(t, level, decay, to) {
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, t);
    g.gain.exponentialRampToValueAtTime(level, t + 0.005);
    g.gain.exponentialRampToValueAtTime(0.0001, t + decay);
    g.connect(to);
    return g;
  }

  tone(type, t, f0, f1, decay, level, to, glide = decay) {
    const o = this.ctx.createOscillator();
    o.type = type;
    o.frequency.setValueAtTime(f0, t);
    if (f1 !== f0) o.frequency.exponentialRampToValueAtTime(f1, t + glide);
    o.connect(this.envelope(t, level, decay, to));
    o.start(t);
    o.stop(t + decay + 0.05);
    return o;
  }

  // Noise through a filter whose frequency moves from f0 to f1.
  hiss(t, filter, f0, f1, decay, level, to, q = 1) {
    const s = this.ctx.createBufferSource();
    s.buffer = this.noise;
    const f = this.ctx.createBiquadFilter();
    f.type = filter;
    f.Q.value = q;
    f.frequency.setValueAtTime(f0, t);
    if (f1 !== f0) f.frequency.exponentialRampToValueAtTime(f1, t + decay);
    s.connect(f);
    f.connect(this.envelope(t, level, decay, to));
    s.start(t, Math.random() * 0.5);
    s.stop(t + decay + 0.05);
  }

  panned(player) {
    const p = this.ctx.createStereoPanner();
    p.pan.value = PAN[player] ?? 0;
    p.connect(this.effects);
    return p;
  }

  file(name, to) {
    const s = this.ctx.createBufferSource();
    s.buffer = this.files[name];
    s.connect(to);
    s.start();
  }

  ready() {
    return this.ctx && this.ctx.state === "running";
  }

  // ------------------------------------------------------------ the game's sounds
  // A move a player has just made: "left", "right", "jump" or "squat".
  move(player, move) {
    if (!this.ready()) return;
    const t = this.ctx.currentTime;
    const to = this.panned(player);
    if (this.files[move]) return this.file(move, to);
    if (move === "left" || move === "right") {
      // A whoosh that sweeps across, towards the side of the move.
      to.pan.setValueAtTime((PAN[player] ?? 0) + (move === "left" ? 0.3 : -0.3), t);
      to.pan.linearRampToValueAtTime((PAN[player] ?? 0) + (move === "left" ? -0.3 : 0.3), t + 0.2);
      this.hiss(t, "bandpass", 700, 2600, 0.22, 0.9, to, 1.5);
    } else if (move === "jump") {
      // A springy rise.
      this.tone("square", t, 260, 820, 0.22, 0.18, to, 0.14);
      this.tone("sine", t, 520, 1640, 0.18, 0.25, to, 0.14);
      this.hiss(t, "highpass", 3000, 6000, 0.08, 0.2, to);
    } else if (move === "squat") {
      // A low slide.
      this.hiss(t, "lowpass", 2400, 260, 0.32, 0.9, to, 2);
      this.tone("sine", t, 220, 90, 0.25, 0.35, to);
    }
  }

  bolt(player) {
    if (!this.ready()) return;
    const t = this.ctx.currentTime;
    const to = this.panned(player);
    if (this.files.bolt) return this.file("bolt", to);
    this.tone("triangle", t, 1319, 1319, 0.08, 0.3, to);        // E6
    this.tone("triangle", t + 0.07, 1976, 1976, 0.22, 0.3, to); // B6
  }

  crash(player) {
    if (!this.ready()) return;
    const t = this.ctx.currentTime;
    const to = this.panned(player);
    if (this.files.crash) return this.file("crash", to);
    this.tone("sine", t, 140, 38, 0.45, 0.9, to, 0.3);
    this.hiss(t, "lowpass", 3000, 300, 0.4, 0.8, to);
    this.tone("sawtooth", t, 180, 60, 0.3, 0.12, to);
  }

  // 3, 2, 1 ...
  countdown() {
    if (!this.ready()) return;
    if (this.files.countdown) return this.file("countdown", this.effects);
    this.tone("square", this.ctx.currentTime, 660, 660, 0.14, 0.15, this.effects);
  }

  // ... go
  go() {
    if (!this.ready()) return;
    if (this.files.go) return this.file("go", this.effects);
    const t = this.ctx.currentTime;
    this.tone("square", t, 990, 990, 0.3, 0.15, this.effects);
    this.tone("square", t, 1485, 1485, 0.3, 0.06, this.effects);
  }

  // Both runs are over.
  over() {
    if (!this.ready()) return;
    if (this.files.over) return this.file("over", this.effects);
    const t = this.ctx.currentTime;
    [72, 67, 63, 60].forEach((m, i) => this.tone("triangle", t + i * 0.16, freq(m), freq(m), 0.3, 0.3, this.effects));
  }

  // ------------------------------------------------------------ the music
  startMusic() {
    if (!this.ctx || this.playing) return;
    this.playing = true;
    if (this.files.music) {
      const s = this.ctx.createBufferSource();
      s.buffer = this.files.music;
      s.loop = true;
      const g = this.ctx.createGain();
      s.connect(g);
      g.connect(this.musicBus);
      s.start();
      this.musicSource = { s, g };
      return;
    }
    this.step = 0;
    this.nextAt = this.ctx.currentTime + 0.05;
    this.timer = setInterval(() => this.schedule(), 25);
    this.schedule();
  }

  // Fade the music out over `fade` seconds.
  stopMusic(fade = 0.6) {
    if (!this.playing) return;
    this.playing = false;
    clearInterval(this.timer);
    this.timer = null;
    if (this.musicSource) {
      const { s, g } = this.musicSource;
      const t = this.ctx.currentTime;
      g.gain.setValueAtTime(g.gain.value, t);
      g.gain.linearRampToValueAtTime(0, t + fade + 0.01);
      s.stop(t + fade + 0.05);
      this.musicSource = null;
    }
  }

  schedule() {
    while (this.nextAt < this.ctx.currentTime + LOOKAHEAD_S) {
      this.playStep(this.step, this.nextAt + (this.step % 2 ? SWING_S : 0));
      this.step += 1;
      this.nextAt += STEP_S;
    }
  }

  playStep(step, t) {
    const bus = this.musicBus;
    const inBar = step % 16;
    const bar = Math.floor(step / 16) % 4;
    const loop = Math.floor(step / 64);
    if (KICK.has(inBar)) this.tone("sine", t, 150, 45, 0.22, 1.0, bus, 0.12);
    if (SNARE.has(inBar)) {
      this.hiss(t, "highpass", 1800, 1800, 0.16, 0.5, bus);
      this.tone("triangle", t, 220, 180, 0.08, 0.3, bus);
    }
    if (inBar % 2 === 0) this.hiss(t, "highpass", 8000, 8000, inBar === 14 ? 0.12 : 0.035, 0.18, bus);
    if (inBar in BASS_STEPS) {
      const o = this.ctx.createOscillator();
      o.type = "sawtooth";
      o.frequency.value = freq(BASS_ROOTS[bar] + BASS_STEPS[inBar]);
      const f = this.ctx.createBiquadFilter();
      f.type = "lowpass";
      f.frequency.setValueAtTime(900, t);
      f.frequency.exponentialRampToValueAtTime(200, t + 0.2);
      o.connect(f);
      f.connect(this.envelope(t, 0.4, 0.26, bus));
      o.start(t);
      o.stop(t + 0.3);
    }
    // The tune comes in on the second time round.
    if (loop > 0 && inBar in LEAD[bar]) {
      const m = LEAD[bar][inBar];
      const o = this.ctx.createOscillator();
      o.type = "square";
      o.frequency.value = freq(m);
      const f = this.ctx.createBiquadFilter();
      f.type = "lowpass";
      f.frequency.value = 2800;
      o.connect(f);
      f.connect(this.envelope(t, 0.12, 0.22, bus));
      o.start(t);
      o.stop(t + 0.25);
    }
  }
}

// Motion cues: which layer is turning, from how the visible stickers change frame to frame.
//
// Colors can't be read mid-turn (blur, fingers, a layer at 45°), but *where* the picture changes
// can: during a U turn only the top row of the front changes (plus the top row of each side face
// and every non-center sticker of the top face); during R only the right column; during F every
// front sticker except the center; during y everything. Every layer's pattern comes straight from
// the move permutations, so all faces the camera sees are used and the patterns stay consistent
// with the cube model.
//
// Frames where enough stickers change make up a burst; a burst whose pattern switches layer
// (R then U) is split. Each finished burst becomes a TurnEvent with a probability per layer, which
// the tracker uses to propose moves before it can read the result.

import { MOVE_PERMS } from "../cube/model";
import { labDist, type Lab } from "./colors";

/**
 * Layers a turn can move; each covers that base move in any amount (R, R', R2). "RL", "UD" and
 * "FB" are both outer layers of an axis turning in one burst (R' L', or R L' done together).
 */
export const LAYERS = ["U", "R", "F", "D", "L", "B", "M", "E", "S", "u", "r", "f", "d", "l", "b", "x", "y", "z", "RL", "UD", "FB"];

/** Sticker positions a layer's turn changes. */
export const movedBy = (layer: string): Uint8Array => MOVED[LAYERS.indexOf(layer)];

/** MOVED[l][i] = 1 when sticker position i changes during layer l's turn. */
const MOVED: Uint8Array[] = LAYERS.map((layer) => {
  const out = new Uint8Array(54);
  for (const b of layer) MOVE_PERMS.get(b)!.src.forEach((v, i) => v !== i && (out[i] = 1));
  return out;
});

// Wide and whole-cube moves are rarer than face turns; slices in between.
/** Log prior of each kind of turn (outer layers are the most common). Tunable for the benchmarks. */
export const TURN_PRIORS = { outer: 0, slice: -0.7, rotation: -0.5, wide: -1, pair: -1.2 };
let LAYER_PRIOR = priors();
function priors() {
  const p = TURN_PRIORS;
  return LAYERS.map((b) => (b.length === 2 ? p.pair : "URFDLB".includes(b) ? p.outer : "MES".includes(b) ? p.slice : "xyz".includes(b) ? p.rotation : p.wide));
}
/** Recompute after changing TURN_PRIORS. */
export function setTurnPriors(p: Partial<typeof TURN_PRIORS>) {
  Object.assign(TURN_PRIORS, p);
  LAYER_PRIOR = priors();
}

/** A finished burst of motion. */
export interface TurnEvent {
  /** ms of the first and last moving frame */
  t0: number;
  t1: number;
  /** probability per entry of LAYERS */
  p: number[];
  /** probability that the burst was no turn at all (a hand passing, the cube shifting) */
  pNone: number;
  frames: number;
  /** when another turn followed straight on: its first frame and layer (whose other stickers already show this turn's result) */
  after?: { t: number; layer: string };
  /** what the hands say the turn was: probability per turn, named from the camera's side */
  hand?: Map<string, number>;
}

/** Lab color per sticker position (U R F D L B x 9, camera-relative), or null where not seen. */
export type Sample = (Lab | null)[];

const CHANGED = 20; // a color change this big (labDist) counts as a sticker changing
const MIN_CHANGED = 2; // stickers that must change for a frame to count as moving
const QUIET_MS = 55; // stillness that ends a burst (two frames at 30 fps)
const COMPARE_MS = 25; // how far back the compared frame is
const MAX_GAP_MS = 350; // a burst with no face seen for this long ends

/** How much a color distance looks like a real change (0 = same color, 1 = clearly different). */
const changeLevel = (d: number) => Math.min(1, Math.max(0, (d - 7) / 22));
// Likelihood of a sticker's change level if its layer turned (it can keep its color, when the
// sticker that slid in has the same one) and if it didn't (a finger or glare can change it).
const likeMoved = (c: number) => 0.2 + 0.6 * c;
const likeStill = (c: number) => 0.94 - 0.88 * c;

interface BurstFrame {
  t: number;
  ll: Float64Array; // log-likelihood per layer
  none: number; // log-likelihood as random changes (a finger, or two turns blending)
}

/** Cost of starting another turn within a burst. */
export const MOTION = { segmentCost: 4 };

export interface FrameMotion {
  moving: boolean;
  /** number of stickers that changed since the previous frame */
  changed: number;
  /** most likely layer of this frame alone, when moving */
  layer?: string;
}

export class MotionDetector {
  private past: { t: number; s: Sample }[] = [];
  private prevT = 0;
  private burst: BurstFrame[] = [];
  private events: TurnEvent[] = [];
  /** frames still in a row (no burst running) */
  stillFrames = 0;

  /** Feed one frame. Returns this frame's motion; finished bursts are collected by take(). */
  push(t: number, s: Sample): FrameMotion {
    if (!s.some(Boolean)) {
      // Nothing seen: a long gap ends a running burst.
      if (this.burst.length && t - this.burst[this.burst.length - 1].t > MAX_GAP_MS) this.close();
      return { moving: false, changed: 0 };
    }
    // Compare with the frame about 1/30 s back whatever the frame rate, so a turn changes the
    // picture as much between compared frames at 60 fps as at 30.
    const back = this.past.filter((p) => p.t <= t - COMPARE_MS);
    const prevEntry = back.length ? back[back.length - 1] : this.past[0];
    this.past.push({ t, s });
    while (this.past.length > 8 || (this.past.length > 1 && this.past[1].t <= t - COMPARE_MS)) this.past.shift();
    const prev = prevEntry?.s ?? null;
    const dt = prevEntry ? t - prevEntry.t : Infinity;
    const gap = t - this.prevT;
    this.prevT = t;
    if (gap > MAX_GAP_MS && this.burst.length) this.close();
    if (!prev || dt > MAX_GAP_MS) return { moving: this.active, changed: 0 };

    // Per-position change probabilities where both frames saw the sticker.
    const idx: number[] = [], lp: number[] = [], lq: number[] = [];
    let changed = 0;
    for (let i = 0; i < 54; i++) {
      const a = s[i], b = prev[i];
      if (!a || !b) continue;
      const d = labDist(a, b);
      if (d > CHANGED) changed++;
      const c = changeLevel(d);
      idx.push(i);
      lp.push(Math.log(likeMoved(c)));
      lq.push(Math.log(likeStill(c)));
    }
    const moving = changed >= MIN_CHANGED && idx.length >= 5;
    if (!moving) {
      if (this.burst.length && t - this.burst[this.burst.length - 1].t >= QUIET_MS) this.close();
      if (!this.burst.length) this.stillFrames++;
      return { moving: false, changed };
    }
    this.stillFrames = 0;

    // Log-likelihood of this frame's change pattern under each layer, and under "no turn"
    // (stickers change at random, e.g. a finger sliding across).
    const ll = new Float64Array(LAYERS.length);
    for (let l = 0; l < LAYERS.length; l++) {
      const m = MOVED[l];
      let v = 0;
      for (let k = 0; k < idx.length; k++) v += m[idx[k]] ? lp[k] : lq[k];
      ll[l] = v;
    }
    // "No turn": each visible sticker changes independently with the frame's own change rate.
    // (Capped: a frame where nearly everything changes is a rotation or a turn, not a finger.)
    const rate = Math.min(0.4, Math.max(0.1, changed / idx.length));
    let none = 0;
    for (let k = 0; k < idx.length; k++) none += Math.log(Math.exp(lp[k]) * rate + Math.exp(lq[k]) * (1 - rate));
    none -= 2; // a pattern a layer explains equally well is a turn

    let best = 0;
    for (let l = 1; l < LAYERS.length; l++) if (ll[l] + LAYER_PRIOR[l] > ll[best] + LAYER_PRIOR[best]) best = l;
    this.burst.push({ t, ll, none });
    return { moving: true, changed, layer: LAYERS[best] };
  }

  /** Bursts finished since the last call. */
  take(): TurnEvent[] {
    const e = this.events;
    this.events = [];
    return e;
  }

  /** End a running burst now (the solve stopped). */
  flush(): TurnEvent[] {
    if (this.burst.length) this.close();
    return this.take();
  }

  /**
   * The face's grid jumped (it was found somewhere else, or another face became the front):
   * the next frame can't be compared sticker by sticker with this one.
   */
  rebase() {
    this.past = [];
  }

  get active(): boolean {
    return this.burst.length > 0;
  }

  /**
   * Split the finished burst into turns: choose segments, each one layer, that best explain the
   * frames, paying MOTION.segmentCost per turn. A frame between two turns (both moving at once) can be
   * left out as noise. Each turn becomes an event.
   */
  private close() {
    const fr = this.burst;
    this.burst = [];
    const n = fr.length, L = LAYERS.length;
    if (!n) return;
    // prefix sums of each layer's log-likelihood
    const pre = Array.from({ length: n + 1 }, () => new Float64Array(L));
    for (let k = 0; k < n; k++) for (let l = 0; l < L; l++) pre[k + 1][l] = pre[k][l] + fr[k].ll[l];
    const segScore = (i: number, j: number) => {
      // frames i..j-1 as one turn of the best layer
      let best = -Infinity, bl = 0;
      for (let l = 0; l < L; l++) {
        const v = pre[j][l] - pre[i][l] + LAYER_PRIOR[l];
        if (v > best) [best, bl] = [v, l];
      }
      return [best - MOTION.segmentCost, bl] as const;
    };
    // dp[j] = best score for frames 0..j-1; back[j] = [start of last piece, layer or -1 for a noise frame]
    const dp = new Float64Array(n + 1).fill(-Infinity);
    const back: [number, number][] = new Array(n + 1);
    dp[0] = 0;
    for (let j = 1; j <= n; j++) {
      const noise = dp[j - 1] + fr[j - 1].none;
      if (noise > dp[j]) [dp[j], back[j]] = [noise, [j - 1, -1]];
      for (let i = Math.max(0, j - 40); i < j; i++) {
        const [v, l] = segScore(i, j);
        if (dp[i] + v > dp[j]) [dp[j], back[j]] = [dp[i] + v, [i, l]];
      }
    }
    const pieces: [number, number][] = [];
    for (let j = n; j > 0; j = back[j][0]) if (back[j][1] >= 0) pieces.unshift([back[j][0], j]);
    // A burst that is all noise is still reported, so the tracker can decide.
    if (!pieces.length) pieces.push([0, n]);
    pieces.forEach(([i, j], q) => {
      // Frames of one turn are strongly correlated, so temper the summed evidence.
      const temp = 1 / Math.sqrt(j - i);
      let none = 0;
      for (let k = i; k < j; k++) none += fr[k].none;
      const scores = [...Array.from({ length: L }, (_, l) => (pre[j][l] - pre[i][l] + LAYER_PRIOR[l]) * temp), none * temp];
      const mx = Math.max(...scores);
      const ex = scores.map((v) => Math.exp(v - mx));
      const z = ex.reduce((a, b) => a + b, 0);
      const p = ex.map((v) => v / z);
      const next = pieces[q + 1];
      this.events.push({
        t0: fr[i].t,
        t1: fr[j - 1].t,
        p: p.slice(0, L),
        pNone: p[L],
        frames: j - i,
        after: next ? { t: fr[next[0]].t, layer: LAYERS[segScore(next[0], next[1])[1]] } : undefined,
      });
    });
  }
}

// ---------------------------------------------------------------------------
// Hands: stickers under a finger can't be read and their "changes" are the finger moving.

/** Bones of MediaPipe's 21-point hand, as landmark index pairs. */
const BONES = [
  [0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

export interface Pt {
  x: number;
  y: number;
  z?: number;
}

function segDist(p: Pt, a: Pt, b: Pt): number {
  const vx = b.x - a.x, vy = b.y - a.y;
  const L = vx * vx + vy * vy;
  const u = L ? Math.max(0, Math.min(1, ((p.x - a.x) * vx + (p.y - a.y) * vy) / L)) : 0;
  return Math.hypot(p.x - a.x - u * vx, p.y - a.y - u * vy);
}

/**
 * Which of a face's sticker centers are covered by a hand. Points are raw (unmirrored) frame
 * fractions; `aspect` is width / height, so distances are measured in real proportions.
 */
export function coveredByHands(centers: Pt[], hands: Pt[][], aspect: number): boolean[] {
  if (!hands.length || centers.length < 2) return centers.map(() => false);
  const sc = (p: Pt) => ({ x: p.x * aspect, y: p.y });
  const cs = centers.map(sc);
  const pitch = Math.hypot(cs[0].x - cs[1].x, cs[0].y - cs[1].y);
  const r = pitch * 0.42;
  const hs = hands.map((h) => h.map(sc));
  return cs.map((c) => hs.some((h) => h.length >= 21 && BONES.some(([a, b]) => segDist(c, h[a], h[b]) < r)));
}

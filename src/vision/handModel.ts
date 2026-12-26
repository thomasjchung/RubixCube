// Reading turns from the hands: a small model, trained on the solver's own paced test drills,
// that names the turn from how the wrists and fingers moved around it. It sees what the cube
// can't when fingers cover the turning layer (R vs R', a U pushed by a hidden finger).
//
// Features (must match the training script exactly): the solver's right hand is the one left of
// the cube's front center in the picture (a camera facing the solver), the left hand the other.
// Each hand's 21 points are taken relative to its wrist and scaled by the wrist-to-middle-knuckle
// length; over a window centred on the turn, the change of 8 key points (wrist, thumb tip, index
// knuckle and tip, middle knuckle and tip, pinky knuckle and tip) and of the wrist's position and
// the hand's size, at 4 moments after the window's start.

import type { Pt } from "./motion";
import { HAND_MODEL } from "./handModelWeights";

export interface HandFrame {
  t: number;
  /** solver's right and left hand: 21 points each (x, y, z), or null when not seen */
  right: Pt[] | null;
  left: Pt[] | null;
}

/** Split a frame's hands into the solver's right and left (camera facing the solver). */
export function sortHands(hands: Pt[][], cubeX: number): { right: Pt[] | null; left: Pt[] | null } {
  let right: Pt[] | null = null, left: Pt[] | null = null;
  for (const h of hands) {
    if (h.length < 21) continue;
    if (h[0].x < cubeX) right = h;
    else left = h;
  }
  return { right, left };
}

function norm(a: Pt[]) {
  const sc = Math.hypot(a[9].x - a[0].x, a[9].y - a[0].y) || 1;
  const w = a[0];
  return { rel: a.map((p) => [(p.x - w.x) / sc, (p.y - w.y) / sc, ((p.z ?? 0) - (w.z ?? 0)) / sc]), w, sc };
}

/** The nearest frame in time with that hand seen (looking up to 3 frames either way). */
function at(frames: HandFrame[], hand: "right" | "left", t: number): Pt[] | null {
  let i = 0, best = Infinity;
  frames.forEach((f, k) => {
    const d = Math.abs(f.t - t);
    if (d < best) [best, i] = [d, k];
  });
  for (let k = 0; k < 4; k++)
    for (const j of [i - k, i + k]) if (j >= 0 && j < frames.length && frames[j][hand]) return frames[j][hand];
  return null;
}

export function handFeatures(frames: HandFrame[], t0: number, t1: number): number[] {
  const { key, n } = HAND_MODEL;
  const out: number[] = [];
  const per = key.length * 3 + 3;
  for (const hand of ["right", "left"] as const) {
    const ref = at(frames, hand, t0);
    if (!ref) {
      for (let k = 0; k < (n - 1) * per; k++) out.push(0);
      continue;
    }
    const r = norm(ref);
    for (let s = 1; s < n; s++) {
      const b = at(frames, hand, t0 + ((t1 - t0) * s) / (n - 1));
      if (!b) {
        for (let k = 0; k < per; k++) out.push(0);
        continue;
      }
      const q = norm(b);
      for (const k of key) for (let c = 0; c < 3; c++) out.push(q.rel[k][c] - r.rel[k][c]);
      out.push((q.w.x - r.w.x) / r.sc, (q.w.y - r.w.y) / r.sc, (q.sc - r.sc) / r.sc);
    }
  }
  return out;
}

/** How much the fingers moved (relative to the wrist) from one frame to the next, both hands. */
export function handSpeed(a: HandFrame, b: HandFrame): number {
  let v = 0;
  for (const hand of ["right", "left"] as const) {
    const p = a[hand], q = b[hand];
    if (!p || !q) continue;
    const ra = norm(p).rel, rb = norm(q).rel;
    let s = 0;
    for (let k = 0; k < 21; k++) s += Math.hypot(rb[k][0] - ra[k][0], rb[k][1] - ra[k][1]);
    v += s / 21;
  }
  return v;
}

/** Probability of each turn (as the solver names it) for a turn centred at `t`. */
export function handTurnProbs(frames: HandFrame[], t: number): Map<string, number> {
  const { halfWindow, mean, scale, coef, intercept, classes } = HAND_MODEL;
  const x = handFeatures(frames, t - halfWindow, t + halfWindow).map((v, i) => (v - mean[i]) / (scale[i] || 1));
  const logits = coef.map((row, c) => row.reduce((s, w, i) => s + w * x[i], intercept[c]));
  const mx = Math.max(...logits);
  const e = logits.map((l) => Math.exp(l - mx));
  const z = e.reduce((a, b) => a + b, 0);
  return new Map(classes.map((c, i) => [c, e[i] / z]));
}

/** The moment in [t0, t1] when the fingers moved most: where to centre a turn's window. */
export function handPeak(frames: HandFrame[], t0: number, t1: number): number | null {
  let best = -1, at = null as number | null;
  for (let i = 1; i < frames.length; i++) {
    const f = frames[i];
    if (f.t < t0 || f.t > t1) continue;
    const v = handSpeed(frames[i - 1], f);
    if (v > best) [best, at] = [v, f.t];
  }
  return at;
}

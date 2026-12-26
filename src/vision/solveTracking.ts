// Camera move tracking for one solve: turns what the face detector sees each frame into readings
// for the move tracker (when the cube is still) and motion cues (while it's turning).
//
// Pure data in, so the same code runs live in the browser and offline on a recorded solve log
// (npm run replay -- solve.json).

import type { State } from "../cube/model";
import { classifyLive, rgbToLab, type Lab, type RGB } from "./colors";
import { coveredByHands, LAYERS, MotionDetector, movedBy, type FrameMotion, type Pt, type Sample, type TurnEvent } from "./motion";
import { MoveTracker } from "./tracker";
import { handPeak, HandFrame, handTurnProbs, sortHands } from "./handModel";
import { mirrorY2 } from "../cube/model";

export interface FaceSample {
  /** sticker centers, raw (unmirrored) frame fractions */
  centers: Pt[];
  /** sampled color per sticker */
  colors: RGB[];
  /** stickers actually seen (the rest predicted) */
  seen: number;
  /** per sticker, how uniform it looks (low when caught mid-turn) */
  uniform?: number[];
}

export interface FrameInput {
  front: FaceSample | null;
  /** faces around the front: side 0 top, 1 right, 2 bottom, 3 left, in standard sticker order */
  sides: (FaceSample & { side: number })[];
  /** hand landmarks (21 per hand), raw frame fractions */
  hands: Pt[][];
  /** each hand's side as the hand detector labels it ("Left" / "Right") */
  handedness?: string[];
  /** frame width / height */
  aspect: number;
  /** how the face detector's best fit moved against the grid it held (see LiveView.shift) */
  shift?: { dx: number; dy: number; rot: number };
}

export interface FrameResult {
  /** color per front sticker (-1 unknown or under a finger) */
  front: number[] | null;
  sides: { side: number; colors: number[] }[];
  motion: FrameMotion;
}

/** Recorded solve, for replaying the tracker offline. */
export interface SolveLog {
  version: 1;
  start: number[];
  means: Lab[];
  frames: { t: number; input: FrameInput }[];
  /** the color kept on top all solve, if the solver never turns the cube over */
  up?: number;
  /** whether the camera faced the solver (turns are named from the camera's side, mirrored) */
  facing?: boolean;
  /** a paced drill: when each move was called out (ms since the start), for learning what turns look like */
  cues?: { move: string; t: number }[];
  /** for a test drill: its name and the moves really done (as the solver names them) */
  drill?: string;
  expected?: string[];
  /** what the live tracker produced */
  moves?: { move: string; t?: number; t0?: number }[];
  ms?: number;
}

const SIDE_FACE = [0, 1, 3, 4];
const SIDE_MIN_SEEN = 7; // side faces are seen at an angle; only read well-seen ones
const SIDE_MIN_SEEN_MOTION = 6;
const VOTE_FRAMES = 3;
const VOTE_MS = 66;
/** per move a reading needs that no motion explains, when the motion detector was watching */
const FREE_PENALTY = 0.6;
/** stickers that must change for a reading to need confirming, and the frames that confirm it */
const BIG_CHANGE = 4;
const CONFIRM_FRAMES = 3;
const SETTLE_FRAMES = 3;
/** after this long without a reading, take a looser one */
const STALE_MS = Infinity;
/** a hand-only turn is the fastest finger motion within this many ms either side */
const HAND_SEP = 450;
const DURING_WEIGHT = 0.15;
/** a sticker less uniform than this is caught mid-turn (or under glare): not read */
const MIN_UNIFORM = 0.55;
/** known stickers a reading needs on its main face */
const MIN_KNOWN = 5;
const ROTATION_WINDOW_MS = 250;
const CENTER_FRAMES = 4;

export class SolveTracking {
  /** after this long without a reading, take a looser one (Infinity: never) */
  static staleMs = STALE_MS;
  /** how long a reading must hold still, ms */
  static voteMs = VOTE_MS;
  static minKnown = MIN_KNOWN;
  static minUniform = MIN_UNIFORM;
  /** also take turns seen only in the hands */
  static handEvents = true;
  /** check the stickers a turn isn't moving on every frame of it */
  static duringChecks = true;
  readonly tracker: MoveTracker;
  readonly motion = new MotionDetector();
  /** every motion burst seen, for the solve log */
  readonly events: TurnEvent[] = [];
  private history: Record<number, number[]>[] = [];
  private historyT: number[] = [];
  /** readings of the frames of the running burst, by time */
  private prevGrid: { x: number; y: number; pitch: number } | null = null;
  private prevFront = -1;
  private accepted: number[] | null = null;
  private settled = 0;
  private handFrames: HandFrame[] = [];
  private lastHandPeak = -Infinity;
  private cubeTurns: { t0: number; t1: number }[] = [];
  private cubeX = 0.5;
  /** how many frames passed each condition for a reading (for tuning) */
  readonly gates = { frames: 0, quiet: 0, settled: 0, still: 0, known: 0, read: 0 };
  private lastRead = 0;
  /** last time the facing center's color changed, and the center color that was steady before */
  private rotatedAt = -1;
  private stableCenter = -1;
  private centerRun = { c: -1, n: 0, t: 0 };
  /** recent large moves of the face detector's fit, for telling rotations apart */
  private shifts: { t: number; dx: number; dy: number; rot: number }[] = [];
  private pending: { front: number[]; n: number } | null = null;
  private burstViews = new Map<number, Record<number, number[]>>();
  private frames = 0;
  private watched = 0;
  last: FrameMotion = { moving: false, changed: 0 };

  /**
   * `up`: the color kept on top the whole solve, when the solver never turns the cube over (white
   * on the bottom: yellow). A face read with that center is the top face, wherever the detector
   * found it, and the tracker only considers y rotations.
   */
  constructor(start: State, private means: Lab[], private opts: { up?: number; mirror?: boolean } = {}) {
    this.tracker = new MoveTracker(start, opts);
  }

  /** A camera a little above the cube sees the top face too; if that's what the detector called the front, put it on top. */
  private upright(input: FrameInput): FrameInput {
    const up = this.opts.up;
    if (up === undefined || !input.front || classifyLive(input.front.colors[4], this.means) !== up) return input;
    const below = input.sides.find((s) => s.side === 2);
    const top = { side: 0, ...input.front };
    return {
      ...input,
      front: below ? { centers: below.centers, colors: below.colors, seen: below.seen, uniform: below.uniform } : null,
      sides: [top],
      shift: undefined,
    };
  }

  frame(raw: FrameInput, t: number): FrameResult {
    // Hands, as the solver's right and left (camera facing the solver), for reading turns from them.
    if (raw.front) this.cubeX = raw.front.centers[4].x;
    this.handFrames.push({ t, ...sortHands(raw.hands, this.cubeX) });
    while (this.handFrames.length && this.handFrames[0].t < t - 2500) this.handFrames.shift();
    if (SolveTracking.handEvents) this.handTurns(t);
    // A face from the color-only fallback finder (no outlines, so no uniformity measured) is often
    // a patch of wall or skin that happens to look like stickers: not used for tracking.
    if (raw.front && !raw.front.uniform) raw = { ...raw, front: null, sides: [] };
    const input = this.upright(raw);
    const view: Record<number, number[]> = {};
    const sample: Sample = new Array(54).fill(null);
    const result: FrameResult = { front: null, sides: [], motion: this.last };
    const faces: [number, FaceSample, number][] = [
      ...(input.front ? [[2, input.front, -1] as [number, FaceSample, number]] : []),
      ...input.sides.map((s) => [SIDE_FACE[s.side], s, s.side] as [number, FaceSample, number]),
    ];
    for (const [f, fs, side] of faces) {
      const covered = coveredByHands(fs.centers, input.hands, input.aspect);
      // Under a finger, trust only a color that isn't skin-like (the finger may just be beside it).
      const reading = fs.colors.map((rgb, k) =>
        (covered[k] && skinLike(rgb)) || (fs.uniform && fs.uniform[k] < SolveTracking.minUniform) ? -1 : classifyLive(rgb, this.means),
      );
      if (f === 2) result.front = reading;
      // (the top face read as the main face, the camera above the cube, counts like a front)
      const main = f === 2 || (f === 0 && !input.front && this.opts.up !== undefined);
      if (main || fs.seen >= SIDE_MIN_SEEN) {
        view[f] = reading;
        if (side >= 0) result.sides.push({ side, colors: reading });
      }
      if (main || fs.seen >= SIDE_MIN_SEEN_MOTION)
        fs.colors.forEach((rgb, k) => {
          // Fingers sit right where layers turn, so a sticker by a finger still counts unless
          // what was sampled is the finger itself.
          if (!(covered[k] && skinLike(rgb))) sample[f * 9 + k] = rgbToLab(rgb);
        });
    }

    // A grid that jumped since the last frame makes every sticker look changed; that's the
    // detector, not a turn.
    if (input.front) {
      const c = input.front.centers;
      const pitch = Math.hypot((c[0].x - c[1].x) * input.aspect, c[0].y - c[1].y);
      const p = this.prevGrid;
      if (p && (Math.hypot((c[4].x - p.x) * input.aspect, c[4].y - p.y) > 0.6 * p.pitch || Math.abs(pitch / p.pitch - 1) > 0.3 || input.front.colors.length !== 9 || this.prevFront !== result.front?.[4]))
      {
        this.motion.rebase();
        this.settled = 0;
      } else this.settled++;
      // The face toward the camera changed (its center is another color): the cube was rotated,
      // or the hold changed, which for a camera-relative tracker is the same thing.
      // (Only once the new center has held for a few frames: a misread center is no rotation.)
      const center = result.front?.[4] ?? -1;
      if (center >= 0) {
        if (center === this.centerRun.c) this.centerRun.n++;
        else this.centerRun = { c: center, n: 1, t };
        if (this.centerRun.n === CENTER_FRAMES) {
          if (this.stableCenter >= 0 && center !== this.stableCenter) this.rotatedAt = this.centerRun.t;
          this.stableCenter = center;
        }
      }
      this.prevGrid = { x: c[4].x, y: c[4].y, pitch };
      this.prevFront = result.front?.[4] ?? -1;
    }
    if (input.shift && (Math.hypot(input.shift.dx, input.shift.dy) > 0.4 || Math.abs(input.shift.rot) > 0.15)) {
      this.shifts.push({ t, ...input.shift });
      while (this.shifts.length && this.shifts[0].t < t - 2000) this.shifts.shift();
    }
    this.last = result.motion = this.motion.push(t, sample);
    if (result.motion.moving) this.burstViews.set(t, view);
    for (const ev of this.motion.take()) {
      // While this turn ran, the stickers it wasn't moving still showed the cube as it was
      // before it: a mild check on each of those frames.
      if (SolveTracking.duringChecks) {
        const top = LAYERS[ev.p.indexOf(Math.max(...ev.p))];
        const moving = movedBy(top);
        for (const [ft, v] of this.burstViews) {
          if (ft < ev.t0 || ft > ev.t1) continue;
          const partial: Record<number, number[]> = {};
          for (const [f, colors] of Object.entries(v)) partial[Number(f)] = colors.map((c, k) => (moving[Number(f) * 9 + k] ? -1 : c));
          this.tracker.check(partial, DURING_WEIGHT);
        }
      }
      this.turned(ev);
      // Another turn followed straight on: the stickers that turn isn't moving already show how
      // far this one went (R vs R' vs R2).
      const v = ev.after && this.burstViews.get(ev.after.t);
      if (v && ev.after) {
        const moving = movedBy(ev.after.layer);
        const partial: Record<number, number[]> = {};
        for (const [f, colors] of Object.entries(v)) partial[Number(f)] = colors.map((c, k) => (moving[Number(f) * 9 + k] ? -1 : c));
        this.tracker.check(partial);
      }
    }
    if (!this.motion.active) this.burstViews.clear();
    this.frames++;
    if (input.front) this.watched++;
    if (!input.front && !(this.opts.up !== undefined && view[0])) {
      this.history = [];
      this.historyT = [];
      return result;
    }
    this.history.push(view);
    this.historyT.push(t);
    // Vote over the last VOTE_MS (at least VOTE_FRAMES frames): a layer turned slowly looks still
    // between the moments its stickers flip, so stillness has to last a while to count.
    while (this.history.length > VOTE_FRAMES && t - this.historyT[1] >= SolveTracking.voteMs) {
      this.history.shift();
      this.historyT.shift();
    }

    // Read the cube whenever it's still, voting each sticker over the last few frames so a single
    // flickering sticker doesn't block (or corrupt) the reading, and only once the face grid has
    // stayed put for a few frames (mid-rotation, the grid hops between faces and reads a mix).
    const span = this.historyT.length ? t - this.historyT[0] : 0;
    const still = !result.motion.moving && !this.motion.active && this.history.length >= VOTE_FRAMES && span >= SolveTracking.voteMs - 20 && this.settled >= SETTLE_FRAMES;
    // Fast solving is never still for long: when no reading has come for a while, take what two
    // frames agree on, leaving out the layer turning right now.
    const stale = t - this.lastRead > SolveTracking.staleMs && this.history.length >= 2 && this.settled >= 1;
    const g = this.gates;
    g.frames++;
    if (!result.motion.moving && !this.motion.active) g.quiet++;
    if (this.settled >= SETTLE_FRAMES) g.settled++;
    if (still) g.still++;
    if (still || stale) {
      let voted = vote(still ? this.history : this.history.slice(-2));
      if (!still && result.motion.moving && result.motion.layer) {
        const moving = movedBy(result.motion.layer);
        voted = Object.fromEntries(Object.entries(voted).map(([f, cs]) => [f, cs.map((c, k) => (moving[Number(f) * 9 + k] ? -1 : c))]));
      }
      // The main face: the front, or (cube kept upright, camera above) the top face alone.
      const main = voted[2] ?? (this.opts.up !== undefined ? voted[0] : undefined);
      const enough = !!main && main.filter((c) => c >= 0).length >= SolveTracking.minKnown;
      if (enough) g.known++;
      if (main && enough && (stale || this.confirmed(main))) {
        g.read++;
        this.tracker.observe(voted, t, FREE_PENALTY * (this.watched / Math.max(1, this.frames)));
        this.frames = this.watched = 0;
        this.accepted = main;
        this.lastRead = t;
        this.pending = null;
      }
    }
    return result;
  }

  finish(t: number) {
    for (const ev of this.motion.flush()) this.turned(ev);
    return this.tracker.finish(t);
  }

  liveNotation(): string[] {
    return this.tracker.liveNotation();
  }

  /**
   * A reading very different from the last one believed has to hold for a few frames first: a
   * face grid that slid onto the wrong stickers (fingers, a face at an angle) gives a reading that
   * looks like many turns, but only for a frame or two.
   */
  private confirmed(front: number[]): boolean {
    const differs = (a: number[], b: number[]) => a.filter((c, k) => c >= 0 && b[k] >= 0 && c !== b[k]).length;
    if (!this.accepted || differs(front, this.accepted) < BIG_CHANGE) {
      this.pending = null;
      return true;
    }
    if (this.pending && differs(front, this.pending.front) <= 1) this.pending.n++;
    else this.pending = { front, n: 1 };
    return this.pending.n >= CONFIRM_FRAMES;
  }

  /**
   * Turns seen only in the hands: a moment the fingers moved most within HAND_SEP ms either side,
   * with no turn the cube's own motion reported around it (fingers can hide the turning layer
   * completely), becomes a turn named by the hand model.
   */
  private handTurns(t: number) {
    const fr = this.handFrames;
    const tp = t - HAND_SEP;
    if (fr.length < 3 || fr[0].t > tp - HAND_SEP || tp <= this.lastHandPeak) return;
    const peak = handPeak(fr, tp - HAND_SEP, t);
    if (peak === null || Math.abs(peak - tp) > 40) return;
    this.lastHandPeak = peak;
    if (this.motion.active || this.cubeTurns.some((c) => c.t0 - 250 <= peak && peak <= c.t1 + 250)) return;
    const probs = handTurnProbs(fr, peak);
    const hand = new Map<string, number>();
    for (const [mv, p] of probs) hand.set(this.opts.mirror ? mirrorY2(mv) : mv, p);
    const p = LAYERS.map((b) => [...hand].filter(([mv]) => mv[0] === b && b.length === 1).reduce((a, [, v]) => a + v, 0));
    const z = p.reduce((a, b) => a + b, 0) || 1;
    this.turned({ t0: peak - 150, t1: peak + 150, p: p.map((v) => v / z), pNone: 0.35, frames: 0, hand }, false);
  }

  /** Attach what the hands say the turn was, from the moment in it the fingers moved most. */
  private withHands(ev: TurnEvent): TurnEvent {
    if (!this.handFrames.length) return ev;
    const peak = handPeak(this.handFrames, ev.t0 - 150, ev.t1 + 150);
    if (peak === null) return ev;
    const probs = handTurnProbs(this.handFrames, peak);
    const hand = new Map<string, number>();
    for (const [mv, p] of probs) hand.set(this.opts.mirror ? mirrorY2(mv) : mv, p);
    return { ...ev, hand };
  }

  private turned(ev: TurnEvent, fromCube = true) {
    if (fromCube) {
      ev = this.withHands(ev);
      this.cubeTurns.push({ t0: ev.t0, t1: ev.t1 });
      if (this.cubeTurns.length > 20) this.cubeTurns.shift();
    }
    // Motion around a change of the facing center is a rotation, whatever layer pattern the
    // frames showed while the grid hopped from face to face. (Slices and wide turns move the
    // center too, but counting them here measured worse: they're rarer, and their own pattern
    // usually names them.)
    if (this.rotatedAt >= 0 && ev.t0 - ROTATION_WINDOW_MS <= this.rotatedAt && this.rotatedAt <= ev.t1 + ROTATION_WINDOW_MS) {
      const rot = LAYERS.map((b) => "xyz".includes(b));
      const z = ev.p.reduce((a, p, l) => a + (rot[l] ? p : 0), 0) || 1;
      const nRot = rot.filter(Boolean).length;
      // Which way the face grid slid while it happened tells the axis: sideways is y, up or down
      // is x, spinning in place is z.
      const near = this.shifts.filter((sh) => sh.t >= ev.t0 - 100 && sh.t <= ev.t1 + ROTATION_WINDOW_MS);
      const axisW: Record<string, number> = { x: 0.3, y: 0.3, z: 0.3 };
      for (const sh of near) {
        const d = Math.hypot(sh.dx, sh.dy);
        // spinning in place is z; a fit that slid away (often onto a face seen at an angle) says
        // nothing about spin
        if (d < 0.5) axisW.z += Math.abs(sh.rot) * 3;
        else {
          axisW.y += Math.abs(sh.dx);
          axisW.x += Math.abs(sh.dy);
        }
      }
      const wSum = axisW.x + axisW.y + axisW.z;
      ev = {
        ...ev,
        p: ev.p.map((p, l) => (rot[l] ? 0.6 * (near.length ? axisW[LAYERS[l]] / wSum : (p / z + 1 / nRot) / 2) : 0.1 * p)),
        pNone: 0.3,
      };
    }
    this.events.push(ev);
    this.tracker.motion(ev);
  }
}

/** Skin seen by a webcam: light, warm, and much less saturated than an orange or red sticker. */
export function skinLike(rgb: RGB): boolean {
  const [L, a, b] = rgbToLab(rgb);
  const c = Math.hypot(a, b), h = (Math.atan2(b, a) * 180) / Math.PI;
  return L > 40 && c > 8 && c < 48 && h > 20 && h < 80;
}

/** Per sticker, the color most of the frames agree on (-1 without a majority). */
function vote(history: Record<number, number[]>[]): Record<number, number[]> {
  const latest = history[history.length - 1];
  const out: Record<number, number[]> = {};
  for (const key of Object.keys(latest)) {
    const f = Number(key);
    const frames = history.map((h) => h[f]).filter(Boolean);
    const need = frames.length;
    out[f] = latest[f].map((_, k) => {
      const counts = new Map<number, number>();
      for (const fr of frames) counts.set(fr[k], (counts.get(fr[k]) ?? 0) + 1);
      let best = -1, n = 0;
      for (const [c, m] of counts) if (m > n) [best, n] = [c, m];
      return n >= need ? best : -1;
    });
  }
  return out;
}

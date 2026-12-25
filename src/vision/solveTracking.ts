// Camera move tracking for one solve: turns what the face detector sees each frame into readings
// for the move tracker (when the cube is still) and motion cues (while it's turning).
//
// Pure data in, so the same code runs live in the browser and offline on a recorded solve log
// (npm run replay -- solve.json).

import type { State } from "../cube/model";
import { classifyLive, rgbToLab, type Lab, type RGB } from "./colors";
import { coveredByHands, MotionDetector, movedBy, type FrameMotion, type Pt, type Sample, type TurnEvent } from "./motion";
import { MoveTracker } from "./tracker";

export interface FaceSample {
  /** sticker centers, raw (unmirrored) frame fractions */
  centers: Pt[];
  /** sampled color per sticker */
  colors: RGB[];
  /** stickers actually seen (the rest predicted) */
  seen: number;
}

export interface FrameInput {
  front: FaceSample | null;
  /** faces around the front: side 0 top, 1 right, 2 bottom, 3 left, in standard sticker order */
  sides: (FaceSample & { side: number })[];
  /** hand landmarks (21 per hand), raw frame fractions */
  hands: Pt[][];
  /** frame width / height */
  aspect: number;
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
  /** what the live tracker produced */
  moves?: { move: string; t?: number; t0?: number }[];
  ms?: number;
}

const SIDE_FACE = [0, 1, 3, 4];
const SIDE_MIN_SEEN = 7; // side faces are seen at an angle; only read well-seen ones
const SIDE_MIN_SEEN_MOTION = 6;
const VOTE_FRAMES = 3;
/** per move a reading needs that no motion explains, when the motion detector was watching */
const FREE_PENALTY = 0.6;

export class SolveTracking {
  readonly tracker: MoveTracker;
  readonly motion = new MotionDetector();
  /** every motion burst seen, for the solve log */
  readonly events: TurnEvent[] = [];
  private history: Record<number, number[]>[] = [];
  /** readings of the frames of the running burst, by time */
  private prevGrid: { x: number; y: number; pitch: number } | null = null;
  private prevFront = -1;
  private burstViews = new Map<number, Record<number, number[]>>();
  private frames = 0;
  private watched = 0;
  last: FrameMotion = { moving: false, changed: 0 };

  constructor(start: State, private means: Lab[]) {
    this.tracker = new MoveTracker(start);
  }

  frame(input: FrameInput, t: number): FrameResult {
    const view: Record<number, number[]> = {};
    const sample: Sample = new Array(54).fill(null);
    const result: FrameResult = { front: null, sides: [], motion: this.last };
    const faces: [number, FaceSample, number][] = input.front
      ? [[2, input.front, -1], ...input.sides.map((s) => [SIDE_FACE[s.side], s, s.side] as [number, FaceSample, number])]
      : [];
    for (const [f, fs, side] of faces) {
      const covered = coveredByHands(fs.centers, input.hands, input.aspect);
      const reading = fs.colors.map((rgb, k) => (covered[k] ? -1 : classifyLive(rgb, this.means)));
      if (f === 2) result.front = reading;
      if (f === 2 || fs.seen >= SIDE_MIN_SEEN) {
        view[f] = reading;
        if (side >= 0) result.sides.push({ side, colors: reading });
      }
      if (f === 2 || fs.seen >= SIDE_MIN_SEEN_MOTION)
        fs.colors.forEach((rgb, k) => {
          if (!covered[k]) sample[f * 9 + k] = rgbToLab(rgb);
        });
    }

    // A grid that jumped since the last frame makes every sticker look changed; that's the
    // detector, not a turn.
    if (input.front) {
      const c = input.front.centers;
      const pitch = Math.hypot((c[0].x - c[1].x) * input.aspect, c[0].y - c[1].y);
      const p = this.prevGrid;
      if (p && (Math.hypot((c[4].x - p.x) * input.aspect, c[4].y - p.y) > 0.6 * p.pitch || Math.abs(pitch / p.pitch - 1) > 0.3 || input.front.colors.length !== 9 || this.prevFront !== result.front?.[4]))
        this.motion.rebase();
      this.prevGrid = { x: c[4].x, y: c[4].y, pitch };
      this.prevFront = result.front?.[4] ?? -1;
    }
    this.last = result.motion = this.motion.push(t, sample);
    if (result.motion.moving) this.burstViews.set(t, view);
    for (const ev of this.motion.take()) {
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
    if (!input.front) {
      this.history = [];
      return result;
    }
    this.history.push(view);
    if (this.history.length > VOTE_FRAMES) this.history.shift();

    // Read the cube whenever it's still, voting each sticker over the last few frames so a single
    // flickering sticker doesn't block (or corrupt) the reading.
    if (!result.motion.moving && !this.motion.active && this.history.length >= 2) {
      const voted = vote(this.history);
      if (voted[2] && voted[2].filter((c) => c >= 0).length >= 6) {
        this.tracker.observe(voted, t, FREE_PENALTY * (this.watched / Math.max(1, this.frames)));
        this.frames = this.watched = 0;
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

  private turned(ev: TurnEvent) {
    this.events.push(ev);
    this.tracker.motion(ev);
  }
}

/** Per sticker, the color most of the frames agree on (-1 without a majority). */
function vote(history: Record<number, number[]>[]): Record<number, number[]> {
  const latest = history[history.length - 1];
  const out: Record<number, number[]> = {};
  for (const key of Object.keys(latest)) {
    const f = Number(key);
    const frames = history.map((h) => h[f]).filter(Boolean);
    const need = frames.length >= 3 ? 2 : frames.length;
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

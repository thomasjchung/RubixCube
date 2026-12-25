import { describe, expect, it } from "vitest";
import { applyMove, applyMoves, isSolved, MOVE_PERMS, solved, State, stateKey } from "../src/cube/model";
import { exampleSolve } from "../src/cube/analysis";
import { randomScramble } from "../src/cube/scramble";
import { DEFAULT_MEANS, rgbToLab, type RGB } from "../src/vision/colors";
import { LAYERS, MotionDetector, type Sample } from "../src/vision/motion";
import { FrameInput, SolveTracking } from "../src/vision/solveTracking";
import { MoveTracker } from "../src/vision/tracker";

function rng(seed: number) {
  return () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
}

const PALETTE: RGB[] = [[235, 235, 235], [200, 30, 40], [30, 160, 70], [235, 215, 30], [245, 120, 20], [30, 80, 200]];
const SKIN: RGB = [225, 170, 140];
const GRID = Array.from({ length: 9 }, (_, k) => ({ x: 0.4 + (k % 3) * 0.06, y: 0.35 + Math.floor(k / 3) * 0.1 }));

interface SimOpts {
  /** frames a turn takes, min..max */
  turnFrames: [number, number];
  /** still frames after a turn, min..max (0 = straight into the next turn) */
  pauseFrames: [number, number];
  /** chance the top and right faces are seen too */
  sides: number;
  fingers: number;
  frameMs: number;
  /** still frames after a cube rotation, and between CFOP stages (look-ahead pauses) */
  rotationPause: [number, number];
  stagePause: [number, number];
}

const PROFILES: Record<string, SimOpts> = {
  // ~3 TPS at 30 fps: short pauses between turns, longer ones after rotations and between stages
  steady: { frameMs: 33, turnFrames: [3, 5], pauseFrames: [1, 4], rotationPause: [4, 8], stagePause: [8, 20], sides: 0.6, fingers: 0.4 },
  // ~5 TPS with the page only managing 20 fps: turns run into each other
  fast: { frameMs: 50, turnFrames: [1, 3], pauseFrames: [0, 2], rotationPause: [2, 5], stagePause: [3, 10], sides: 0.6, fingers: 0.4 },
};

/**
 * Simulated camera: per frame, the colors the detector would sample. Mid-turn, the moving
 * stickers show a blur of their old and new color; fingers cover random stickers (and move with
 * the turn); now and then a sticker is misread.
 */
function* simulate(start: State, moves: string[], r: () => number, o: SimOpts, stageEnds = new Set<number>()): Generator<{ t: number; input: FrameInput; truth: State }> {
  let s = start;
  let t = 0;
  let fingers = new Set<number>();
  const between = (a: [number, number]) => a[0] + Math.floor(r() * (a[1] - a[0] + 1));
  const jitter = (c: RGB): RGB => c.map((v) => Math.max(0, Math.min(255, v + (r() - 0.5) * 24))) as RGB;
  const frame = (colorAt: (i: number) => RGB) => {
    const face = (f: number) => {
      const colors: RGB[] = [];
      for (let k = 0; k < 9; k++) {
        const i = f * 9 + k;
        let c = fingers.has(i) ? SKIN : colorAt(i);
        if (r() < 0.02) c = PALETTE[Math.floor(r() * 6)]; // glare / misread
        colors.push(jitter(c));
      }
      return { centers: GRID, colors, seen: 9, uniform: Array(9).fill(1) };
    };
    const withSides = r() < o.sides;
    const input: FrameInput = {
      front: face(2),
      sides: withSides ? [{ side: 0, ...face(0) }, { side: 1, ...face(1) }] : [],
      hands: [],
      aspect: 16 / 9,
    };
    t += o.frameMs * (0.8 + r() * 0.4);
    return { t, input, truth: s };
  };
  const still = () => frame((i) => PALETTE[s[i]]);
  for (let k = 0; k < 4; k++) yield still();
  for (const [mi, mv] of moves.entries()) {
    // fingers on the front: one or two, sometimes on the turning layer
    if (r() < o.fingers) fingers = new Set([18 + Math.floor(r() * 9), ...(r() < 0.5 ? [18 + Math.floor(r() * 9)] : [])]);
    else fingers = new Set();
    const before = s;
    const after = applyMove(s, mv);
    const moved = MOVE_PERMS.get(mv)!.src;
    const n = Math.round(between(o.turnFrames) * (mv.endsWith("2") ? 1.5 : 1));
    for (let k = 1; k <= n; k++) {
      const a = k / (n + 1);
      yield frame((i) => {
        if (moved[i] === i) return PALETTE[before[i]];
        const p = PALETTE[before[i]], q = PALETTE[after[i]];
        // a blurred, partly turned sticker: a mix of both colors, darkened by the cube's edges
        return p.map((v, c) => (v * (1 - a) + q[c] * a) * (0.55 + r() * 0.3)) as RGB;
      });
    }
    s = after;
    const pause = between(stageEnds.has(mi) ? o.stagePause : "xyz".includes(mv[0]) ? o.rotationPause : o.pauseFrames);
    for (let k = 0; k < pause; k++) yield still();
  }
  fingers = new Set();
  for (let k = 0; k < 4; k++) yield still();
}

/** The previous live logic: a reading only once the front reads the same for 3 frames, no motion. */
function trackOld(start: State, frames: Iterable<{ t: number; input: FrameInput }>) {
  const tr = new MoveTracker(start);
  let lastKey = "", stable = 0, lastT = 0;
  const cls = (rgb: RGB) => {
    const lab = rgbToLab(rgb);
    let best = -1, bd = Infinity;
    DEFAULT_MEANS.forEach((m, c) => {
      const d = Math.hypot((lab[0] - m[0]) * 0.5, lab[1] - m[1], lab[2] - m[2]);
      if (d < bd) [best, bd] = [c, d];
    });
    return bd > 28 ? -1 : best;
  };
  for (const { t, input } of frames) {
    lastT = t;
    const front = input.front!.colors.map(cls);
    const view: Record<number, number[]> = { 2: front };
    for (const sd of input.sides) view[[0, 1, 3, 4][sd.side]] = sd.colors.map(cls);
    const key = front.join(",");
    stable = key === lastKey ? stable + 1 : 1;
    lastKey = key;
    if (stable === 3) tr.observe(view, t);
  }
  return tr.finish(lastT);
}

function trackNew(start: State, frames: Iterable<{ t: number; input: FrameInput }>) {
  const st = new SolveTracking(start, DEFAULT_MEANS);
  let lastT = 0;
  for (const { t, input } of frames) {
    st.frame(input, t);
    lastT = t;
  }
  return st.finish(lastT);
}

describe("motion detector", () => {
  it("names the turning layer from which stickers change", () => {
    const r = rng(3);
    let right = 0, total = 0;
    for (let n = 0; n < 60; n++) {
      const s = applyMoves(solved(), randomScramble(21, r));
      const base = ["U", "R", "F", "D", "L"][n % 5];
      const mv = base + ["", "'", "2"][Math.floor(r() * 3)];
      const det = new MotionDetector();
      const sample = (st: State, blur?: State): Sample =>
        Array.from({ length: 54 }, (_, i) => {
          const f = Math.floor(i / 9);
          if (![0, 1, 2].includes(f)) return null; // front, top, right visible
          if (f === 2 && r() < 0.1) return null; // a finger
          const c = blur && blur[i] !== st[i] ? PALETTE[blur[i]].map((v, k) => (v + PALETTE[st[i]][k]) * 0.35) as RGB : PALETTE[st[i]];
          return rgbToLab(c);
        });
      const after = applyMove(s, mv);
      let t = 0;
      det.push((t += 33), sample(s));
      det.push((t += 33), sample(s));
      det.push((t += 33), sample(s, after));
      det.push((t += 33), sample(after));
      det.push((t += 33), sample(after));
      det.push((t += 33), sample(after));
      const evs = det.take();
      total++;
      if (evs.length === 1 && LAYERS[evs[0].p.indexOf(Math.max(...evs[0].p))] === base) right++;
    }
    console.log(`layer named correctly: ${right}/${total}`);
    expect(right).toBeGreaterThanOrEqual(total * 0.9);
  });

  for (const [name, profile] of Object.entries(PROFILES))
    it(`follows ${name} solves better than the still-frame tracker`, () => {
      const r = rng(17);
      let oldOk = 0, newOk = 0, oldPre = 0, newPre = 0;
      const N = 8;
      for (let n = 0; n < N; n++) {
        const start = applyMoves(solved(), randomScramble(21, r));
        const held = applyMoves(start, ["x2"]); // picked up with white on the bottom
        const stages = exampleSolve(held, 0).map((st) => st.suggestion.moves);
        const sol = ["x2", ...stages.flat()];
        const ends = new Set<number>();
        stages.reduce((i, st) => (ends.add(i + st.length), i + st.length), 0);
        const frames = [...simulate(start, sol, rng(Math.floor(r() * 1e9)), profile, ends)];
        // How far into the solve the tracked state stays right (the cube's state, so equivalent
        // move sequences count as right).
        const truth = [start];
        for (const mv of sol) truth.push(applyMove(truth[truth.length - 1], mv));
        const truthKeys = new Set(truth.map(stateKey));
        const prefix = (res: { moves: { move: string }[] }) => {
          let s = start, last = 0;
          const keys = truth.map(stateKey);
          for (const m of res.moves) {
            s = applyMove(s, m.move);
            const k = keys.indexOf(stateKey(s));
            if (k >= 0) last = Math.max(last, k);
            else if (!truthKeys.has(stateKey(s)) && last > 0 && k < 0) {
              /* a detour: keep looking, it may come back */
            }
          }
          return last / sol.length;
        };
        const ok = (res: { moves: { move: string }[]; solved: boolean }) =>
          res.solved && isSolved(applyMoves(start, res.moves.map((m) => m.move)));
        const t0 = performance.now();
        const a = trackOld(start, frames);
        const t1 = performance.now();
        const b = trackNew(start, frames);
        const t2 = performance.now();
        if (ok(a)) oldOk++;
        if (ok(b)) newOk++;
        oldPre += prefix(a) / N;
        newPre += prefix(b) / N;
        console.log(`${name} ${n}: ${sol.length} moves, ${frames.length} frames; old ${ok(a) ? "solved" : `lost at ${(prefix(a) * 100).toFixed(0)}%`}, new ${ok(b) ? "solved" : `lost at ${(prefix(b) * 100).toFixed(0)}%`} (${((t2 - t1) / frames.length).toFixed(1)} ms/frame vs ${((t1 - t0) / frames.length).toFixed(1)})`);
      }
      console.log(`${name}: solves followed to the end: old ${oldOk}/${N}, with motion ${newOk}/${N}; average share tracked: old ${(oldPre * 100).toFixed(0)}%, new ${(newPre * 100).toFixed(0)}%`);
      expect(newOk).toBeGreaterThanOrEqual(oldOk);
      expect(newPre).toBeGreaterThan(oldPre);
    }, 600000);
});

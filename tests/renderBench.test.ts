// The whole camera pipeline (face detector -> motion cues -> move tracker) on rendered solve
// videos with exact ground truth, across speeds and camera angles.
//   RENDER=1 npm run bench-render                (all scenarios)
//   RENDER=steady-front npm run bench-render     (one)
//   OUT=/tmp/frames RENDER=... npm run bench-render  (also writes the frames as PNGs)
import { existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { createRequire } from "node:module";
import { join } from "node:path";
import { PNG } from "pngjs";
import { describe, expect, it } from "vitest";
import { exampleSolve } from "../src/cube/analysis";
import { applyMove, applyMoves, solved, State } from "../src/cube/model";
import { randomScramble } from "../src/cube/scramble";
import { FrameInput } from "../src/vision/solveTracking";
import { classifyLive, DEFAULT_MEANS } from "../src/vision/colors";
import { LiveFaceDetector, whenReady } from "../src/vision/stickers";
import { Camera, Look, render } from "./render/cubeRender";
import { scanLike, score, Score } from "./videoBench";

interface Scenario {
  name: string;
  tps: number;
  fps: number;
  cam: Camera;
  glare?: number;
  fingers?: boolean;
  /** extra pause after rotations and between stages, seconds */
  lookahead?: number;
}

const SCENARIOS: Scenario[] = [
  { name: "slow-front", tps: 2, fps: 30, cam: { lat: 18, lon: 12 }, fingers: true, lookahead: 0.8 },
  { name: "steady-front", tps: 4, fps: 30, cam: { lat: 18, lon: 12 }, fingers: true, lookahead: 0.5 },
  { name: "steady-corner", tps: 4, fps: 30, cam: { lat: 30, lon: 35 }, fingers: true, glare: 0.25, lookahead: 0.5 },
  { name: "fast-front", tps: 7, fps: 30, cam: { lat: 18, lon: 12 }, fingers: true, lookahead: 0.3 },
  { name: "fast-front-60", tps: 7, fps: 60, cam: { lat: 18, lon: 12 }, fingers: true, lookahead: 0.3 },
  { name: "slow-corner", tps: 2, fps: 30, cam: { lat: 30, lon: 35 }, fingers: true, glare: 0.25, lookahead: 0.8 },
  { name: "fast-corner", tps: 7, fps: 30, cam: { lat: 30, lon: 35 }, fingers: true, glare: 0.25, lookahead: 0.3 },
  { name: "fast-corner-60", tps: 7, fps: 60, cam: { lat: 30, lon: 35 }, fingers: true, glare: 0.25, lookahead: 0.3 },
  { name: "steady-above", tps: 4, fps: 30, cam: { lat: 40, lon: 20, roll: 8 }, fingers: true, glare: 0.35, lookahead: 0.5 },
];

function rng(seed: number) {
  return () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
}

interface Turn {
  mv: string;
  t0: number;
  t1: number;
}

/** When each turn happens: turning takes most of each turn's share, half turns and rotations longer. */
function schedule(moves: string[], stageEnds: Set<number>, sc: Scenario, r: () => number): Turn[] {
  const out: Turn[] = [];
  let t = 0.6; // inspection hold before the first turn
  const per = 1 / sc.tps;
  moves.forEach((mv, i) => {
    const k = mv.endsWith("2") ? 1.5 : "xyz".includes(mv[0]) ? 1.6 : 1;
    const dur = per * 0.7 * k * (0.8 + r() * 0.4);
    out.push({ mv, t0: t, t1: t + dur });
    t += dur + per * 0.3 * (0.5 + r());
    if ("xyz".includes(mv[0]) || stageEnds.has(i)) t += (sc.lookahead ?? 0) * (0.6 + r() * 0.8);
  });
  return out;
}

function frameAt(start: State, turns: Turn[], t: number): { state: State; mv?: string; p: number } {
  let s = start;
  for (const tu of turns) {
    if (t >= tu.t1) s = applyMove(s, tu.mv);
    else if (t > tu.t0) return { state: s, mv: tu.mv, p: (t - tu.t0) / (tu.t1 - tu.t0) };
    else break;
  }
  return { state: s, p: 0 };
}

const RENDER = process.env.RENDER;
(RENDER ? describe : describe.skip)("tracker on rendered solve videos", () => {
  it("scores each scenario", async () => {
    const { cv } = await whenReady(createRequire(import.meta.url)("@techstark/opencv-js"));
    const rows: (Score & { sc: string })[] = [];
    const evStats = { named: 0, missed: 0, spurious: 0, turns: 0 };
    const seeds = Number(process.env.SEEDS ?? 2);
    for (const sc of SCENARIOS.filter((s) => RENDER === "1" || s.name === RENDER))
      for (let seed = Number(process.env.SEED0 ?? 1); seed <= seeds; seed++) {
        const r = rng(seed * 7919);
        const scramble = randomScramble(21, r);
        const start = applyMoves(solved(), scramble);
        // the solver holds it white on the bottom, as the app asks
        const held = applyMoves(start, ["x2"]);
        const stages = exampleSolve(held, 0).map((st) => st.suggestion.moves);
        const moves = ["x2", ...stages.flat()];
        const ends = new Set<number>();
        stages.reduce((i, st) => (ends.add(i + st.length), i + st.length), 0);
        const turns = schedule(moves, ends, sc, r);
        const total = turns[turns.length - 1].t1 + 0.6;
        if (process.env.OUT) console.log(`  scramble: ${scramble.join(" ")}`);
        if (process.env.TRACE) console.log("  truth:", turns.map((tu) => `${tu.mv}@${tu.t0.toFixed(2)}-${tu.t1.toFixed(2)}`).join(" "));
        const detector = new LiveFaceDetector(cv);
        let frames: FrameInput[] = [];
        const cacheDir = join(homedir(), ".cache", "cfop-coach", "render");
        mkdirSync(cacheDir, { recursive: true });
        const cache = join(cacheDir, `${sc.name}-${seed}.json`);
        const cached = existsSync(cache) && !process.env.FRESH && !process.env.OUT;
        if (cached) frames = JSON.parse(readFileSync(cache, "utf8"));
        const sub = 4; // sub-frames averaged per frame: motion blur over the exposure
        const outDir = process.env.OUT ? join(process.env.OUT, `${sc.name}-${seed}`) : null;
        if (outDir) mkdirSync(outDir, { recursive: true });
        // fingers: one each side, drifting, sometimes over the front's edge columns
        let frontColor = -1;
        const fingerAt = (t: number): Look["fingers"] =>
          sc.fingers
            ? [
                { x: 0.33 + 0.03 * Math.sin(t * 3.1), y: 0.55 + 0.06 * Math.sin(t * 2.3), rx: 0.035, ry: 0.13, rot: 0.3 },
                { x: 0.67 + 0.03 * Math.sin(t * 2.7 + 1), y: 0.55 + 0.06 * Math.sin(t * 1.9 + 2), rx: 0.035, ry: 0.13, rot: -0.3 },
                ...(Math.sin(t * 1.3) > 0.6 ? [{ x: 0.55, y: 0.38 + 0.05 * Math.sin(t * 5), rx: 0.03, ry: 0.09, rot: 1.2 }] : []),
              ]
            : [];
        for (let i = 0; !cached && i * (1 / sc.fps) < total; i++) {
          const t = i / sc.fps;
          let acc: Float32Array | null = null;
          let W = 0, H = 0;
          for (let k = 0; k < sub; k++) {
            const tk = t + (k / sub) * (0.8 / sc.fps);
            const f = frameAt(start, turns, tk);
            const img = render(f.state, sc.cam, { glare: sc.glare, fingers: fingerAt(tk), noise: 0 }, f.mv, f.p, r);
            W = img.width; H = img.height;
            acc ??= new Float32Array(img.data.length);
            for (let j = 0; j < img.data.length; j++) acc[j] += img.data[j] / sub;
          }
          const data = new Uint8ClampedArray(acc!.length);
          for (let j = 0; j < data.length; j++) data[j] = acc![j] + (j % 4 === 3 ? 0 : (r() - 0.5) * 8);
          const img = { width: W, height: H, data };
          // Keep the same face as front while it's still head-on (by its center's color), as the app does.
          const v = detector.view(img as never, frontColor >= 0 ? (rgb) => classifyLive(rgb, DEFAULT_MEANS) === frontColor : undefined);
          if (v) frontColor = classifyLive(v.colors[4], DEFAULT_MEANS);
          const [w0, w1] = (process.env.WINDOW ?? "0-1e9").split("-").map(Number);
          if (outDir && t >= w0 && t <= w1 && (process.env.WINDOW || i % 3 === 0)) {
            const png = new PNG({ width: W, height: H });
            png.data.set(data);
            const dot = (x: number, y: number, rad: number, col: number[]) => {
              for (let dy = -rad; dy <= rad; dy++) for (let dx = -rad; dx <= rad; dx++) {
                const px = Math.round(x + dx), py = Math.round(y + dy);
                if (px >= 0 && py >= 0 && px < W && py < H) png.data.set([...col, 255], (py * W + px) * 4);
              }
            };
            if (!process.env.CLEAN) for (const c of v?.centers ?? []) dot(c.x * W, c.y * H, 3, [255, 0, 255]);
            if (!process.env.CLEAN) for (const sd of v?.sides ?? []) for (const c of sd.centers) dot(c.x * W, c.y * H, 2, [0, 255, 255]);
            writeFileSync(join(outDir, `f${String(i).padStart(4, "0")}.png`), PNG.sync.write(png));
          }
          frames.push({
            front: v && { centers: v.centers, colors: v.colors, seen: v.seen, uniform: v.uniform },
            sides: (v?.sides ?? []).map((s) => ({ side: s.side, centers: s.centers, colors: s.colors, seen: s.seen, uniform: s.uniform })),
            // what the hand detector would report: points along each finger
            hands: process.env.NOHANDS ? [] : (fingerAt(t) ?? []).map((fg) => Array.from({ length: 21 }, (_, j) => {
              const u = (j / 20) * 2 - 1;
              return { x: fg.x + (u * fg.ry * Math.sin(fg.rot) * H) / W, y: fg.y + u * fg.ry * Math.cos(fg.rot) };
            })),
            aspect: W / H,
            shift: v?.shift,
          });
        }
        if (!cached) writeFileSync(cache, JSON.stringify(frames));
        const det = { fps: sc.fps, aspect: 4 / 3, frames };
        const clip = { name: sc.name, url: "", from: 0, to: total, fps: sc.fps, scramble: scramble.join(" "), moves: moves.join(" ") };
        const means = scanLike(det, clip);
        // How well single frames are read: front stickers wrong, still vs mid-turn.
        {
          const acc = { still: [0, 0, 0], moving: [0, 0, 0] }; // frames, stickers read, wrong
          const conf = new Map<string, number>();
          frames.forEach((fr, i) => {
            if (!fr.front) return;
            const f = frameAt(start, turns, i / sc.fps);
            const a = f.mv ? acc.moving : acc.still;
            a[0]++;
            fr.front.colors.forEach((c, k) => {
              const col = classifyLive(c, means);
              if (col < 0 || (fr.front!.uniform && fr.front!.uniform[k] < 0.55)) return;
              a[1]++;
              if (col !== f.state[18 + k]) {
                a[2]++;
                if (!f.mv) {
                  const key = `${"wrgyob"[f.state[18 + k]]}->${"wrgyob"[col]}@${k}${fr.hands.length ? "" : ""}`;
                  conf.set(key, (conf.get(key) ?? 0) + 1);
                  if (k === 4 && process.env.SHOWBAD && conf.get(key)! <= 3) console.log(`  center misread at ${(i / sc.fps).toFixed(2)}s: ${key}`);
                }
              }
            });
          });
          const pct = (a: number[]) => `${((a[2] / Math.max(1, a[1])) * 100).toFixed(1)}% wrong of ${(a[1] / Math.max(1, a[0])).toFixed(1)}/frame`;
          console.log(`  readings: still ${pct(acc.still)}; mid-turn ${pct(acc.moving)}; still errors: ${[...conf].sort((a, b) => b[1] - a[1]).slice(0, 8).map(([k, n]) => `${k}×${n}`).join(" ")}`);
        }
        const s = score(clip, det, means, !!process.env.EVENTS, (t) => { const f = frameAt(start, turns, t); return { state: f.state, moving: !!f.mv, mv: f.mv }; });
        rows.push({ ...s, sc: sc.name });
        // The turn detector on its own: each real turn found and named? each burst a real turn?
        {
          let named = 0, missed = 0;
          const used = new Set<number>();
          const conf = new Map<string, number>();
          for (const tu of turns) {
            const over = s.eventList.map((e, k) => [e, k] as const).filter(([e]) => e.t1 >= tu.t0 - 0.03 && e.t0 <= tu.t1 + 0.08);
            over.forEach(([, k]) => used.add(k));
            if (!over.length) missed++;
            else if (over.some(([e]) => e.layer === tu.mv[0])) named++;
            else {
              const key = `${tu.mv[0]}->${over.map(([e]) => e.layer).join("+")}`;
              conf.set(key, (conf.get(key) ?? 0) + 1);
            }
          }
          const spurious = s.eventList.length - used.size;
          evStats.named += named; evStats.missed += missed; evStats.turns += turns.length; evStats.spurious += spurious;
          console.log(`  turns: ${named}/${turns.length} named right, ${missed} missed, ${spurious} spurious bursts; wrong: ${[...conf].sort((a, b) => b[1] - a[1]).slice(0, 6).map(([k, n]) => `${k}×${n}`).join(" ")}`);
        }
        if (s.right < s.turns) {
          const nonRot = turns.filter((tu) => !"xyz".includes(tu.mv[0]));
          const slip = nonRot[s.right];
          const ctx = turns.filter((tu) => Math.abs(tu.t0 - (slip?.t0 ?? 0)) < 1).map((tu) => (tu === slip ? `[${tu.mv}]` : tu.mv)).join(" ");
          console.log(`  slip at ${slip?.t0.toFixed(2)}s: ${ctx}`);
        }
        console.log(`${sc.name} #${seed}: right through turn ${s.right} of ${s.turns}, ${(s.visited * 100).toFixed(0)}% of states visited${s.solved ? ", solved" : ""}; face found in ${s.seen}/${s.frames} frames; ${s.events} turns seen (${moves.length} actual)`);
      }
    console.log(`TURN DETECTOR: ${evStats.named}/${evStats.turns} named right (${((evStats.named / evStats.turns) * 100).toFixed(0)}%), ${evStats.missed} missed, ${evStats.spurious} spurious`);
    const total = rows.reduce((a, r) => a + r.right, 0), all = rows.reduce((a, r) => a + r.turns, 0);
    const vis = rows.reduce((a, r) => a + r.visited, 0) / rows.length;
    console.log(`TOTAL: ${total}/${all} turns followed before the first slip (${((total / all) * 100).toFixed(0)}%); ${(vis * 100).toFixed(0)}% of states visited; ${rows.filter((r) => r.solved).length}/${rows.length} ended solved`);
    expect(rows.length).toBeGreaterThan(0);
  }, 7_200_000);
});

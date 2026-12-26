// Scores the tracker on recorded test drills (the app's Scramble › Test drills save these):
// what the camera saw, replayed through the tracker, against the drill's known moves.
//   DRILLS=1 npm run bench-drills                    (~/.cache/cfop-coach/drills/*.json)
//   DRILLS=sune npm run bench-drills                 (names containing "sune")
//   DRILLS=1 DRILLS_DIR=~/Downloads npm run bench-drills
import { execFileSync } from "node:child_process";
import { mkdtempSync, readdirSync, readFileSync, rmSync } from "node:fs";
import { createRequire } from "node:module";
import { homedir, tmpdir } from "node:os";
import { PNG } from "pngjs";
import { classifyLive } from "../src/vision/colors";
import { LiveFaceDetector, whenReady } from "../src/vision/stickers";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { applyMoves, isSolved, ORIENTATIONS, rotationTo, State, stateKey } from "../src/cube/model";
import { LAYERS } from "../src/vision/motion";
import { SolveLog, SolveTracking } from "../src/vision/solveTracking";
import { MoveTracker } from "../src/vision/tracker";

const DIR = process.env.DRILLS_DIR ?? join(homedir(), ".cache", "cfop-coach", "drills");
const SEL = process.env.DRILLS;

export function scoreDrill(log: SolveLog, trace = false) {
  const start = Uint8Array.from(log.start);
  MoveTracker.relocalizeDepth = Number(process.env.DEPTH ?? 4);
  SolveTracking.minKnown = MoveTracker.minKnown = Number(process.env.KNOWN ?? 5);
  SolveTracking.minUniform = Number(process.env.UNIF ?? 0.55);
  const up = process.env.UP === "none" ? undefined : log.up;
  MoveTracker.priorWeight = Number(process.env.PRIORW ?? 0);
  MoveTracker.handWeight = Number(process.env.HANDW ?? 0.6);
  SolveTracking.handEvents = process.env.HANDEV !== "0";
  MoveTracker.slides = process.env.SLIDES !== "0";
  const st = new SolveTracking(start, log.means, { up, mirror: process.env.MIRROR ? process.env.MIRROR === "1" : (log.facing ?? true) });
  const held = (s: State) => stateKey(applyMoves(s, rotationTo(s, 0, 2)));
  const events: string[] = [];
  // truth states in order (with the start), for tracing which one each reading fits
  const truthStates: State[] = [start];
  for (const m of log.expected ?? []) truthStates.push(applyMoves(truthStates[truthStates.length - 1], [m]));
  let lastObs = "";
  for (const f of log.frames) {
    const r = st.frame(f.input, f.t);
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const tr = st.tracker as any;
    if (trace && tr.lastObs && tr.lastObs !== lastObs) {
      lastObs = tr.lastObs;
      const L = (c: number) => (c < 0 ? "." : "wrgyob"[c]);
      // best fit of this front reading among the drill's states, under any hold
      let best = -1, bi = -1;
      truthStates.forEach((ts, i) => {
        for (const o of ORIENTATIONS) {
          const x = applyMoves(ts, o);
          const m = r.front ? r.front.filter((c, k) => c >= 0 && c === x[18 + k]).length : 0;
          if (m > best) [best, bi] = [m, i];
        }
      });
      const known = r.front?.filter((c) => c >= 0).length ?? 0;
      const hIdx = truthStates.map((ts) => held(ts)).lastIndexOf(held(tr.hyps[0].state));
      console.log(`  ${(f.t / 1000).toFixed(2)}s read ${r.front?.map(L).join("")} ${r.sides.map((x) => `s${x.side}:${x.colors.map(L).join("")}`).join(" ")} fits drill state ${bi} (${best}/${known}); tracker at ${hIdx}: ${tr.hyps[0].moves.slice(-4).map((m: { move: string }) => m.move).join(" ")}`);
    }
    for (const ev of st.events.splice(0)) {
      const top = LAYERS.map((b, l) => [b, ev.p[l]] as const).sort((a, b) => b[1] - a[1]);
      events.push(`${top[0][0]}@${(ev.t0 / 1000).toFixed(1)}`);
    }
  }
  const res = st.finish(log.ms ?? log.frames[log.frames.length - 1].t);
  const truth: string[] = [];
  let s = start;
  for (const m of log.expected ?? []) {
    s = applyMoves(s, [m]);
    if (!"xyz".includes(m[0])) truth.push(held(s));
  }
  let k = start, right = 0;
  const seen = new Set<string>();
  for (const m of res.moves) {
    k = applyMoves(k, [m.move]);
    const key = held(k);
    seen.add(key);
    const at = truth.indexOf(key, right);
    if (at >= right && at <= right + 1) right = at + 1;
  }
  const hit = truth.filter((key) => seen.has(key)).length;
  if (trace) console.log(`  events: ${events.join(" ")}\n  gates: ${JSON.stringify(st.gates)}`);
  return { turns: truth.length, right, hit, solved: isSolved(k), tracked: res.moves.map((m) => m.move).join(" "), events: events.length };
}

/**
 * Run the face detector again on every frame of the drill's recording (offline, at full frame
 * rate), keeping the hand landmarks the app saw at the nearest moment.
 */
async function redetect(log: SolveLog, jsonName: string): Promise<SolveLog | null> {
  const base = jsonName.replace(/-\d{4}-\d\d-\d\dT[\d-]+\.json$/, "");
  const stampOf = (f: string) => f.match(/(\d{4}-\d\d-\d\dT\d\d-\d\d-\d\d)/)?.[1] ?? "";
  const toSec = (st: string) => { const [, h, m, s] = st.match(/T(\d\d)-(\d\d)-(\d\d)/)!; return +h * 3600 + +m * 60 + +s; };
  const vids = readdirSync(DIR).filter((f) => f.startsWith(base) && f.endsWith(".webm"));
  const video = vids.find((v) => Math.abs(toSec(stampOf(v)) - toSec(stampOf(jsonName))) <= 2);
  if (!video) return null;
  const { cv } = await whenReady(createRequire(import.meta.url)("@techstark/opencv-js"));
  const dir = mkdtempSync(join(tmpdir(), "drill-"));
  execFileSync("ffmpeg", ["-v", "error", "-i", join(DIR, video), "-vf", "fps=30,scale=720:-1", join(dir, "f%05d.png")]);
  const files = readdirSync(dir).filter((f) => f.endsWith(".png")).sort();
  const det = new LiveFaceDetector(cv);
  let frontColor = -1;
  const frames: SolveLog["frames"] = [];
  files.forEach((f, i) => {
    const png = PNG.sync.read(readFileSync(join(dir, f)));
    const img = { width: png.width, height: png.height, data: new Uint8ClampedArray(png.data) };
    const v = det.view(img as never, frontColor >= 0 ? (rgb) => classifyLive(rgb, log.means) === frontColor : undefined);
    if (v) frontColor = classifyLive(v.colors[4], log.means);
    const t = (i * 1000) / 30;
    const near = log.frames.reduce((a, b) => (Math.abs(b.t - t) < Math.abs(a.t - t) ? b : a));
    frames.push({
      t,
      input: {
        front: v && { centers: v.centers, colors: v.colors, seen: v.seen, uniform: v.uniform },
        sides: (v?.sides ?? []).map((s) => ({ side: s.side, centers: s.centers, colors: s.colors, seen: s.seen, uniform: s.uniform })),
        hands: near.input.hands,
        aspect: png.width / png.height,
        shift: v?.shift,
      },
    });
  });
  rmSync(dir, { recursive: true });
  return { ...log, frames };
}

(SEL ? describe : describe.skip)("tracker on recorded drills", () => {
  it("scores each drill", async () => {
    const files = readdirSync(DIR).filter((f) => f.endsWith(".json") && (SEL === "1" || f.includes(SEL))).sort();
    let right = 0, turns = 0, solved = 0;
    for (const f of files) {
      let log: SolveLog = JSON.parse(readFileSync(join(DIR, f), "utf8"));
      if (process.env.REDETECT) log = (await redetect(log, f)) ?? log;
      const r = scoreDrill(log, !!process.env.EVENTS);
      right += r.right;
      turns += r.turns;
      if (r.solved) solved++;
      console.log(`${f.replace(/^drill-|\.json$/g, "")}: ${r.right}/${r.turns} in order, ${r.hit}/${r.turns} positions reached${r.solved ? ", ends solved" : ""}; ${r.events} bursts\n  tracked: ${r.tracked}`);
    }
    console.log(`DRILLS: ${right}/${turns} turns followed (${((right / turns) * 100).toFixed(0)}%); ${solved}/${files.length} end solved`);
    expect(files.length).toBeGreaterThan(0);
  }, 3_600_000);
});

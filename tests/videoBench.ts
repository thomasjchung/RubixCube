// Real solve videos with published reconstructions (tests/videos.json): detection, calibration, scoring.
//   BENCH=1 npm run bench                 (every clip)
//   BENCH=feliks-4.22 npm run bench       (one clip)
// Videos are downloaded with yt-dlp (YTDLP=/path/to/yt-dlp) into VIDEOS_DIR (default
// ~/.cache/cfop-coach/videos). Face detection is the slow part, so what the detector saw in each
// frame is cached next to the video; changing the tracker re-runs in seconds. FRESH=1 re-detects.
import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import { PNG } from "pngjs";
import { applyMoves, isSolved, ORIENTATIONS, parseAlg, rotationTo, solved, State, stateKey } from "../src/cube/model";
import { autoCalibrate, classifyLive, DEFAULT_MEANS, Lab, RGB } from "../src/vision/colors";
import { LAYERS, MOTION, setTurnPriors } from "../src/vision/motion";
import { FrameInput, SolveTracking } from "../src/vision/solveTracking";
import { MoveTracker } from "../src/vision/tracker";
import { LiveFaceDetector, whenReady } from "../src/vision/stickers";

export interface Clip {
  name: string;
  url: string;
  /** seconds into the video: the cube picked up / put down */
  from: number;
  to: number;
  /** ffmpeg crop (w:h:x:y) of the source, so the cube fills the frame like a webcam's */
  crop?: string;
  fps: number;
  scramble: string;
  moves: string;
  note?: string;
}

export const CLIPS: Clip[] = JSON.parse(readFileSync(new URL("./videos.json", import.meta.url), "utf8"));
const DIR = process.env.VIDEOS_DIR ?? join(homedir(), ".cache", "cfop-coach", "videos");

/** State key up to how the cube is held. */
const heldKey = (s: State) => stateKey(applyMoves(s, rotationTo(s, 0, 2)));

export interface Detected {
  fps: number;
  aspect: number;
  frames: FrameInput[];
}

export async function detect(clip: Clip): Promise<{ det: Detected; frameDir: string | null }> {
  mkdirSync(DIR, { recursive: true });
  const video = join(DIR, `${clip.name}.mp4`);
  if (!existsSync(video)) {
    execFileSync(process.env.YTDLP ?? "yt-dlp", ["-q", "--no-warnings", "-f", "bv*[height<=1080][ext=mp4]/b[ext=mp4]", "-o", video, clip.url], { stdio: "inherit" });
  }
  const key = `${clip.name}.${clip.from}-${clip.to}.${clip.crop ?? "full"}.${clip.fps}.json`;
  const cache = join(DIR, key);
  if (existsSync(cache) && !process.env.FRESH) return { det: JSON.parse(readFileSync(cache, "utf8")), frameDir: null };
  const { cv } = await whenReady(createRequire(import.meta.url)("@techstark/opencv-js"));
  const dir = mkdtempSync(join(tmpdir(), "cube-bench-"));
  const vf = `${clip.crop ? `crop=${clip.crop},` : ""}fps=${clip.fps},scale=720:-1`;
  execFileSync("ffmpeg", ["-v", "error", "-ss", String(clip.from), "-to", String(clip.to), "-i", video, "-vf", vf, join(dir, "f%05d.png")]);
  const files = readdirSync(dir).filter((f) => f.endsWith(".png")).sort();
  const detector = new LiveFaceDetector(cv);
  const frames: FrameInput[] = [];
  let aspect = 1;
  let lastFront = -1;
  for (const f of files) {
    const png = PNG.sync.read(readFileSync(join(dir, f)));
    aspect = png.width / png.height;
    const img = { width: png.width, height: png.height, data: new Uint8ClampedArray(png.data) };
    // Keep the same face as front while it's still head-on (by its center's color), as live.
    const v = detector.view(img as never, lastFront >= 0 ? (rgb) => nearest(rgb) === lastFront : undefined);
    if (v) lastFront = nearest(v.colors[4]);
    frames.push({
      front: v && { centers: v.centers, colors: v.colors, seen: v.seen, uniform: v.uniform },
      sides: (v?.sides ?? []).map((s) => ({ side: s.side, centers: s.centers, colors: s.colors, seen: s.seen, uniform: s.uniform })),
      hands: [],
      aspect,
      shift: v?.shift,
    });
  }
  const det = { fps: clip.fps, aspect, frames };
  writeFileSync(cache, JSON.stringify(det));
  return { det, frameDir: dir };
}

const nearest = (rgb: [number, number, number]) => {
  const means = DEFAULT_MEANS;
  let best = 0, bd = Infinity;
  const lab = rgbLab(rgb);
  means.forEach((m, c) => {
    const d = Math.hypot((lab[0] - m[0]) * 0.5, lab[1] - m[1], lab[2] - m[2]);
    if (d < bd) [best, bd] = [c, d];
  });
  return best;
};
import { rgbToLab as rgbLab } from "../src/vision/colors";

/**
 * Stand-in for the app's scan: the first frames show the cube before any turn, and its state is
 * known, so label those stickers with the orientation that fits best and take each color's mean.
 * Colors not seen there come from clustering the whole clip.
 */
export function calibrate(det: Detected, start: State, fallback?: Lab[]): Lab[] {
  const rough = fallback ?? autoCalibrate(det.frames.flatMap((f) => (f.front ? [f.front.colors, ...f.sides.filter((x) => x.seen >= 7).map((x) => x.colors)] : [])).flat());
  const early = det.frames.slice(0, Math.round(det.fps * 0.25)).filter((f) => f.front && f.front.seen >= 7);
  if (!early.length) return rough;
  let best: string[] = [], bm = -1;
  for (const o of ORIENTATIONS) {
    const s = applyMoves(start, o);
    let m = 0;
    for (const f of early) f.front!.colors.forEach((c, k) => classifyLive(c, rough) === s[18 + k] && m++);
    if (m > bm) [best, bm] = [o, m];
  }
  const s = applyMoves(start, best);
  const sums = rough.map(() => [0, 0, 0, 0]);
  for (const f of early) {
    const faces: [number, RGB[]][] = [[2, f.front!.colors], ...f.sides.filter((x) => x.seen >= 7).map((x) => [[0, 1, 3, 4][x.side], x.colors] as [number, RGB[]])];
    for (const [face, cols] of faces) cols.forEach((c, k) => {
      const lab = rgbLab(c), col = s[face * 9 + k], t = sums[col];
      t[0] += lab[0]; t[1] += lab[1]; t[2] += lab[2]; t[3]++;
    });
  }
  return rough.map((m, c) => (sums[c][3] >= 3 ? ([sums[c][0] / sums[c][3], sums[c][1] / sums[c][3], sums[c][2] / sums[c][3]] as Lab) : m));
}

/**
 * Stand-in for the app's scan, which labels every sticker under the solve's own light. A video
 * has no scan, so label stickers from the reconstruction instead: each clearly seen face is matched
 * to the state (and hold) of the reconstruction it fits best, its stickers take that state's colors,
 * and the means are recomputed, a few times over. Uses the move list only for colors, not timing.
 */
export function scanLike(det: Detected, clip: Clip): Lab[] {
  const start = applyMoves(solved(), parseAlg(clip.scramble));
  let means = calibrate(det, start, DEFAULT_MEANS);
  const states = [start];
  for (const m of parseAlg(clip.moves)) states.push(applyMoves(states[states.length - 1], [m]));
  const faces = states.flatMap((s) => ORIENTATIONS.map((o) => applyMoves(s, o).slice(18, 27)));
  const seen = det.frames.filter((f) => f.front && f.front.seen >= 7).map((f) => f.front!.colors);
  for (let it = 0; it < 4; it++) {
    const sums = means.map(() => [0, 0, 0, 0]);
    for (const cols of seen) {
      const rd = cols.map((c) => classifyLive(c, means));
      let best: Uint8Array | null = null, bm = 0;
      for (const f of faces) {
        let m = 0;
        for (let k = 0; k < 9; k++) if (rd[k] === f[k]) m++;
        if (m > bm) [best, bm] = [f, m];
      }
      if (!best || bm < 8) continue;
      cols.forEach((c, k) => {
        const lab = rgbLab(c), t = sums[best![k]];
        t[0] += lab[0]; t[1] += lab[1]; t[2] += lab[2]; t[3]++;
      });
    }
    means = means.map((m, c) => (sums[c][3] >= 5 ? ([sums[c][0] / sums[c][3], sums[c][1] / sums[c][3], sums[c][2] / sums[c][3]] as Lab) : m));
  }
  return means;
}

/**
 * For an algorithm demo (the cube starts in the case the algorithm solves): the case as a
 * scramble, picking the AUF and hold that fit the first frames best.
 */
export function autoScramble(det: Detected, alg: string): string {
  const inv = (m: string) => (m.endsWith("'") ? m[0] : m.endsWith("2") ? m : m + "'");
  const caseOf = parseAlg(alg).reverse().map(inv);
  let best = "", bm = -1;
  for (const hold of ["", "z2", "x", "x'", "z", "z'"])
    for (const auf of ["", "U", "U2", "U'"]) {
      const h = hold ? [hold] : [];
      const a = auf ? [auf] : [];
      const scr = [...h, ...a, ...caseOf, ...a.map(inv).reverse(), ...h.map(inv)].join(" ");
      const means = calibrate(det, applyMoves(solved(), parseAlg(scr)));
      const start = applyMoves(solved(), parseAlg(scr));
      let m = 0;
      for (const f of det.frames.slice(0, Math.round(det.fps * 0.3))) {
        if (!f.front) continue;
        const rd = f.front.colors.map((c) => classifyLive(c, means));
        let fm = 0;
        for (const o of ORIENTATIONS) {
          const s = applyMoves(start, o);
          fm = Math.max(fm, rd.filter((c, k) => c === s[18 + k]).length);
        }
        m += fm;
      }
      if (m > bm) [best, bm] = [scr, m];
    }
  return best;
}

export interface Score {
  name: string;
  turns: number;
  right: number;
  /** share of the solve's states the tracked path passed through */
  visited: number;
  solved: boolean;
  seen: number;
  frames: number;
  events: number;
  /** each motion burst: when, and its likeliest layer */
  eventList: { t0: number; t1: number; layer: string }[];
  tracked: string;
}

/** Track a detected clip and score it against the reconstruction. */
export function score(clip: Clip, det: Detected, means: Lab[], log = false, truthAt?: (t: number) => { state: State; moving: boolean; mv?: string }): Score {
  const start = applyMoves(solved(), parseAlg(clip.scramble));
  MoveTracker.maxHyps = Number(process.env.HYPS ?? 40);
  MoveTracker.relocalizeDepth = Number(process.env.DEPTH ?? 4);
  if (process.env.STALE) SolveTracking.staleMs = Number(process.env.STALE);
  SolveTracking.duringChecks = process.env.DURING !== "0";
  SolveTracking.voteMs = Number(process.env.VOTEMS ?? 66);
  if (process.env.PRIORS) setTurnPriors(JSON.parse(process.env.PRIORS));
  if (process.env.SEGCOST) MOTION.segmentCost = Number(process.env.SEGCOST);
  MoveTracker.priorWeight = Number(process.env.PRIORW ?? 0);
  MoveTracker.handWeight = Number(process.env.HANDW ?? 0);
  SolveTracking.handEvents = process.env.HANDEV === "1";
  MoveTracker.slides = process.env.SLIDES !== "0";
  if (process.env.KNOWN) SolveTracking.minKnown = MoveTracker.minKnown = Number(process.env.KNOWN);
  const st = new SolveTracking(start, means, { up: process.env.UP ? Number(process.env.UP) : undefined, mirror: false });
  let events = 0;
  const eventList: Score["eventList"] = [];
  const truthKeys: string[] = [heldKey(start)];
  {
    let s = start;
    for (const m of parseAlg(clip.moves)) truthKeys.push(heldKey((s = applyMoves(s, [m]))));
  }
  const trace = !!process.env.TRACE;
  let lastObs = "";
  det.frames.forEach((input, i) => {
    const r = st.frame(input, (i * 1000) / det.fps);
    if (process.env.FRAMES) {
      const [a, b] = process.env.FRAMES.split("-").map(Number);
      const tt = i / det.fps;
      if (tt >= a && tt <= b) {
        const tr = truthAt?.(tt);
        const L = (c: number) => (c < 0 ? "." : "wrgyob"[c]);
        console.log(`  f${i} ${tt.toFixed(2)}s ${r.motion.moving ? "MOV" : "   "} changed ${r.motion.changed} layer ${r.motion.layer ?? "-"} read ${r.front?.map(L).join("") ?? "-"} sides ${r.sides.map((x) => x.side).join("")} truth ${tr?.mv ?? ""}`);
      }
    }
    // eslint-disable-next-line @typescript-eslint/no-explicit-any
    const tr = st.tracker as any;
    if (trace && tr.lastObs && tr.lastObs !== lastObs) {
      lastObs = tr.lastObs;
      const idx = (h: { state: State }) => truthKeys.lastIndexOf(heldKey(h.state));
      const anyBest = Math.max(...tr.hyps.map(idx));
      const L = (c: number) => (c < 0 ? "." : "wrgyob"[c]);
      const tt = truthAt?.(i / det.fps);
      const truthF = tt ? Array.from(tt.state.slice(18, 27)).map(L).join("") : "";
      const wrong = tt && r.front ? r.front.filter((c, k) => c >= 0 && c !== tt.state[18 + k]).length : -1;
      console.log(`  ${((i * 1000) / det.fps / 1000).toFixed(2)}s read ${r.front?.map(L).join("")}${tt ? ` truth ${truthF}${tt.moving ? "~" : " "} wrong ${wrong}` : ""} ${r.sides.map((x) => `s${x.side}:${x.colors.map(L).join("")}`).join(" ")} -> best hyp at truth ${idx(tr.hyps[0])}, any hyp ${anyBest} (${tr.hyps.length})  best: ${tr.hyps[0].moves.slice(-4).map((m: { move: string }) => m.move).join(" ")}`);
    }
    for (const ev of st.events.splice(0)) {
      events++;
      eventList.push({ t0: ev.t0 / 1000, t1: ev.t1 / 1000, layer: LAYERS[ev.p.indexOf(Math.max(...ev.p))] });
      if (log) {
        const top = LAYERS.map((b, l) => [b, ev.p[l]] as const).sort((a, b) => b[1] - a[1]).slice(0, 3);
        console.log(`  ${(ev.t0 / 1000).toFixed(2)}–${(ev.t1 / 1000).toFixed(2)}s  ${top.map(([b, p]) => `${b} ${(p * 100).toFixed(0)}%`).join(", ")}`);
      }
    }
  });
  const res = st.finish((det.frames.length * 1000) / det.fps);
  const keys: string[] = [];
  let s = start;
  for (const m of parseAlg(clip.moves)) {
    s = applyMoves(s, [m]);
    if (!"xyz".includes(m[0])) keys.push(heldKey(s));
  }
  let k = start, right = 0;
  const visitedKeys = new Set<string>();
  for (const m of res.moves) {
    k = applyMoves(k, [m.move]);
    right = Math.max(right, keys.indexOf(heldKey(k)) + 1);
    visitedKeys.add(heldKey(k));
  }
  // how many of the solve's states the tracked path passed through (recovering after a slip counts)
  const visited = new Set(keys.filter((key) => visitedKeys.has(key))).size / new Set(keys).size;
  return {
    name: clip.name,
    turns: keys.length,
    right,
    visited,
    solved: isSolved(k),
    seen: det.frames.filter((f) => f.front).length,
    frames: det.frames.length,
    events,
    eventList,
    tracked: res.moves.map((m) => m.move).join(" "),
  };
}


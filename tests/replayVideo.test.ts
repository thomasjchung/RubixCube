// Runs the live tracking pipeline (face detector + motion cues + move tracker) over a video file.
//   VIDEO=solve.webm npm run replay-video            (whole file)
//   VIDEO=clip.mp4 FROM=2 TO=7 npm run replay-video  (seconds)
// Needs ffmpeg. Without a scan, colors use the default calibration and the start is assumed
// solved, so on someone else's video only the motion events (which layer turned, when) mean much.
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { PNG } from "pngjs";
import { describe, it } from "vitest";
import { applyMoves, isSolved, parseAlg, rotationTo, solved, State, stateKey } from "../src/cube/model";

/** State key up to how the cube is held. */
const heldKey = (s: State) => stateKey(applyMoves(s, rotationTo(s, 0, 2)));
import { DEFAULT_MEANS } from "../src/vision/colors";
import { LAYERS } from "../src/vision/motion";
import { SolveTracking } from "../src/vision/solveTracking";
import { LiveFaceDetector, whenReady } from "../src/vision/stickers";

const VIDEO = process.env.VIDEO;
(VIDEO ? describe : describe.skip)(`replay ${VIDEO}`, () => {
  it("tracks", async () => {
    const { cv } = await whenReady(createRequire(import.meta.url)("@techstark/opencv-js"));
    const dir = mkdtempSync(join(tmpdir(), "cube-replay-"));
    const fps = Number(process.env.FPS ?? 24);
    const range = [...(process.env.FROM ? ["-ss", process.env.FROM] : []), ...(process.env.TO ? ["-to", process.env.TO] : [])];
    execFileSync("ffmpeg", ["-v", "error", ...range, "-i", VIDEO!, "-vf", `${process.env.CROP ? `crop=${process.env.CROP},` : ""}fps=${fps},scale=720:-1`, join(dir, "f%05d.png")]);
    if (process.env.DEBUG_DIR) mkdirSync(process.env.DEBUG_DIR, { recursive: true });
    const files = readdirSync(dir).filter((f) => f.endsWith(".png")).sort();
    const det = new LiveFaceDetector(cv);
    // SCRAMBLE: the scramble (from white top, green front), so the tracker knows the start.
    const start = process.env.SCRAMBLE ? applyMoves(solved(), parseAlg(process.env.SCRAMBLE)) : solved();
    const st = new SolveTracking(start, DEFAULT_MEANS);
    let found = 0;
    files.forEach((f, i) => {
      const png = PNG.sync.read(readFileSync(join(dir, f)));
      const img = { width: png.width, height: png.height, data: new Uint8ClampedArray(png.data) };
      const v = det.view(img as never);
      if (v) found++;
      const t = (i * 1000) / fps;
      const r = st.frame(
        {
          front: v && { centers: v.centers, colors: v.colors, seen: v.seen, uniform: v.uniform },
          sides: (v?.sides ?? []).map((s) => ({ side: s.side, centers: s.centers, colors: s.colors, seen: s.seen, uniform: s.uniform })),
          hands: [],
          aspect: png.width / png.height,
        },
        t,
      );
      for (const ev of st.events.splice(0)) {
        const top = LAYERS.map((b, l) => [b, ev.p[l]] as const).sort((a, b) => b[1] - a[1]).slice(0, 3);
        console.log(`${(ev.t0 / 1000).toFixed(2)}–${(ev.t1 / 1000).toFixed(2)}s  ${top.map(([b, p]) => `${b} ${(p * 100).toFixed(0)}%`).join(", ")}  (no turn ${(ev.pNone * 100).toFixed(0)}%)`);
      }
      if (process.env.DEBUG_DIR && i % Number(process.env.EVERY ?? 6) === 0) {
        const out = new PNG({ width: png.width, height: png.height });
        png.data.copy(out.data);
        const dot = (x: number, y: number, rad: number, col: number[]) => {
          for (let dy = -rad; dy <= rad; dy++) for (let dx = -rad; dx <= rad; dx++) {
            const px = Math.round(x + dx), py = Math.round(y + dy);
            if (px < 0 || py < 0 || px >= out.width || py >= out.height) continue;
            out.data.set([...col, 255], (py * out.width + px) * 4);
          }
        };
        const HEX = [[245,245,245],[214,40,40],[42,157,60],[255,214,10],[247,127,0],[29,78,216]];
        const draw = (centers: { x: number; y: number }[], cols: number[], ring: number[]) => centers.forEach((c, k) => {
          dot(c.x * out.width, c.y * out.height, 7, ring);
          dot(c.x * out.width, c.y * out.height, 5, cols[k] >= 0 ? HEX[cols[k]] : [0, 0, 0]);
        });
        if (v && r.front) draw(v.centers, r.front, [167, 139, 250]);
        for (const sd of v?.sides ?? []) draw(sd.centers, r.sides.find((x) => x.side === sd.side)?.colors ?? Array(9).fill(-1), [255, 0, 255]);
        writeFileSync(join(process.env.DEBUG_DIR, `d${String(i).padStart(4, "0")}.png`), PNG.sync.write(out));
      }
    });
    console.log(`${files.length} frames, face found in ${found}`);
    const res = st.finish((files.length * 1000) / fps);
    console.log("tracked:", res.moves.map((m) => m.move).join(" "), res.solved ? "(solved)" : "(not solved)");
    // MOVES: what was actually done, to see how far the tracker stayed right.
    if (process.env.MOVES) {
      const keys: string[] = [];
      let s = start;
      for (const m of parseAlg(process.env.MOVES)) if (!"xyz".includes(m[0])) keys.push(heldKey((s = applyMoves(s, [m]))));
      else s = applyMoves(s, [m]);
      // compared up to how the cube is held, so rotations needn't match
      let k = start, best = 0;
      for (const m of res.moves) { k = applyMoves(k, [m.move]); best = Math.max(best, keys.indexOf(heldKey(k)) + 1); }
      console.log(`actual:  ${process.env.MOVES} (${isSolved(s) ? "solves it" : "doesn't solve it"}); tracker stayed right through turn ${best} of ${keys.length}`);
    }
    rmSync(dir, { recursive: true });
  }, 900000);
});

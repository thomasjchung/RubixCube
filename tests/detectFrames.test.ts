// Runs the OpenCV face detector on a folder of PNG frames and writes annotated copies.
//   npm run detect                      (uses ./frames)
//   FRAMES_DIR=/path/to/pngs npm run detect
//   SOLVED=1 npm run detect             (frames of a solved cube: each face should read as one color)
// If the folder has a meta.json with a `setup` alg per file (rendered test frames), the detected
// colors are also checked against the expected front face.
import { existsSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { PNG } from "pngjs";
import { describe, expect, it } from "vitest";
import { applyMoves, solved } from "../src/cube/model";
import { labDist, rgbToLab } from "../src/vision/colors";
import { createRequire } from "node:module";
import { detectFaces, sampleAt, whenReady } from "../src/vision/stickers";

const DIR = process.env.FRAMES_DIR ?? "frames";
const run = existsSync(DIR) ? describe : describe.skip;

// cubing.js sticker colors, in our color order (white red green yellow orange blue)
const RENDER_PALETTE = [[255, 255, 255], [255, 0, 0], [0, 255, 0], [255, 255, 0], [255, 160, 0], [40, 110, 255]];
const nearest = (rgb: number[]) =>
  RENDER_PALETTE.map((p, i) => [Math.hypot(p[0] - rgb[0], p[1] - rgb[1], p[2] - rgb[2]), i]).sort((a, b) => a[0] - b[0])[0][1];

function drawDot(png: PNG, x: number, y: number, r: number, col: number[]) {
  for (let dy = -r; dy <= r; dy++)
    for (let dx = -r; dx <= r; dx++) {
      const px = Math.round(x + dx), py = Math.round(y + dy);
      if (px < 0 || py < 0 || px >= png.width || py >= png.height || dx * dx + dy * dy > r * r) continue;
      png.data.set(col, (py * png.width + px) * 4);
    }
}
function drawLine(png: PNG, a: { x: number; y: number }, b: { x: number; y: number }, col: number[]) {
  const n = Math.ceil(Math.hypot(b.x - a.x, b.y - a.y));
  for (let k = 0; k <= n; k++) drawDot(png, a.x + ((b.x - a.x) * k) / n, a.y + ((b.y - a.y) * k) / n, 1, col);
}

run(`detector on ${DIR}`, () => {
  it("detects faces", async () => {
    const { cv } = await whenReady(createRequire(import.meta.url)("@techstark/opencv-js"));
    const files = readdirSync(DIR).filter((f) => f.endsWith(".png")).sort();
    const meta: { file: string; setup: string }[] = existsSync(join(DIR, "meta.json")) ? JSON.parse(readFileSync(join(DIR, "meta.json"), "utf8")) : [];
    mkdirSync(join(DIR, "out"), { recursive: true });
    const lines: string[] = [];
    let found = 0, correct = 0, checked = 0, uniform = 0, hinted = 0;
    for (const f of files) {
      const png = PNG.sync.read(readFileSync(join(DIR, f)));
      // Same processing size as the app (480 px wide).
      const scale = Number(process.env.DETECT_W ?? 480) / png.width;
      const small = new PNG({ width: Math.round(png.width * scale), height: Math.round(png.height * scale) });
      for (let y = 0; y < small.height; y++)
        for (let x = 0; x < small.width; x++) {
          const sx = Math.min(png.width - 1, Math.floor(x / scale)), sy = Math.min(png.height - 1, Math.floor(y / scale));
          small.data.set(png.data.subarray((sy * png.width + sx) * 4, (sy * png.width + sx) * 4 + 4), (y * small.width + x) * 4);
        }
      const img = { data: new Uint8ClampedArray(small.data), width: small.width, height: small.height };
      const t0 = performance.now();
      const faces = detectFaces(cv, img);
      const det = faces[0] ?? null;
      // Every placement the scan step could pick with its center-color hint.
      const others = faces.flatMap((f, n) => [...(n ? [f] : []), ...(f.alternatives ?? [])]);
      const ms = performance.now() - t0;
      const up = (p: { x: number; y: number }) => ({ x: p.x / scale, y: p.y / scale });
      let note = "";
      if (det) {
        found++;
        det.candidates.forEach((c) => drawDot(png, c.c.x / scale, c.c.y / scale, 3, [255, 0, 255, 255]));
        const cs = det.corners.map(up);
        cs.forEach((c, k) => drawLine(png, c, cs[(k + 1) % 4], [168, 85, 247, 255]));
        det.centers.map(up).forEach((c) => drawDot(png, c.x, c.y, 5, [0, 0, 0, 255]));
        const m = meta.find((x) => x.file.endsWith(f));
        if (m) {
          checked++;
          const expected = Array.from(applyMoves(solved(), m.setup).slice(18, 27));
          const read = (centers: typeof det.centers) => sampleAt(img, centers, det.stickerSize * 0.25).map(nearest);
          const got = read(det.centers);
          const ok = got.every((c, k) => c === expected[k]);
          if (ok) correct++;
          const alt = ok ? -1 : others.findIndex((a) => read(a.centers).every((c, k) => c === expected[k]));
          if (ok || alt >= 0) hinted++;
          note = ok ? "colors ✓" : `colors ✗ got ${got.join("")} want ${expected.join("")}${alt >= 0 ? `; runner-up ${alt + 1} ✓` : ""}`;
        } else if (process.env.SOLVED) {
          // On a solved cube every sticker of the face matches the center.
          const spread = (centers: typeof det.centers) => {
            const labs = sampleAt(img, centers, det.stickerSize * 0.25).map(rgbToLab);
            // Compare with the median color, not the center (centers often carry a logo).
            const med = [0, 1, 2].map((k) => labs.map((l) => l[k]).sort((a, b) => a - b)[4]) as typeof labs[0];
            // Allow up to two cells to differ: fingers over stickers.
            return labs.map((l) => labDist(l, med)).sort((a, b) => a - b)[6];
          };
          const worst = spread(det.centers);
          // With the scan step's hint (expected center color), a runner-up placement could be chosen instead.
          const alt = worst < 30 ? -1 : others.findIndex((a) => spread(a.centers) < 30);
          if (worst < 30) uniform++;
          if (worst < 30 || alt >= 0) hinted++;
          note = worst < 30 ? "one color ✓ (fingers allowed)" : alt >= 0 ? `mixed; runner-up ${alt + 1} ✓` : `mixed colors ✗ (${worst.toFixed(0)})`;
        }
      }
      writeFileSync(join(DIR, "out", f), PNG.sync.write(png));
      lines.push(`${f}: ${det ? `face (${det.seen}/9 seen, ${det.candidates.length} candidates)` : "no face"} ${ms.toFixed(0)}ms ${note}`);
    }
    console.log(lines.join("\n") + `\n\nfound ${found}/${files.length}` + (checked ? `, colors correct ${correct}/${checked} (${hinted} with a center-color hint)` : "") + (process.env.SOLVED ? `, one color ${uniform}/${found} (${hinted} with a center-color hint)` : ""));
    expect(files.length).toBeGreaterThan(0);
  }, 300000);
});

import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { PNG } from "pngjs";
import { describe, expect, it } from "vitest";
import { applyMoves, solved } from "../src/cube/model";
import { detectFace, FaceDetection, findStickers, fitFaces, fitGrid, pickFace, rotateFace, sampleAt, whenReady } from "../src/vision/stickers";

const DIR = "tests/fixtures/rendered";
const PALETTE = [[255, 255, 255], [255, 0, 0], [0, 255, 0], [255, 255, 0], [255, 160, 0], [40, 110, 255]];
const nearest = (rgb: number[]) =>
  PALETTE.map((p, i) => [Math.hypot(p[0] - rgb[0], p[1] - rgb[1], p[2] - rgb[2]), i]).sort((a, b) => a[0] - b[0])[0][1];

describe("sticker detector", () => {
  it("fits a rotated grid with missing stickers", () => {
    const a = (12 * Math.PI) / 180;
    const pts = [];
    for (let j = 0; j < 3; j++)
      for (let i = 0; i < 3; i++) {
        if ((i === 1 && j === 2) || (i === 2 && j === 0)) continue; // two hidden stickers
        const x = 30 * i, y = 30 * j;
        pts.push({ c: { x: 100 + x * Math.cos(a) - y * Math.sin(a), y: 80 + x * Math.sin(a) + y * Math.cos(a) }, size: 25, aspect: 1, angle: 12 });
      }
    pts.push({ c: { x: 400, y: 300 }, size: 25, aspect: 1, angle: 0 }); // stray square elsewhere
    const f = fitGrid(pts)!;
    expect(f.seen).toBe(7);
    expect(f.centers[0].x).toBeCloseTo(100, 0);
    expect(f.centers[0].y).toBeCloseTo(80, 0);
    // the hidden top-right sticker is predicted
    expect(f.centers[2].x).toBeCloseTo(100 + 60 * Math.cos(a), 0);
    expect(f.centers[2].y).toBeCloseTo(80 + 60 * Math.sin(a), 0);
  });

  it("finds two faces side by side as separate faces", () => {
    // Two 3x3 grids sharing an edge, the right one sheared like a face turned away from the camera.
    const pts = [];
    for (let j = 0; j < 3; j++)
      for (let i = 0; i < 3; i++) {
        pts.push({ c: { x: 100 + 30 * i, y: 100 + 30 * j }, size: 24, aspect: 0.95, angle: 0 });
        pts.push({ c: { x: 190 + 18 * i, y: 100 + 30 * j - 9 * i }, size: 18, aspect: 0.6, angle: 10 });
      }
    const faces = fitFaces(pts);
    expect(faces.length).toBe(2);
    expect(faces[0].seen).toBe(9);
    expect(faces[0].centers[4].x).toBeCloseTo(130, 0); // the squarer, bigger face first
    expect(faces[1].centers[4].x).toBeCloseTo(208, 0);
  });

  it("turns a face a quarter turn", () => {
    const f = { centers: [...Array(9).keys()].map((k) => ({ x: k, y: 0 })), corners: [0, 1, 2, 3].map((k) => ({ x: k, y: 0 })) };
    const r = rotateFace(f, 1);
    expect(r.centers.map((p) => p.x)).toEqual([2, 5, 8, 1, 4, 7, 0, 3, 6]);
    expect(r.corners.map((p) => p.x)).toEqual([1, 2, 3, 0]);
    expect(rotateFace(f, 4).centers).toEqual(f.centers);
  });

  it("picks the face by its center color and orients it by a neighbour", () => {
    // 200x100 image: left face green, right face red (just the colors matter here).
    const W = 200, H = 100;
    const data = new Uint8ClampedArray(W * H * 4);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++) data.set(x < 100 ? [0, 200, 0, 255] : [200, 0, 0, 255], (y * W + x) * 4);
    const img = { data, width: W, height: H };
    const face = (cx: number): FaceDetection => {
      const centers = [];
      for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) centers.push({ x: cx + 20 * i, y: 50 + 20 * j });
      const corners = [[-30, -30], [30, -30], [30, 30], [-30, 30]].map(([dx, dy]) => ({ x: cx + dx, y: 50 + dy }));
      return { centers, corners, stickerSize: 16, seen: 9, candidates: [] };
    };
    const faces = [face(150), face(50)];
    const isGreen = (rgb: number[]) => rgb[1] > rgb[0];
    const center = (rgb: [number, number, number]) => (isGreen(rgb) ? 0 : 100);
    // Wanted: the green face. Red should be on its right, which it already is.
    let p = pickFace(img, faces, { center, side: (rgb) => (isGreen(rgb) ? null : 1) })!;
    expect(p.face.centers[4].x).toBe(50);
    expect(p.face.centers[0]).toEqual({ x: 30, y: 30 });
    // If red should be on top instead, the grid is turned so its top row faces the red face.
    p = pickFace(img, faces, { center, side: (rgb) => (isGreen(rgb) ? null : 0) })!;
    expect(p.oriented).toBe(true);
    expect(p.face.centers[1].x).toBeGreaterThan(p.face.centers[4].x);
  });

  it("doesn't leak OpenCV memory frame to frame", async () => {
    const { cv } = await whenReady(createRequire(import.meta.url)("@techstark/opencv-js"));
    const img = { data: new Uint8ClampedArray(960 * 540 * 4).fill(128), width: 960, height: 540 };
    findStickers(cv, img);
    const before = cv.HEAP8.length;
    // A leak of one frame-sized Mat per call would outgrow the heap well within this many frames.
    for (let n = 0; n < 150; n++) findStickers(cv, img);
    expect(cv.HEAP8.length).toBe(before);
  }, 60000);

  it("reads rendered cube frames", async () => {
    const { cv } = await whenReady(createRequire(import.meta.url)("@techstark/opencv-js"));
    const meta: { file: string; setup: string }[] = JSON.parse(readFileSync(`${DIR}/meta.json`, "utf8"));
    let ok = 0;
    for (const m of meta) {
      const png = PNG.sync.read(readFileSync(`${DIR}/${m.file}`));
      const img = { data: new Uint8ClampedArray(png.data), width: png.width, height: png.height };
      const det = detectFace(cv, img);
      if (!det) continue;
      const got = sampleAt(img, det.centers, det.stickerSize * 0.25).map(nearest);
      const want = Array.from(applyMoves(solved(), m.setup).slice(18, 27));
      if (got.every((c, k) => c === want[k])) ok++;
    }
    expect(ok).toBeGreaterThanOrEqual(meta.length - 1);
  }, 60000);
});

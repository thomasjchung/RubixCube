// Shape-based cube face detection with OpenCV.js.
//
// 1. Edges (Canny) -> closed outlines (contours).
// 2. Keep outlines that look like stickers: compact, roughly square, similar sizes.
// 3. Link stickers that sit one sticker-spacing apart, estimate the face's two grid directions from
//    those links, and give every sticker integer grid coordinates.
// 4. Pick the 3x3 window holding the most stickers and fit an affine map grid -> image, which
//    also predicts stickers that weren't seen (fingers, glare). Handles rotation and mild perspective.
// Colors are never used, so this works before the colors are calibrated.

import type { Img } from "./cubeFinder";

// eslint-disable-next-line @typescript-eslint/no-explicit-any
type CV = any;

// The OpenCV module object has a `then` method, so it must never be the value a promise resolves
// to (or `await import(...)` of it): the promise would try to adopt it and never settle.
// It's always passed around wrapped as { cv }.
let cvPromise: Promise<{ cv: CV }> | null = null;

/** Wait until an OpenCV.js module object has finished initializing its WebAssembly runtime. */
export function whenReady(m: CV): Promise<{ cv: CV }> {
  return new Promise((resolve) => {
    const poll = () => (m.Mat ? resolve({ cv: m }) : setTimeout(poll, 50));
    poll();
  });
}

/** Load OpenCV.js in the browser as a classic script (about 10 MB, so on demand and only once). */
export function loadOpenCV(): Promise<{ cv: CV }> {
  cvPromise ??= import("@techstark/opencv-js/dist/opencv.js?url").then(
    ({ default: url }) =>
      new Promise<{ cv: CV }>((resolve, reject) => {
        const el = document.createElement("script");
        el.src = url;
        el.async = true;
        el.onload = () => whenReady((window as unknown as { cv: CV }).cv).then(resolve);
        el.onerror = () => reject(new Error("Could not load OpenCV.js"));
        document.head.appendChild(el);
      }),
  );
  return cvPromise;
}

export interface P {
  x: number;
  y: number;
}

export interface Sticker {
  c: P;
  size: number;
  /** short side / long side of the outline's bounding rectangle */
  aspect: number;
  /** rotation of the outline in degrees, folded into [0, 90) */
  angle: number;
}

export interface FaceDetection {
  /** 9 sticker centers, row-major as the camera sees the face, in pixels of the input image */
  centers: P[];
  /** outer corners of the face: top-left, top-right, bottom-right, bottom-left */
  corners: P[];
  /** typical sticker side length in pixels */
  stickerSize: number;
  /** how many of the 9 stickers were actually seen (the rest are predicted) */
  seen: number;
  /** every sticker-like outline found, for debugging overlays */
  candidates: Sticker[];
  /** other placements that fit the seen stickers equally well (part of the face was hidden) */
  alternatives?: Omit<FaceDetection, "candidates">[];
}

export interface DetectOptions {
  canny?: [number, number];
}

/**
 * Find sticker-like outlines from two sources, since neither catches every sticker:
 * - edges (Canny): works for any cube body color, but small stickers get swallowed by thick edges;
 * - brightness: stickers are brighter than the plastic around them, and flat backgrounds drop out
 *   because they aren't brighter than their own surroundings.
 */
export function findStickers(cv: CV, img: Img, opts: DetectOptions = {}): Sticker[] {
  const src = cv.matFromImageData(img);
  const gray = new cv.Mat();
  const bin = new cv.Mat();
  const channels = new cv.MatVector();
  const kernel = cv.Mat.ones(3, 3, cv.CV_8U);
  const out: Sticker[] = [];
  try {
    cv.cvtColor(src, gray, cv.COLOR_RGBA2GRAY);
    cv.GaussianBlur(gray, gray, new cv.Size(5, 5), 0);
    const [lo, hi] = opts.canny ?? [20, 60];
    cv.Canny(gray, bin, lo, hi);
    cv.dilate(bin, bin, kernel);
    collect(cv, img, bin, cv.RETR_LIST, out);

    // Brightness = max(R, G, B), so saturated colors count as bright as white.
    // (MatVector.get returns a new Mat each call; they must be freed or the WASM heap fills up.)
    cv.split(src, channels);
    const [r, g, b] = [0, 1, 2].map((k) => channels.get(k));
    cv.max(r, g, gray);
    cv.max(gray, b, gray);
    [r, g, b].forEach((m) => m.delete());
    const block = Math.round(img.height * 0.15) | 1;
    cv.adaptiveThreshold(gray, bin, 255, cv.ADAPTIVE_THRESH_MEAN_C, cv.THRESH_BINARY, block, -15);
    cv.erode(bin, bin, kernel);
    collect(cv, img, bin, cv.RETR_EXTERNAL, out);
  } finally {
    [src, gray, bin, channels, kernel].forEach((m) => m.delete());
  }
  return dedupe(out);
}

/** Outlines in a binary image that are compact, convex, sticker-sized blobs. */
function collect(cv: CV, img: Img, bin: CV, mode: number, out: Sticker[]) {
  const contours = new cv.MatVector();
  const hierarchy = new cv.Mat();
  try {
    cv.findContours(bin, contours, hierarchy, mode, cv.CHAIN_APPROX_SIMPLE);
    const h = img.height;
    const minSide = h * 0.022;
    const maxSide = h * 0.3;
    for (let i = 0; i < contours.size(); i++) {
      const c = contours.get(i);
      const area = cv.contourArea(c);
      if (area < minSide * minSide || area > maxSide * maxSide) {
        c.delete();
        continue;
      }
      const r = cv.minAreaRect(c);
      const w = r.size.width, hh = r.size.height;
      const aspect = Math.min(w, hh) / Math.max(w, hh);
      const fill = area / (w * hh);
      // Convex-ish: compare with the hull so star/ragged shapes drop out.
      const hull = new cv.Mat();
      cv.convexHull(c, hull, false, true);
      const solidity = area / Math.max(1, cv.contourArea(hull));
      hull.delete();
      c.delete();
      // Stickers on a face seen at an angle are squashed (low aspect) and sheared (lower fill).
      if (aspect < 0.35 || fill < 0.6 || solidity < 0.88) continue;
      out.push({ c: { x: r.center.x, y: r.center.y }, size: Math.sqrt(area), aspect, angle: ((r.angle % 90) + 90) % 90 });
    }
  } finally {
    contours.delete();
    hierarchy.delete();
  }
}

/** The inner and outer edge of one sticker give two outlines; keep one per location. */
function dedupe(list: Sticker[]): Sticker[] {
  const sorted = list.slice().sort((a, b) => a.size - b.size);
  const kept: Sticker[] = [];
  for (const s of sorted) {
    const dup = kept.find((k) => Math.hypot(k.c.x - s.c.x, k.c.y - s.c.y) < 0.4 * Math.min(k.size, s.size) + 1);
    if (dup) {
      // Prefer the larger outline (closer to the sticker's true size) when nested.
      if (s.size < dup.size * 1.6) Object.assign(dup, s);
    } else kept.push({ ...s });
  }
  return kept;
}

/** Every face found in the image (up to 3 are visible at once), best first. */
export function detectFaces(cv: CV, img: Img, opts: DetectOptions = {}): FaceDetection[] {
  const candidates = findStickers(cv, img, opts);
  return fitFaces(candidates).map((f) => ({ ...f, candidates }));
}

/** The single best face (the one most squarely toward the camera). */
export function detectFace(cv: CV, img: Img, opts: DetectOptions = {}): FaceDetection | null {
  return detectFaces(cv, img, opts)[0] ?? null;
}

type RGB3 = [number, number, number];

/**
 * What the caller knows about the face it wants, from the cube's center colors (centers never
 * move, so they identify faces): how unlike the wanted center a color is, and on which side of
 * the wanted face a neighbouring center should appear.
 */
export interface FaceHint {
  /** distance of a center color from the wanted face's center color (lower = more alike) */
  center: (rgb: RGB3) => number;
  /** side of the wanted face (0 top, 1 right, 2 bottom, 3 left, as the camera sees it) where a
   *  face with this center color belongs, or null if the color isn't clearly one of its neighbours */
  side?: (rgb: RGB3) => number | null;
}

export interface Picked {
  face: Omit<FaceDetection, "candidates">;
  /** the grid was turned to match a neighbouring face's center */
  oriented: boolean;
}

/**
 * Choose the face to read. With a hint: the face (or runner-up placement, when part of a face was
 * hidden) whose center sticker best matches the wanted center, turned so that any neighbouring
 * face seen next to it sits on the side the hint expects.
 */
export function pickFace(img: Img, faces: FaceDetection[], hint?: FaceHint): Picked | null {
  if (!faces.length) return null;
  if (!hint) return { face: faces[0], oriented: false };
  const centerOf = (f: Fit) => sampleAt(img, [f.centers[4]], f.stickerSize * 0.25)[0];
  // Runner-ups only win when clearly better: they are less likely placements to begin with.
  let best: { face: Fit; d: number } | null = null;
  faces.forEach((f, n) => {
    const d = hint.center(centerOf(f)) + n * 2;
    if (!best || d < best.d) best = { face: f, d };
    for (const a of f.alternatives ?? []) {
      const da = hint.center(centerOf(a)) + 12;
      if (da < best.d) best = { face: a, d: da };
    }
  });
  let face: Fit = best!.face;
  if (!hint.side) return { face, oriented: false };

  // Which side of this face each other face is on, as the grid currently reads it.
  for (const other of faces) {
    if (len(sub(other.centers[4], face.centers[4])) < face.stickerSize) continue; // the same face
    const want = hint.side(centerOf(other));
    if (want === null) continue;
    const seen = sideOf(face, other.centers[4]);
    return { face: rotateFace(face, (seen - want + 4) % 4), oriented: true };
  }
  return { face, oriented: false };
}

/** Re-read a face as if turned a quarter turn counter-clockwise k times (side k becomes the top). */
export function rotateFace<T extends Pick<Fit, "centers" | "corners">>(f: T, k: number): T {
  let { centers, corners } = f;
  for (let n = 0; n < k; n++) {
    const old = centers;
    centers = [];
    for (let r = 0; r < 3; r++) for (let col = 0; col < 3; col++) centers.push(old[col * 3 + (2 - r)]);
  }
  corners = corners.map((_, i) => corners[(i + k) % 4]);
  return { ...f, centers, corners };
}

// ---------------------------------------------------------------------------
// Grid fitting (pure JS, no OpenCV).

const sub = (a: P, b: P): P => ({ x: a.x - b.x, y: a.y - b.y });
const len = (a: P) => Math.hypot(a.x, a.y);

type Fit = Omit<FaceDetection, "candidates">;

/** Find faces one at a time, removing each face's stickers before looking for the next. */
export function fitFaces(stickers: Sticker[]): Fit[] {
  const faces: Fit[] = [];
  let left = stickers.map((_, i) => i);
  for (let n = 0; n < 3 && left.length >= 5; n++) {
    const f = fitBest(stickers, left);
    if (!f) break;
    faces.push(f.fit);
    left = left.filter((i) => !f.used.has(i));
  }
  // The face most squarely toward the camera looks biggest; prefer it among well-seen faces.
  const top = Math.max(0, ...faces.map((f) => f.seen));
  return faces.sort((p, q) => Number(q.seen >= top - 2) - Number(p.seen >= top - 2) || area(q) - area(p));
}

/** On-screen area of a face (bigger = more squarely toward the camera). */
export function faceArea(f: Pick<Fit, "corners">): number {
  const [a, b, , d] = f.corners;
  return Math.abs((b.x - a.x) * (d.y - a.y) - (b.y - a.y) * (d.x - a.x));
}
const area = faceArea;

/** Which side of a face's grid (0 top, 1 right, 2 bottom, 3 left, as the grid reads) a point lies on. */
function sideOf(f: Pick<Fit, "centers">, p: P): number {
  const c = f.centers;
  const up = sub(c[1], c[7]), right = sub(c[5], c[3]);
  const d = sub(p, c[4]);
  const u = (d.x * up.x + d.y * up.y) / (up.x * up.x + up.y * up.y);
  const r = (d.x * right.x + d.y * right.y) / (right.x * right.x + right.y * right.y);
  return Math.abs(u) >= Math.abs(r) ? (u > 0 ? 0 : 2) : r > 0 ? 1 : 3;
}

/**
 * The faces around `front`, each with the side of the front it's on, and turned so that it reads
 * in the cube's standard sticker order: the face above has its bottom row against the front, the
 * face to the right its left column, and so on (as if each face were viewed head-on with the
 * front face's top edge kept up).
 */
export function sidesOf<T extends Pick<Fit, "centers" | "corners" | "stickerSize">>(front: T, faces: T[]): { side: number; face: T }[] {
  const out: { side: number; face: T }[] = [];
  for (const f of faces) {
    if (f === front || len(sub(f.centers[4], front.centers[4])) < front.stickerSize) continue;
    const side = sideOf(front, f.centers[4]);
    if (out.some((o) => o.side === side)) continue;
    const toFront = sideOf(f, front.centers[4]);
    const want = (side + 2) % 4;
    out.push({ side, face: rotateFace(f, (toFront - want + 4) % 4) });
  }
  return out;
}

export function fitGrid(stickers: Sticker[]): Fit | null {
  return fitFaces(stickers)[0] ?? null;
}

interface Placement {
  fit: Fit;
  used: Set<number>;
  conflicts: number;
  resid: number;
}

/**
 * Best single face among the given stickers. Every sticker with two roughly perpendicular links
 * to similar-looking neighbours proposes a grid (origin + two step vectors); since the steps come
 * from one sticker's own neighbours they describe that sticker's face, not the one next to it.
 * Each proposal is scored by the 3x3 windows around its seed.
 */
function fitBest(stickers: Sticker[], pool: number[]): { fit: Fit; used: Set<number> } | null {
  const nbrs = new Map<number, P[]>(pool.map((i) => [i, []]));
  for (const i of pool)
    for (const j of pool) {
      if (j <= i) continue;
      const a = stickers[i], b = stickers[j];
      const ratio = a.size / b.size;
      if (ratio < 0.7 || ratio > 1.43) continue;
      // Stickers on one face look alike; stickers on the next face over are foreshortened differently.
      if (Math.abs(a.aspect - b.aspect) > 0.3) continue;
      const da = Math.abs(a.angle - b.angle);
      if (Math.min(da, 90 - da) > 20) continue;
      const d = sub(b.c, a.c);
      const dl = len(d);
      const s = (a.size + b.size) / 2;
      // The outline can be well inside the sticker (thick edges on small stickers), so allow wide gaps.
      if (dl < 0.95 * s || dl > 2.3 * s) continue;
      nbrs.get(i)!.push(d);
      nbrs.get(j)!.push({ x: -d.x, y: -d.y });
    }

  const all: Placement[] = [];
  for (const seed of pool) {
    const ds = nbrs.get(seed)!;
    for (let a = 0; a < ds.length; a++)
      for (let b = a + 1; b < ds.length; b++) {
        const u = ds[a], v = ds[b];
        const lu = len(u), lv = len(v);
        if (lu / lv < 0.6 || lu / lv > 1.67) continue;
        const sin = Math.abs(u.x * v.y - u.y * v.x) / (lu * lv);
        if (sin < 0.6) continue; // need two clearly different directions (not a diagonal pair)
        all.push(...placements(stickers, pool, seed, u, v));
      }
  }
  if (!all.length) return null;
  all.sort((p, q) => q.fit.seen - p.fit.seen || p.conflicts - q.conflicts || p.resid - q.resid);
  const best = all[0];
  // Runner-up placements over mostly the same stickers: when part of the face is hidden, or two
  // faces line up, the true 3x3 window can be one row or column over. Shape alone can't always
  // tell; the caller can choose by the center sticker's color (pickFace).
  const alts: Placement[] = [];
  for (const p of all.slice(1)) {
    if (alts.length >= 3 || p.fit.seen < best.fit.seen - 1) break;
    if (p.conflicts > best.conflicts) continue;
    if ([...p.used].filter((i) => best.used.has(i)).length < 4) continue;
    if (sameGrid(p.fit, best.fit) || alts.some((a) => sameGrid(a.fit, p.fit))) continue;
    alts.push(p);
  }
  const fit = alts.length ? { ...best.fit, alternatives: alts.map((a) => a.fit) } : best.fit;
  return { fit, used: best.used };
}

const sameGrid = (a: Fit, b: Fit) => len(sub(a.centers[4], b.centers[4])) < 0.3 * a.stickerSize;

/** The plausible 3x3 placements of the grid spanned by steps u, v from the seed sticker. */
function placements(stickers: Sticker[], pool: number[], seed: number, u: P, v: P): Placement[] {
  const o = stickers[seed].c;
  const det = u.x * v.y - u.y * v.x;
  // Stickers of one face are foreshortened alike: similar size and outline shape.
  const alike = (k: number, ref: Sticker) =>
    stickers[k].size > 0.65 * ref.size && stickers[k].size < 1.55 * ref.size && Math.abs(stickers[k].aspect - ref.aspect) <= 0.25;
  // Lattice coordinates of every sticker near the seed.
  const cells = new Map<string, { i: number; j: number; k: number; err: number }>();
  const near: { k: number; fi: number; fj: number }[] = [];
  for (const k of pool) {
    const d = sub(stickers[k].c, o);
    const fi = (d.x * v.y - d.y * v.x) / det;
    const fj = (u.x * d.y - u.y * d.x) / det;
    if (Math.abs(fi) > 3.6 || Math.abs(fj) > 3.6) continue;
    near.push({ k, fi, fj });
    if (!alike(k, stickers[seed])) continue;
    const i = Math.round(fi), j = Math.round(fj);
    const err = Math.hypot(fi - i, fj - j);
    if (err > 0.25 || Math.abs(i) > 2 || Math.abs(j) > 2) continue;
    const key = `${i},${j}`;
    const prev = cells.get(key);
    if (!prev || err < prev.err) cells.set(key, { i, j, k, err });
  }
  const pts = [...cells.values()];
  const out: Placement[] = [];
  let top = 0;
  const wins: { i0: number; j0: number; inside: typeof pts }[] = [];
  for (let i0 = -2; i0 <= 0; i0++)
    for (let j0 = -2; j0 <= 0; j0++) {
      const inside = pts.filter((p) => p.i >= i0 && p.i <= i0 + 2 && p.j >= j0 && p.j <= j0 + 2);
      if (inside.length < 5) continue;
      top = Math.max(top, inside.length);
      wins.push({ i0, j0, inside });
    }
  for (const { i0, j0, inside } of wins) {
    if (inside.length < top) continue;
    // Re-read the stickers against the fitted window (better than the seed's own two steps, which
    // drift under perspective), then refit.
    let cells = inside.map((p) => ({ gi: p.i - i0, gj: p.j - j0, k: p.k }));
    const first = fitWindow(stickers, cells);
    if (!first) continue;
    const asp = cells.map((c) => stickers[c.k].aspect).sort((a, b) => a - b);
    const typical: Sticker = { c: o, size: first.fit.stickerSize, aspect: asp[asp.length >> 1], angle: 0 };
    const like = (k: number) => alike(k, typical);
    const grid = (A: number[], k: number) => {
      const d = sub(stickers[k].c, { x: A[0], y: A[3] });
      const det2 = A[1] * A[5] - A[2] * A[4];
      return { gi: (d.x * A[5] - d.y * A[2]) / det2, gj: (A[1] * d.y - A[4] * d.x) / det2 };
    };
    const byCell = new Map<string, { gi: number; gj: number; k: number; err: number }>();
    for (const n of near) {
      if (!like(n.k)) continue;
      const g = grid(first.A, n.k);
      const gi = Math.round(g.gi), gj = Math.round(g.gj);
      const err = Math.hypot(g.gi - gi, g.gj - gj);
      if (gi < 0 || gi > 2 || gj < 0 || gj > 2 || err > 0.3) continue;
      const prev = byCell.get(`${gi},${gj}`);
      if (!prev || err < prev.err) byCell.set(`${gi},${gj}`, { gi, gj, k: n.k, err });
    }
    if (byCell.size > cells.length) cells = [...byCell.values()];
    const fit = cells === first.cells ? first : fitWindow(stickers, cells) ?? first;
    cells = fit.cells;
    // A sticker-sized outline inside this window that isn't on one of its cells belongs to
    // another face (or isn't a sticker): the window has slid off this face.
    let conflicts = 0;
    for (const n of near) {
      if (!like(n.k) || cells.some((c) => c.k === n.k)) continue;
      const g = grid(fit.A, n.k);
      if (g.gi > -0.5 && g.gi < 2.5 && g.gj > -0.5 && g.gj < 2.5) conflicts++;
    }
    out.push({ fit: fit.fit, used: new Set(cells.map((c) => c.k)), conflicts, resid: fit.resid });
  }
  return out;
}

/** Least-squares grid through the seen stickers of one window; null if they don't lie on one. */
type Cell = { gi: number; gj: number; k: number };

function fitWindow(stickers: Sticker[], cells: Cell[]): { fit: Fit; resid: number; A: number[]; cells: Cell[] } | null {
  const A = fitAffine(cells.map((c) => [c.gi, c.gj] as [number, number]), cells.map((c) => stickers[c.k].c));
  if (!A) return null;
  let map = (gi: number, gj: number): P => ({ x: A[0] + A[1] * gi + A[2] * gj, y: A[3] + A[4] * gi + A[5] * gj });
  const spacing = (len({ x: A[1], y: A[4] }) + len({ x: A[2], y: A[5] })) / 2;
  const resid = cells.map((c) => len(sub(map(c.gi, c.gj), stickers[c.k].c))).sort((a, b) => a - b);
  if (resid[resid.length >> 1] > 0.18 * spacing || resid[resid.length - 1] > 0.45 * spacing) return null;

  // Orient the grid the way the camera sees it: columns run left to right, rows top to bottom.
  const col = { x: A[1], y: A[4] }, row = { x: A[2], y: A[5] };
  const swap = Math.abs(col.x) < Math.abs(row.x);
  const [c, r] = swap ? [row, col] : [col, row];
  const fi = c.x < 0, fj = r.y < 0;
  const raw = map;
  map = (i, j) => {
    const a = fi ? 2 - i : i, b = fj ? 2 - j : j;
    return swap ? raw(b, a) : raw(a, b);
  };

  const centers: P[] = [];
  for (let j = 0; j < 3; j++) for (let i = 0; i < 3; i++) centers.push(map(i, j));
  const corners = [map(-0.5, -0.5), map(2.5, -0.5), map(2.5, 2.5), map(-0.5, 2.5)];
  const sizes = cells.map((c) => stickers[c.k].size).sort((a, b) => a - b);
  const meanResid = resid.reduce((s, x) => s + x, 0) / resid.length / spacing;
  // Stickers of one face are foreshortened alike; a window that takes a row from the next face
  // over mixes flatter and squarer outlines.
  const asp = cells.map((c) => stickers[c.k].aspect);
  const am = asp.reduce((s, x) => s + x, 0) / asp.length;
  const spread = Math.sqrt(asp.reduce((s, x) => s + (x - am) ** 2, 0) / asp.length);
  return { fit: { centers, corners, stickerSize: sizes[sizes.length >> 1], seen: cells.length }, resid: meanResid + spread, A, cells };
}

/** Solve x = a0 + a1*i + a2*j and y = b0 + b1*i + b2*j by least squares. */
function fitAffine(ij: [number, number][], p: P[]): number[] | null {
  // Normal equations for [1, i, j].
  const M = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  const bx = [0, 0, 0], by = [0, 0, 0];
  ij.forEach(([i, j], k) => {
    const v = [1, i, j];
    for (let r = 0; r < 3; r++) {
      for (let c = 0; c < 3; c++) M[r][c] += v[r] * v[c];
      bx[r] += v[r] * p[k].x;
      by[r] += v[r] * p[k].y;
    }
  });
  const sx = solve3(M, bx), sy = solve3(M, by);
  return sx && sy ? [...sx, ...sy] : null;
}

function solve3(M: number[][], b: number[]): number[] | null {
  const det = (m: number[][]) =>
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0]) + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
  const d = det(M);
  if (Math.abs(d) < 1e-9) return null;
  return [0, 1, 2].map((k) => det(M.map((row, r) => row.map((v, c) => (c === k ? b[r] : v)))) / d);
}

/** Median color in a small square around each point. */
export function sampleAt(img: Img, pts: P[], radius: number): [number, number, number][] {
  const rad = Math.max(1, Math.round(radius));
  return pts.map(({ x, y }) => {
    const rs: number[] = [], gs: number[] = [], bs: number[] = [];
    for (let dy = -rad; dy <= rad; dy++)
      for (let dx = -rad; dx <= rad; dx++) {
        const px = Math.min(img.width - 1, Math.max(0, Math.round(x + dx)));
        const py = Math.min(img.height - 1, Math.max(0, Math.round(y + dy)));
        const k = (py * img.width + px) * 4;
        rs.push(img.data[k]);
        gs.push(img.data[k + 1]);
        bs.push(img.data[k + 2]);
      }
    const med = (a: number[]) => a.sort((p, q) => p - q)[a.length >> 1];
    return [med(rs), med(gs), med(bs)];
  });
}

/**
 * How uniform each sticker looks: the share of pixels in a patch a bit wider than the sampling
 * one that are close to the patch's median color. A sticker caught mid-turn (half of it slid
 * under its neighbour, or smeared by motion blur) scores low.
 */
export function sampleUniformity(img: Img, pts: P[], radius: number): number[] {
  const rad = Math.max(2, Math.round(radius * 1.6));
  const step = rad > 6 ? 2 : 1;
  return pts.map(({ x, y }) => {
    const px: number[] = [];
    for (let dy = -rad; dy <= rad; dy += step)
      for (let dx = -rad; dx <= rad; dx += step) {
        const qx = Math.min(img.width - 1, Math.max(0, Math.round(x + dx)));
        const qy = Math.min(img.height - 1, Math.max(0, Math.round(y + dy)));
        px.push((qy * img.width + qx) * 4);
      }
    const ch = (o: number) => px.map((k) => img.data[k + o]).sort((a, b) => a - b)[px.length >> 1];
    const m = [ch(0), ch(1), ch(2)];
    let near = 0;
    for (const k of px) if (Math.abs(img.data[k] - m[0]) + Math.abs(img.data[k + 1] - m[1]) + Math.abs(img.data[k + 2] - m[2]) < 70) near++;
    return near / px.length;
  });
}

export interface LiveFace {
  /** sticker centers and outer corners as fractions of the frame (raw, unmirrored) */
  centers: P[];
  corners: P[];
  colors: [number, number, number][];
  seen: number;
  /** sampling radius in pixels of the processed image */
  radius: number;
  /** turned to match a neighbouring face's center */
  oriented?: boolean;
  /** per sticker, how uniform it looks (low mid-turn); see sampleUniformity */
  uniform?: number[];
}

/** Turn a fixed square (fractions of the frame) into face geometry, for the fallback grid. */
export function squareFace(box: { x: number; y: number; w: number; h: number }): Pick<LiveFace, "centers" | "corners"> {
  const at = (gi: number, gj: number): P => ({ x: box.x + (box.w * (gi + 0.5)) / 3, y: box.y + (box.h * (gj + 0.5)) / 3 });
  const centers: P[] = [];
  for (let gj = 0; gj < 3; gj++) for (let gi = 0; gi < 3; gi++) centers.push(at(gi, gj));
  return { centers, corners: [at(-0.5, -0.5), at(2.5, -0.5), at(2.5, 2.5), at(-0.5, 2.5)] };
}

/**
 * Detection for live video: remembers the last face for a few frames so a single missed
 * frame (motion blur, a finger passing) doesn't make the grid flicker.
 */
/** frames a far-away grid must hold before it replaces the current one, and the most frames the current one is kept meanwhile */
const SWITCH_FRAMES = 5;
/**
 * The face kept as the front while it still looks at least this big next to the most head-on
 * one. A cube seen corner-on doesn't flip between two fronts, but a turned-away face (after a
 * y rotation, say) gives way: the tracker reads the front as the face toward the camera.
 */
const FRONT_KEEP = 0.75;
const HOLD_FRAMES = 15;

export class LiveFaceDetector {
  private last: LiveFace | null = null;
  private held: LiveView | null = null;
  private heldAge = 0;
  private candidate: LiveView | null = null;
  private switching = 0;
  private missed = 0;
  /** sticker-like outlines in the latest frame (for "keep your fingers off the face" hints) */
  candidates = 0;

  constructor(private cv: CV) {}

  update(img: Img, hint?: FaceHint): LiveFace | null {
    const candidates = findStickers(this.cv, img);
    this.candidates = candidates.length;
    const faces = fitFaces(candidates).map((f) => ({ ...f, candidates }));
    const picked = pickFace(img, faces, hint);
    if (picked) {
      const { face } = picked;
      const norm = (p: P) => ({ x: p.x / img.width, y: p.y / img.height });
      this.last = {
        centers: face.centers.map(norm),
        corners: face.corners.map(norm),
        colors: sampleAt(img, face.centers, face.stickerSize * 0.25),
        seen: face.seen,
        radius: face.stickerSize * 0.25,
        oriented: picked.oriented,
      };
      this.missed = 0;
      return this.last;
    }
    return this.remembered(img);
  }

  /**
   * Everything visible for move tracking: the front face plus the faces around it.
   * `isFront` recognizes the previous front by its center color, so the front stays the same face
   * while it's still reasonably head-on (a cube tilted to 45° doesn't flip between two "fronts").
   */
  view(img: Img, isFront?: (center: RGB3) => boolean): LiveView | null {
    const candidates = findStickers(this.cv, img);
    this.candidates = candidates.length;
    const faces = fitFaces(candidates);
    if (!faces.length) {
      const last = this.remembered(img);
      return last && { ...last, sides: [] };
    }
    let front = faces[0];
    if (isFront) {
      const keep = faces.find(
        (f) => f.seen >= 6 && area(f) >= FRONT_KEEP * area(faces[0]) && isFront(sampleAt(img, [f.centers[4]], f.stickerSize * 0.25)[0]),
      );
      if (keep) front = keep;
    }
    // A camera sits above the cube, never below it: if a well-seen face lies right below the
    // front in the picture, the "front" is really the top face, seen from above.
    const below = faces.find((f) => {
      if (f === front || f.seen < 6 || area(f) < 0.45 * area(front)) return false;
      const dx = f.centers[4].x - front.centers[4].x, dy = f.centers[4].y - front.centers[4].y;
      return dy > Math.abs(dx) && dy > front.stickerSize * 1.5;
    });
    if (below) front = below;
    const norm = (p: P) => ({ x: p.x / img.width, y: p.y / img.height });
    const live = (f: Fit) => ({
      centers: f.centers.map(norm),
      corners: f.corners.map(norm),
      colors: sampleAt(img, f.centers, f.stickerSize * 0.25),
      uniform: sampleUniformity(img, f.centers, f.stickerSize * 0.25),
      seen: f.seen,
      radius: f.stickerSize * 0.25,
    });
    const found: LiveView = { ...live(front), sides: sidesOf(front, faces).map(({ side, face }) => ({ side, ...live(face) })) };
    const view = this.steady(img, found, candidates);
    this.last = view;
    this.missed = 0;
    return view;
  }

  /**
   * Keep the grid where the face was while a layer turns. Mid-turn, half a layer is tilted and
   * the best 3x3 fit hops to another window of stickers (part of the top face, the turning row),
   * which would make every sticker look changed. A grid far from the previous one is believed
   * only once it has held for a few frames (the cube really moved, or was rotated); until then
   * the previous grid is sampled again in the new frame.
   */
  private steady(img: Img, found: LiveView, stickers: Sticker[]): LiveView {
    const held = this.held;
    const pitch = (v: LiveFace) => Math.hypot((v.centers[0].x - v.centers[1].x) * img.width, (v.centers[0].y - v.centers[1].y) * img.height);
    // In-plane angle of a grid's rows (folded to a quarter turn: a grid read from another corner is the same grid).
    const angle = (v: LiveFace) => Math.atan2((v.centers[2].y - v.centers[0].y) * img.height, (v.centers[2].x - v.centers[0].x) * img.width);
    const turned = (a: LiveFace, b: LiveFace) => {
      const d = Math.abs(((angle(a) - angle(b)) % (Math.PI / 2) + Math.PI / 2) % (Math.PI / 2));
      return Math.min(d, Math.PI / 2 - d) > (12 * Math.PI) / 180;
    };
    // Far: moved by more than half a sticker, grown or shrunk, or turned in the picture (an F turn
    // spins the front's stickers; a grid that spun with them would see no change at all).
    const far = (a: LiveFace, b: LiveFace) =>
      Math.hypot((a.centers[4].x - b.centers[4].x) * img.width, (a.centers[4].y - b.centers[4].y) * img.height) > 0.6 * pitch(b) ||
      Math.abs(pitch(a) / pitch(b) - 1) > 0.3 ||
      turned(a, b);
    // How many of a grid's cells hold a sticker-like outline in this frame.
    const support = (v: LiveFace) => {
      const r = 0.35 * pitch(v);
      return v.centers.filter((c) => stickers.some((st) => Math.hypot(st.c.x - c.x * img.width, st.c.y - c.y * img.height) < r)).length;
    };
    const shift = held
      ? (() => {
          const p = pitch(held);
          let rot = angle(found) - angle(held);
          rot = ((rot + Math.PI / 4) % (Math.PI / 2) + Math.PI / 2) % (Math.PI / 2) - Math.PI / 4;
          return { dx: ((found.centers[4].x - held.centers[4].x) * img.width) / p, dy: ((found.centers[4].y - held.centers[4].y) * img.height) / p, rot };
        })()
      : undefined;
    if (held && far(found, held) && this.heldAge < HOLD_FRAMES) {
      // The face is still where it was (a fit that slid a row over, around a finger, is no move).
      const stays = support(held) >= support(found);
      this.switching = !stays && this.candidate && !far(found, this.candidate) ? this.switching + 1 : stays ? 0 : 1;
      this.candidate = found;
      if (this.switching < SWITCH_FRAMES) {
        if (!stays) this.heldAge++;
        const px = (v: LiveFace) => v.centers.map((p) => ({ x: p.x * img.width, y: p.y * img.height }));
        return {
          ...held,
          colors: sampleAt(img, px(held), held.radius),
          uniform: sampleUniformity(img, px(held), held.radius),
          sides: held.sides.map((sd) => ({ ...sd, colors: sampleAt(img, px(sd), sd.radius), uniform: sampleUniformity(img, px(sd), sd.radius) })),
          shift,
        };
      }
    }
    this.held = found;
    this.heldAge = 0;
    this.switching = 0;
    this.candidate = null;
    return { ...found, shift };
  }

  private remembered(img: Img): LiveFace | null {
    if (++this.missed > 4) this.last = null;
    if (!this.last) return null;
    const px = this.last.centers.map((p) => ({ x: p.x * img.width, y: p.y * img.height }));
    return { ...this.last, colors: sampleAt(img, px, this.last.radius) };
  }
}

export interface LiveView extends LiveFace {
  /** faces around the front: side 0 top, 1 right, 2 bottom, 3 left; read in standard sticker order */
  sides: (LiveFace & { side: number })[];
  /**
   * Where this frame's best fit is relative to the grid held before it: in sticker pitches across
   * and down the picture, and turned (radians, clockwise in the picture). While the cube is rotated
   * the fit slides off sideways (y), up or down (x), or spins (z).
   */
  shift?: { dx: number; dy: number; rot: number };
}

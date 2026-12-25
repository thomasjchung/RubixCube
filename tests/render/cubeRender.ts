// A small software renderer of a 3x3 cube, for testing the camera tracker on video with exact
// ground truth: any camera angle, turns animated part-way, per-face lighting and glare, motion blur
// (sub-frames averaged), sensor noise, and skin-colored "fingers" passing over the cube.

import { applyMove, MOVE_PERMS, State } from "../../src/cube/model";

type V3 = [number, number, number];
type RGB = [number, number, number];

// Same geometry as src/cube/model.ts: x right, y up, z toward the front.
const FACES = ["U", "R", "F", "D", "L", "B"] as const;
const NORMALS: V3[] = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function faceletPos(f: number, r: number, c: number): V3 {
  switch (FACES[f]) {
    case "U": return [c - 1, 1, r - 1];
    case "R": return [1, 1 - r, 1 - c];
    case "F": return [c - 1, 1 - r, 1];
    case "D": return [c - 1, -1, 1 - r];
    case "L": return [-1, 1 - r, c - 1];
    case "B": return [1 - c, 1 - r, -1];
  }
}
const POS: V3[] = [], NRM: V3[] = [];
for (let f = 0; f < 6; f++) for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) {
  POS.push(faceletPos(f, r, c));
  NRM.push(NORMALS[f]);
}

/** Axis, layers and signed quarter turns of a move, read off its permutation's geometry. */
const MOVE_GEOM: Record<string, { axis: number; layers: number[]; sign: number }> = {
  U: { axis: 1, layers: [1], sign: -1 }, D: { axis: 1, layers: [-1], sign: 1 },
  R: { axis: 0, layers: [1], sign: -1 }, L: { axis: 0, layers: [-1], sign: 1 },
  F: { axis: 2, layers: [1], sign: -1 }, B: { axis: 2, layers: [-1], sign: 1 },
  u: { axis: 1, layers: [1, 0], sign: -1 }, d: { axis: 1, layers: [-1, 0], sign: 1 },
  r: { axis: 0, layers: [1, 0], sign: -1 }, l: { axis: 0, layers: [-1, 0], sign: 1 },
  f: { axis: 2, layers: [1, 0], sign: -1 }, b: { axis: 2, layers: [-1, 0], sign: 1 },
  M: { axis: 0, layers: [0], sign: 1 }, E: { axis: 1, layers: [0], sign: 1 }, S: { axis: 2, layers: [0], sign: -1 },
  x: { axis: 0, layers: [-1, 0, 1], sign: -1 }, y: { axis: 1, layers: [-1, 0, 1], sign: -1 }, z: { axis: 2, layers: [-1, 0, 1], sign: -1 },
};
const amount = (mv: string) => (mv.endsWith("2") ? 2 : mv.endsWith("'") ? -1 : 1);

function rotate(v: V3, axis: number, ang: number): V3 {
  const c = Math.cos(ang), s = Math.sin(ang);
  const [x, y, z] = v;
  if (axis === 0) return [x, y * c - z * s, y * s + z * c];
  if (axis === 1) return [x * c + z * s, y, -x * s + z * c];
  return [x * c - y * s, x * s + y * c, z];
}

export const PALETTE: RGB[] = [[240, 240, 236], [200, 22, 30], [20, 170, 70], [250, 215, 20], [255, 110, 10], [20, 70, 200]];

export interface Camera {
  /** degrees above the cube's equator, and around it (0 = straight at F) */
  lat: number;
  lon: number;
  /** degrees the cube is rolled about the viewing axis */
  roll?: number;
  dist?: number;
  width?: number;
  height?: number;
  /** cube center in the image, as fractions */
  cx?: number;
  cy?: number;
  /** cube size: focal length scale */
  scale?: number;
}

export interface Look {
  /** extra brightness on faces lit from above (0 = none) */
  glare?: number;
  noise?: number;
  /** skin ellipses: center (image fractions), radii (fractions of height) */
  fingers?: { x: number; y: number; rx: number; ry: number; rot: number }[];
}

interface Quad {
  pts: [number, number][];
  depth: number;
  color: RGB;
}

/**
 * Render the cube in `state`, with move `mv` (if any) turned `progress` (0..1) of the way.
 * Returns RGBA pixels.
 */
export function render(state: State, cam: Camera, look: Look = {}, mv?: string, progress = 0, rng: () => number = Math.random): { width: number; height: number; data: Uint8ClampedArray } {
  const W = cam.width ?? 640, H = cam.height ?? 480;
  const dist = cam.dist ?? 14;
  const lat = (cam.lat * Math.PI) / 180, lon = (cam.lon * Math.PI) / 180, roll = ((cam.roll ?? 0) * Math.PI) / 180;
  const f = (cam.scale ?? 1) * H * 0.75 * (dist / 5);
  const cx = (cam.cx ?? 0.5) * W, cy = (cam.cy ?? 0.5) * H;
  // world -> camera: rotate so the camera looks along -z from +z
  const toCam = (p: V3): V3 => {
    let q = rotate(p, 1, -lon);
    q = rotate(q, 0, lat);
    q = rotate(q, 2, roll);
    return [q[0], q[1], q[2] - dist];
  };
  const project = (p: V3): [number, number] => {
    const q = toCam(p);
    return [cx + (f * q[0]) / -q[2], cy - (f * q[1]) / -q[2]];
  };
  const g = mv ? MOVE_GEOM[mv[0]] : null;
  const ang = g ? (g.sign * amount(mv!) * Math.PI) / 2 * progress : 0;
  const moving = (p: V3) => !!g && g.layers.includes(Math.round(p[g.axis]));
  const place = (p: V3, cubie: V3) => (moving(cubie) ? rotate(p, g!.axis, ang) : p);
  const light: V3 = (() => { const l: V3 = [0.3, 1, 0.6]; const n = Math.hypot(...l); return [l[0] / n, l[1] / n, l[2] / n]; })();
  const shade = (n: V3, c: RGB, sticker: boolean): RGB => {
    const d = Math.max(0, n[0] * light[0] + n[1] * light[1] + n[2] * light[2]);
    const k = 0.55 + 0.5 * d;
    const gl = sticker ? (look.glare ?? 0) * Math.max(0, n[1]) : 0;
    return c.map((v) => Math.min(255, v * k + (255 - v * k) * gl)) as RGB;
  };
  const camPos = (() => {
    // camera position in world space (for back-face culling)
    let q: V3 = [0, 0, dist];
    q = rotate(q, 2, -roll);
    q = rotate(q, 0, -lat);
    return rotate(q, 1, lon);
  })();
  const quads: Quad[] = [];
  const addQuad = (center: V3, n: V3, half: number, color: RGB, cubie: V3, sticker: boolean) => {
    const u: V3 = Math.abs(n[1]) > 0.5 ? [1, 0, 0] : [0, 1, 0];
    const v: V3 = [n[1] * u[2] - n[2] * u[1], n[2] * u[0] - n[0] * u[2], n[0] * u[1] - n[1] * u[0]];
    const corners: V3[] = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => [
      center[0] + (u[0] * a + v[0] * b) * half, center[1] + (u[1] * a + v[1] * b) * half, center[2] + (u[2] * a + v[2] * b) * half,
    ]);
    const c = place(center, cubie), nn = place(n, cubie);
    const view: V3 = [camPos[0] - c[0], camPos[1] - c[1], camPos[2] - c[2]];
    if (nn[0] * view[0] + nn[1] * view[1] + nn[2] * view[2] <= 0) return;
    const pts = corners.map((p) => project(place(p, cubie)));
    quads.push({ pts, depth: toCam(c)[2], color: shade(nn, color, sticker) });
  };
  // cubie bodies (black), then stickers just above them
  for (let x = -1; x <= 1; x++) for (let y = -1; y <= 1; y++) for (let z = -1; z <= 1; z++) {
    const cubie: V3 = [x, y, z];
    for (const n of NORMALS) addQuad([x + n[0] * 0.5, y + n[1] * 0.5, z + n[2] * 0.5], n, 0.5, [18, 18, 20], cubie, false);
  }
  for (let i = 0; i < 54; i++) {
    const p = POS[i], n = NRM[i];
    addQuad([p[0] + n[0] * 0.502, p[1] + n[1] * 0.502, p[2] + n[2] * 0.502], n, 0.42, PALETTE[state[i]], p, true);
  }
  quads.sort((a, b) => a.depth - b.depth); // far (more negative) first

  const data = new Uint8ClampedArray(W * H * 4);
  // background: dark cloth with a gradient
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) {
    const k = (y * W + x) * 4, v = 28 + (y / H) * 30;
    data[k] = v; data[k + 1] = v * 0.95; data[k + 2] = v * 1.05; data[k + 3] = 255;
  }
  for (const q of quads) fillPoly(data, W, H, q.pts, q.color);
  for (const fg of look.fingers ?? []) fillEllipse(data, W, H, fg.x * W, fg.y * H, fg.rx * H, fg.ry * H, fg.rot, [222, 172, 145]);
  const noise = look.noise ?? 4;
  if (noise) for (let k = 0; k < data.length; k += 4) {
    const e = (rng() - 0.5) * 2 * noise;
    data[k] += e; data[k + 1] += e; data[k + 2] += e;
  }
  return { width: W, height: H, data };
}

function fillPoly(data: Uint8ClampedArray, W: number, H: number, pts: [number, number][], c: RGB) {
  const ys = pts.map((p) => p[1]);
  const y0 = Math.max(0, Math.floor(Math.min(...ys))), y1 = Math.min(H - 1, Math.ceil(Math.max(...ys)));
  for (let y = y0; y <= y1; y++) {
    const yc = y + 0.5;
    const xs: number[] = [];
    for (let i = 0; i < pts.length; i++) {
      const [ax, ay] = pts[i], [bx, by] = pts[(i + 1) % pts.length];
      if ((ay <= yc && by > yc) || (by <= yc && ay > yc)) xs.push(ax + ((yc - ay) / (by - ay)) * (bx - ax));
    }
    xs.sort((a, b) => a - b);
    for (let j = 0; j + 1 < xs.length; j += 2) {
      const xa = Math.max(0, Math.ceil(xs[j] - 0.5)), xb = Math.min(W - 1, Math.floor(xs[j + 1] - 0.5));
      for (let x = xa; x <= xb; x++) {
        const k = (y * W + x) * 4;
        data[k] = c[0]; data[k + 1] = c[1]; data[k + 2] = c[2];
      }
    }
  }
}

function fillEllipse(data: Uint8ClampedArray, W: number, H: number, ex: number, ey: number, rx: number, ry: number, rot: number, c: RGB) {
  const r = Math.max(rx, ry);
  const cs = Math.cos(rot), sn = Math.sin(rot);
  for (let y = Math.max(0, Math.floor(ey - r)); y <= Math.min(H - 1, Math.ceil(ey + r)); y++)
    for (let x = Math.max(0, Math.floor(ex - r)); x <= Math.min(W - 1, Math.ceil(ex + r)); x++) {
      const dx = x - ex, dy = y - ey;
      const u = (dx * cs + dy * sn) / rx, v = (-dx * sn + dy * cs) / ry;
      if (u * u + v * v > 1) continue;
      const k = (y * W + x) * 4, sh = 0.85 + 0.15 * (1 - u * u - v * v);
      data[k] = c[0] * sh; data[k + 1] = c[1] * sh; data[k + 2] = c[2] * sh;
    }
}

/** Sanity check used by the tests: rendering a finished turn equals rendering the state after it. */
export function finishedTurnMatches(state: State, mv: string, cam: Camera): boolean {
  const a = render(state, cam, { noise: 0 }, mv, 1);
  const b = render(applyMove(state, mv), cam, { noise: 0 });
  let diff = 0;
  for (let k = 0; k < a.data.length; k += 4) if (Math.abs(a.data[k] - b.data[k]) + Math.abs(a.data[k + 1] - b.data[k + 1]) > 30) diff++;
  return diff < a.data.length / 4 / 500;
}

export const KNOWN_MOVES = Object.keys(MOVE_GEOM).filter((b) => MOVE_PERMS.has(b));

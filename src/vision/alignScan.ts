import { State } from "../cube/model";

/** Sticker k of a face (row-major 3×3) after turning the face a quarter turn clockwise comes from QUARTER[k]. */
const QUARTER = [6, 3, 0, 7, 4, 1, 8, 5, 2];

/** Rotate one face's 9 stickers clockwise by `turns` quarter turns. */
export function rotateFace<T>(face: readonly T[], turns: number): T[] {
  let out = face.slice();
  for (let t = 0; t < ((turns % 4) + 4) % 4; t++) out = QUARTER.map((k) => out[k]);
  return out;
}

/**
 * During the scan a face can be captured turned 90°/180°/270° from the orientation the
 * instructions ask for (cube held tilted, the grid locked on sideways). A face's stickers
 * never leave that face, so each face can be turned on its own to best fit the expected
 * scramble. Returns, per face, how many clockwise quarter turns fit best: the one with the
 * fewest stickers that differ from `expected`, keeping the face as scanned on ties.
 */
export function bestFaceTurns(colors: State, expected: State): number[] {
  return [0, 1, 2, 3, 4, 5].map((f) => {
    const face = Array.from(colors.subarray(f * 9, f * 9 + 9));
    let best = 0;
    let bestDiff = Infinity;
    for (let t = 0; t < 4; t++) {
      const turned = rotateFace(face, t);
      const diff = turned.reduce((n, c, k) => n + (c !== expected[f * 9 + k] ? 1 : 0), 0);
      if (diff < bestDiff) [best, bestDiff] = [t, diff];
    }
    return best;
  });
}

/** Apply per-face quarter turns to a 54-sticker array (colors or raw samples). */
export function turnFaces<T>(stickers: ArrayLike<T>, turns: number[]): T[] {
  const all = Array.from(stickers);
  return turns.flatMap((t, f) => rotateFace(all.slice(f * 9, f * 9 + 9), t));
}

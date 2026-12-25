import { describe, expect, it } from "vitest";
import { applyMoves, solved } from "../src/cube/model";
import { DEFAULT_MEANS } from "../src/vision/colors";
import { retrack } from "../src/vision/retrack";
import type { SolveLog } from "../src/vision/solveTracking";

describe("retrack", () => {
  it("replays a solve log and restores the live settings", () => {
    const start = applyMoves(solved(), ["R"]);
    const colors = (s: Uint8Array) => Array.from(s.slice(18, 27)).map((c) => [[235, 235, 235], [200, 30, 40], [30, 160, 70], [235, 215, 30], [245, 120, 20], [30, 80, 200]][c] as [number, number, number]);
    const grid = Array.from({ length: 9 }, (_, k) => ({ x: 0.4 + (k % 3) * 0.05, y: 0.4 + Math.floor(k / 3) * 0.05 }));
    const frames: SolveLog["frames"] = [];
    for (let i = 0; i < 10; i++) frames.push({ t: i * 33, input: { front: { centers: grid, colors: colors(start), seen: 9, uniform: Array(9).fill(1) }, sides: [], hands: [], aspect: 1 } });
    for (let i = 10; i < 20; i++) frames.push({ t: i * 33, input: { front: { centers: grid, colors: colors(solved()), seen: 9, uniform: Array(9).fill(1) }, sides: [], hands: [], aspect: 1 } });
    const r = retrack({ version: 1, start: Array.from(start), means: DEFAULT_MEANS, frames, ms: 700 });
    expect(r.solved).toBe(true);
    expect(r.moves.map((m) => m.move)).toContain("R'");
  });
});

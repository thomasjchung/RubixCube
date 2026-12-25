import { describe, expect, it } from "vitest";
import { applyMoves, solved, isSolved, applyMove } from "../src/cube/model";
import { exampleSolve } from "../src/cube/analysis";
import { MoveTracker } from "../src/vision/tracker";
if (process.env.CAP) MoveTracker.outlierCap = Number(process.env.CAP);
import { randomScramble } from "../src/cube/scramble";

function rng(seed: number) {
  return () => ((seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648);
}

describe("tracker (simulated camera)", () => {
  it("recovers a solve from front-face observations", () => {
    const r = rng(5);
    let ok = 0;
    const N = 6;
    for (let n = 0; n < N; n++) {
      const sc = randomScramble(21, r);
      const start = applyMoves(solved(), sc);
      const tr = new MoveTracker(start);
      let s = applyMoves(start, ["y"]); // the solver picks it up rotated
      const sol = exampleSolve(s, 0).flatMap((st) => st.suggestion.moves);
      const t0 = performance.now();
      const observe = (st: typeof s, t: number) => {
        // one random sticker hidden by a finger
        const face = Array.from(st.slice(18, 27));
        face[Math.floor(r() * 9)] = -1;
        tr.observe(face, t);
      };
      observe(s, 0);
      const actual = ["y", ...sol];
      for (let i = 0; i < sol.length; i++) {
        s = applyMove(s, sol[i]);
        // sometimes two moves happen between readings
        if (r() < 0.3 && i + 1 < sol.length) { i++; s = applyMove(s, sol[i]); }
        observe(s, i * 200);
      }
      const res = tr.finish(9999);
      const ms = performance.now() - t0;
      console.log(`solve ${n}: ${actual.length} moves, tracked ${res.moves.length}, solved=${res.solved}, ${ms.toFixed(0)}ms total`);
      if (res.solved && isSolved(applyMoves(start, res.moves.map((m) => m.move)))) ok++;
    }
    expect(ok).toBeGreaterThanOrEqual(N - 2);
  }, 120000);

  it("uses side faces and centers when they're visible", () => {
    // Harder conditions: hidden and misread stickers, and often two moves between readings.
    const run = (withSides: boolean) => {
      const r = rng(11);
      let ok = 0;
      const N = 6;
      for (let n = 0; n < N; n++) {
        const start = applyMoves(solved(), randomScramble(21, r));
        const tr = new MoveTracker(start);
        let s = applyMoves(start, ["x'"]);
        const sol = exampleSolve(s, 0).flatMap((st) => st.suggestion.moves);
        const observe = (st: typeof s, t: number) => {
          const face = (f: number) => {
            const c = Array.from(st.slice(f * 9, f * 9 + 9));
            for (let k = 0; k < 2; k++) c[Math.floor(r() * 9)] = -1;
            if (r() < 0.5) c[Math.floor(r() * 9)] = Math.floor(r() * 6); // glare: a wrong color
            return c;
          };
          // the camera sees the front, plus the top and right faces at an angle
          tr.observe(withSides ? { 2: face(2), 0: face(0), 1: face(1) } : face(2), t);
        };
        observe(s, 0);
        for (let i = 0; i < sol.length; i++) {
          s = applyMove(s, sol[i]);
          if (r() < 0.4 && i + 1 < sol.length) { i++; s = applyMove(s, sol[i]); }
          observe(s, i * 200);
        }
        const res = tr.finish(9999);
        if (res.solved && isSolved(applyMoves(start, res.moves.map((m) => m.move)))) ok++;
      }
      return ok;
    };
    const front = run(false), sides = run(true);
    console.log(`front only: ${front}/6 recovered; with sides: ${sides}/6`);
    expect(sides).toBeGreaterThanOrEqual(5);
    expect(sides).toBeGreaterThanOrEqual(front);
  }, 300000);
});

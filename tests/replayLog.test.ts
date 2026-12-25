// Replays a solve's tracking data (Review › Download tracking data) through the tracker, so a
// solve it got wrong can be studied and the tracker tuned without the camera.
//   LOG=~/Downloads/solve-....json npm run replay
//   LOG=... MOVES="R U R' ..." npm run replay     (what you actually did, to see where it went wrong)
import { readFileSync } from "node:fs";
import { describe, it } from "vitest";
import { applyMoves, isSolved, parseAlg, stateKey } from "../src/cube/model";
import { LAYERS } from "../src/vision/motion";
import { SolveLog, SolveTracking } from "../src/vision/solveTracking";
import { MoveTracker } from "../src/vision/tracker";

const LOG = process.env.LOG;
(LOG ? describe : describe.skip)(`replay ${LOG}`, () => {
  it("tracks", () => {
    const log: SolveLog = JSON.parse(readFileSync(LOG!, "utf8"));
    const start = Uint8Array.from(log.start);
    MoveTracker.relocalizeDepth = Number(process.env.DEPTH ?? 4);
    const up = process.env.UP ? Number(process.env.UP) : log.up;
    const st = new SolveTracking(start, log.means, { up });
    for (const { t, input } of log.frames) {
      st.frame(input, t);
      for (const ev of st.events.splice(0)) {
        const top = LAYERS.map((b, l) => [b, ev.p[l]] as const).sort((a, b) => b[1] - a[1]).slice(0, 3);
        console.log(`${(ev.t0 / 1000).toFixed(2)}–${(ev.t1 / 1000).toFixed(2)}s  ${top.map(([b, p]) => `${b} ${(p * 100).toFixed(0)}%`).join(", ")}  (no turn ${(ev.pNone * 100).toFixed(0)}%)`);
      }
    }
    const res = st.finish(log.ms ?? log.frames[log.frames.length - 1]?.t ?? 0);
    const seen = log.frames.filter((f) => f.input.front).length;
    console.log(`${log.frames.length} frames, cube found in ${seen}`);
    console.log(`live:    ${(log.moves ?? []).map((m) => m.move).join(" ")}`);
    console.log(`replay:  ${res.moves.map((m) => m.move).join(" ")}  (${res.solved ? "solved" : "not solved"})`);
    if (process.env.MOVES) {
      const truth = parseAlg(process.env.MOVES);
      const keys = new Set<string>();
      let s = start;
      for (const m of truth) keys.add(stateKey((s = applyMoves(s, [m]))));
      let k = start, last = -1;
      res.moves.forEach((m, i) => { k = applyMoves(k, [m.move]); if (keys.has(stateKey(k))) last = i; });
      console.log(`actual:  ${truth.join(" ")}  (${isSolved(s) ? "solves it" : "doesn't solve it"}); tracked right through move ${last + 1}`);
    }
  });
});

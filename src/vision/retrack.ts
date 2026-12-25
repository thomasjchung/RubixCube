// After the solve: track it again from what the camera saw (the solve log), this time with the
// deeper search for unseen turns that live tracking can't afford on every frame. These are the
// settings the benchmarks (tests/renderBench.test.ts, tests/benchmark.test.ts) measure.

import type { TimedMove } from "../cube/analysis";
import type { SolveLog } from "./solveTracking";
import { SolveTracking } from "./solveTracking";
import { MoveTracker } from "./tracker";

export interface Retracked {
  moves: TimedMove[];
  solved: boolean;
}

export function retrack(log: SolveLog): Retracked {
  const depth = MoveTracker.relocalizeDepth, hyps = MoveTracker.maxHyps;
  MoveTracker.relocalizeDepth = 4;
  MoveTracker.maxHyps = 40;
  try {
    const st = new SolveTracking(Uint8Array.from(log.start), log.means, { up: log.up, mirror: log.facing ?? true });
    for (const f of log.frames) st.frame(f.input, f.t);
    return st.finish(log.ms ?? log.frames[log.frames.length - 1]?.t ?? 0);
  } finally {
    MoveTracker.relocalizeDepth = depth;
    MoveTracker.maxHyps = hyps;
  }
}

/** Run retrack in a worker so the page stays responsive. */
export function retrackInWorker(log: SolveLog): Promise<Retracked> {
  return new Promise((resolve, reject) => {
    const w = new Worker(new URL("./retrack.worker.ts", import.meta.url), { type: "module" });
    w.onmessage = (e: MessageEvent<Retracked>) => {
      resolve(e.data);
      w.terminate();
    };
    w.onerror = (e) => {
      reject(new Error(e.message));
      w.terminate();
    };
    w.postMessage(log);
  });
}

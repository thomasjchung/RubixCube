import { retrack } from "./retrack";
import type { SolveLog } from "./solveTracking";

self.onmessage = (e: MessageEvent<SolveLog>) => {
  self.postMessage(retrack(e.data));
};

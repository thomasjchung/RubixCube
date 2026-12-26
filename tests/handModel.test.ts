import { existsSync, readFileSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { handFeatures, handTurnProbs, HandFrame, sortHands } from "../src/vision/handModel";

const PARITY = "/tmp/rc-4defb/parity.json";
(existsSync(PARITY) ? describe : describe.skip)("hand model", () => {
  it("computes the same features and probabilities as the training script", () => {
    const p = JSON.parse(readFileSync(PARITY, "utf8"));
    const log = JSON.parse(readFileSync(p.file, "utf8"));
    const frames: HandFrame[] = log.frames.map((f: any) => ({ t: f.t, ...sortHands(f.input.hands, f.input.front ? f.input.front.centers[4].x : 0.5) }));
    const x = handFeatures(frames, p.t - 200, p.t + 200);
    expect(x.length).toBe(p.feats.length);
    const maxDiff = Math.max(...x.map((v, i) => Math.abs(v - p.feats[i])));
    expect(maxDiff).toBeLessThan(1e-6);
    const probs = [...handTurnProbs(frames, p.t).values()];
    const pd = Math.max(...probs.map((v, i) => Math.abs(v - p.probs[i])));
    expect(pd).toBeLessThan(1e-3);
  });
});

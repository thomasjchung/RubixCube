import { describe, expect, it } from "vitest";
import { writeFileSync } from "node:fs";
import { PNG } from "pngjs";
import { applyMoves, parseAlg, solved } from "../src/cube/model";
import { finishedTurnMatches, KNOWN_MOVES, render } from "./render/cubeRender";

describe("test renderer", () => {
  it("animates every move into the model's result", () => {
    const s = applyMoves(solved(), parseAlg("R U F' D2 L B'"));
    const cam = { lat: 28, lon: 30 };
    for (const b of KNOWN_MOVES) for (const mv of [b, b + "'", b + "2"]) expect(finishedTurnMatches(s, mv, cam), mv).toBe(true);
    if (process.env.OUT) {
      const img = render(s, cam, { glare: 0.3, fingers: [{ x: 0.35, y: 0.6, rx: 0.05, ry: 0.15, rot: 0.4 }] }, "R", 0.4);
      const png = new PNG({ width: img.width, height: img.height });
      png.data.set(img.data);
      writeFileSync(process.env.OUT, PNG.sync.write(png));
    }
  });
});

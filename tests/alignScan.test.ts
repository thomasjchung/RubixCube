import { describe, expect, it } from "vitest";
import { applyMoves, solved } from "../src/cube/model";
import { bestFaceTurns, rotateFace, turnFaces } from "../src/vision/alignScan";

describe("alignScan", () => {
  it("quarter turn is clockwise and has order 4", () => {
    const f = [0, 1, 2, 3, 4, 5, 6, 7, 8];
    expect(rotateFace(f, 1)).toEqual([6, 3, 0, 7, 4, 1, 8, 5, 2]);
    expect(rotateFace(f, 4)).toEqual(f);
    expect(rotateFace(rotateFace(f, 1), 3)).toEqual(f);
  });

  it("undoes faces scanned in the wrong orientation", () => {
    const expected = applyMoves(solved(), "R U F' L2 D B' R2 U' F D2 L B2");
    const scannedTurns = [1, 0, 2, 3, 0, 1];
    // Scanning a face turned t quarter turns clockwise is undone by turning it back 4 - t.
    const scanned = Uint8Array.from(turnFaces(expected, scannedTurns));
    const turns = bestFaceTurns(scanned, expected);
    expect(turns).toEqual(scannedTurns.map((t) => (4 - t) % 4));
    expect(Uint8Array.from(turnFaces(scanned, turns))).toEqual(expected);
  });

  it("keeps faces as scanned when nothing fits better", () => {
    const s = solved();
    expect(bestFaceTurns(s, s)).toEqual([0, 0, 0, 0, 0, 0]);
  });
});

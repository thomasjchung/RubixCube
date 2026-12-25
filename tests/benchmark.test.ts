// Scores the camera tracker on real solve videos with published reconstructions (tests/videos.json).
//   BENCH=1 npm run bench                 (every clip)
//   BENCH=feliks-4.22 npm run bench       (one clip)
// See tests/videoBench.ts for where videos and detection caches live.
import { rmSync } from "node:fs";
import { describe, expect, it } from "vitest";
import { applyMoves, parseAlg, solved } from "../src/cube/model";
import { autoScramble, calibrate, CLIPS, detect, scanLike, score, Score } from "./videoBench";

const BENCH = process.env.BENCH;
(BENCH ? describe : describe.skip)("tracker on real solve videos", () => {
  const clips = CLIPS.filter((c) => BENCH === "1" || c.name === BENCH);
  it("scores each clip", async () => {
    const rows: Score[] = [];
    for (const clip of clips) {
      const { det, frameDir } = await detect(clip);
      if (clip.scramble === "AUTO") clip.scramble = autoScramble(det, clip.moves);
      const means = process.env.CAL === "start" ? calibrate(det, applyMoves(solved(), parseAlg(clip.scramble))) : scanLike(det, clip);
      const r = score(clip, det, means, !!process.env.EVENTS);
      rows.push(r);
      console.log(`${clip.name}: right through turn ${r.right} of ${r.turns}, ${(r.visited * 100).toFixed(0)}% of states visited${r.solved ? ", solved" : ""}; cube found in ${r.seen}/${r.frames} frames; ${r.events} turns seen\n  actual:  ${clip.moves}\n  tracked: ${r.tracked}`);
      if (frameDir) rmSync(frameDir, { recursive: true });
    }
    const total = rows.reduce((a, r) => a + r.right, 0), all = rows.reduce((a, r) => a + r.turns, 0);
    const vis = rows.reduce((a, r) => a + r.visited, 0) / rows.length;
    console.log(`TOTAL: ${total}/${all} turns followed before the first slip (${((total / all) * 100).toFixed(0)}%); ${(vis * 100).toFixed(0)}% of states visited; ${rows.filter((r) => r.solved).length}/${rows.length} ended solved`);
    expect(rows.length).toBe(clips.length);
  }, 3_600_000);
});

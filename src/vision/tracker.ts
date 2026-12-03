// Camera move tracker (experimental).
//
// The camera only sees the faces pointed at it, so moves can't be read directly. Instead we keep
// a set of hypotheses (cube state + the moves that led there) and, every time the visible faces
// settle on a new reading, extend each hypothesis by 0–2 moves (sometimes 3) and keep the ones
// whose predicted faces best match what the camera sees. Moves that are invisible at the
// time (e.g. B) get "discovered" later when their effect shows up on a visible face.
//
// Centers never move relative to each other, so a visible center pins down how the cube is held:
// a center that doesn't match costs much more than an ordinary sticker.

import { applyMove, isSolved, MOVE_PERMS, ORIENTATIONS, State, stateKey, applyMoves, simplify } from "../cube/model";
import type { TimedMove } from "../cube/analysis";

const BASES = ["U", "R", "F", "D", "L", "B", "r", "l", "u", "d", "f", "b", "M", "E", "S", "x", "y", "z"];
const MOVES = BASES.flatMap((b) => [b, b + "'", b + "2"]);
const CHEAP_MOVES = MOVES.filter((m) => "URFDLBxyz".includes(m[0]));
const MOVE_COST = (m: string) => ("xyz".includes(m[0]) ? 1.1 : "MES".includes(m[0]) ? 1.6 : m[0] === m[0].toLowerCase() ? 1.4 : 1);
const MISMATCH_COST = 2.5; // a front-face sticker that doesn't match
const SIDE_MISMATCH_COST = 1.5; // side faces are seen at an angle and read less reliably
const CENTER_MISMATCH_COST = 6;
const MAX_HYPS = 40;

/**
 * What the camera sees: 9 colors (-1 = unknown) per visible face, keyed by the face's position
 * relative to the camera (U R F D L B = 0..5; F faces the camera). A plain array is the front face.
 */
export type View = number[] | Partial<Record<number, number[]>>;

interface Seq {
  moves: string[];
  cost: number;
  /** composite permutation: newState[i] = old[src[i]] */
  src: Uint8Array;
}

// Precompute 0-, 1- and 2-move sequences as single permutations.
const SEQS: Seq[] = (() => {
  const id = Uint8Array.from({ length: 54 }, (_, i) => i);
  const out: Seq[] = [{ moves: [], cost: 0, src: id }];
  for (const a of MOVES) {
    const pa = MOVE_PERMS.get(a)!.src;
    out.push({ moves: [a], cost: MOVE_COST(a), src: Uint8Array.from(pa) });
    for (const b of MOVES) {
      if (a[0] === b[0]) continue;
      const pb = MOVE_PERMS.get(b)!.src;
      out.push({ moves: [a, b], cost: MOVE_COST(a) + MOVE_COST(b), src: Uint8Array.from(id, (i) => pa[pb[i]]) });
    }
  }
  return out;
})();

interface Hyp {
  state: State;
  moves: TimedMove[];
  cost: number;
}

export class MoveTracker {
  private hyps: Hyp[];
  private lastObs = "";

  constructor(start: State) {
    // The solver can pick the cube up in any orientation.
    this.hyps = ORIENTATIONS.map((rot) => ({
      state: applyMoves(start, rot),
      moves: rot.map((move) => ({ move, t: 0 })),
      cost: rot.length * 0.01,
    }));
  }

  /** Feed a stable reading of the visible faces. */
  observe(view: View, t: number): void {
    const faces: [number, number[]][] = Array.isArray(view)
      ? [[2, view]]
      : Object.entries(view).flatMap(([f, c]) => (c ? [[Number(f), c] as [number, number[]]] : []));
    const front = faces.find(([f]) => f === 2)?.[1];
    if (!front || front.filter((c) => c >= 0).length < 6) return;
    const key = JSON.stringify(faces);
    if (key === this.lastObs) return;
    this.lastObs = key;

    // Observed stickers as flat lists: position, color, cost of a mismatch.
    const pos: number[] = [], col: number[] = [], wt: number[] = [];
    for (const [f, colors] of faces)
      colors.forEach((c, k) => {
        if (c < 0) return;
        pos.push(f * 9 + k);
        col.push(c);
        wt.push(k === 4 ? CENTER_MISMATCH_COST : f === 2 ? MISMATCH_COST : SIDE_MISMATCH_COST);
      });
    const mismatch = (s: State, src: Uint8Array) => {
      let m = 0;
      for (let n = 0; n < pos.length; n++) if (s[src[pos[n]]] !== col[n]) m += wt[n];
      return m;
    };

    type Cand = { hyp: Hyp; seq: string[]; cost: number; mis: number };
    let cands: Cand[] = [];
    // Keep everything within a margin of the best explanation found so far.
    let floor = Infinity;
    for (const h of this.hyps)
      for (const sq of SEQS) {
        const base = h.cost + sq.cost;
        if (base > floor + 14) continue;
        const mis = mismatch(h.state, sq.src);
        const cost = base + mis;
        if (cost > floor + 14) continue;
        floor = Math.min(floor, cost);
        cands.push({ hyp: h, seq: sq.moves, cost, mis });
      }
    cands = cands.filter((c) => c.cost <= floor + 14);
    if (!cands.length) return;
    cands.sort((a, b) => a.cost - b.cost);

    // If nothing within two moves explains the reading well, try three (face turns and rotations only).
    if (cands[0].mis > MISMATCH_COST) {
      for (const h of this.hyps.slice(0, 5))
        for (const a of CHEAP_MOVES) {
          const s1 = applyMove(h.state, a);
          for (const b of CHEAP_MOVES) {
            if (a[0] === b[0]) continue;
            const s2 = applyMove(s1, b);
            for (const c of CHEAP_MOVES) {
              if (b[0] === c[0]) continue;
              const mis = mismatch(s2, MOVE_PERMS.get(c)!.src);
              const cost = h.cost + MOVE_COST(a) + MOVE_COST(b) + MOVE_COST(c) + mis;
              if (cost < cands[cands.length - 1].cost) cands.push({ hyp: h, seq: [a, b, c], cost, mis });
            }
          }
        }
      cands.sort((p, q) => p.cost - q.cost);
    }

    const next: Hyp[] = [];
    const seen = new Set<string>();
    for (const c of cands) {
      if (next.length >= MAX_HYPS) break;
      const state = applyMoves(c.hyp.state, c.seq);
      const k = stateKey(state);
      if (seen.has(k)) continue;
      seen.add(k);
      next.push({ state, moves: [...c.hyp.moves, ...c.seq.map((move) => ({ move, t }))], cost: c.cost });
    }
    // Keep costs bounded so they stay comparable.
    const base = next[0].cost;
    for (const h of next) h.cost -= base;
    cands = [];
    this.hyps = next;
  }

  best(): Hyp {
    return this.hyps[0];
  }

  /** Live notation of the best hypothesis, merging same-layer turns. */
  liveNotation(): string[] {
    return simplify(this.best().moves.map((m) => m.move));
  }

  /**
   * Finish the solve: prefer a hypothesis that is solved (or solved after one more move) if it's
   * not much less likely than the best one.
   */
  finish(t: number): { moves: TimedMove[]; solved: boolean } {
    const slack = 8;
    for (const h of this.hyps) {
      if (h.cost - this.hyps[0].cost > slack) break;
      if (isSolved(h.state)) return { moves: h.moves, solved: true };
      for (const m of CHEAP_MOVES)
        if (isSolved(applyMove(h.state, m))) return { moves: [...h.moves, { move: m, t }], solved: true };
    }
    return { moves: this.hyps[0].moves, solved: isSolved(this.hyps[0].state) };
  }
}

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

import { applyMove, isSolved, moveAxis, MOVE_PERMS, ORIENTATIONS, State, stateKey, applyMoves, simplify } from "../cube/model";
import type { TimedMove } from "../cube/analysis";
import { LAYERS, type TurnEvent } from "./motion";

const BASES = ["U", "R", "F", "D", "L", "B", "r", "l", "u", "d", "f", "b", "M", "E", "S", "x", "y", "z"];
const MOVES = BASES.flatMap((b) => [b, b + "'", b + "2"]);
const CHEAP_MOVES = MOVES.filter((m) => "URFDLBxyz".includes(m[0]));
const MOVE_COST = (m: string) => ("xyz".includes(m[0]) ? 1.1 : "MES".includes(m[0]) ? 1.6 : m[0] === m[0].toLowerCase() ? 1.4 : 1);
const MISMATCH_COST = 2.5; // a front-face sticker that doesn't match
const SIDE_MISMATCH_COST = 1.5; // side faces are seen at an angle and read less reliably
const CENTER_MISMATCH_COST = 6;
const MAX_HYPS = 40;
/** hypotheses kept between readings, while turns are only seen as motion */
const MAX_PENDING = 600;
/** hypotheses extended by two unseen moves at a reading (the rest by at most one) */
const DEEP_HYPS = 40;
// Motion evidence: a turn the motion detector saw costs less than one invented to explain a
// reading, and ignoring a burst (it was a hand, not a turn) costs a little.
const GUIDED_WEIGHT = 0.7;
const SKIP_COST = 1.2;
/** beam for replaying the motion since the last good reading, when lost */
const WIDE_BEAM = 4000;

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
const SHORT_SEQS = SEQS.filter((s) => s.moves.length <= 1);

function faceList(view: View): [number, number[]][] {
  return Array.isArray(view)
    ? [[2, view]]
    : Object.entries(view).flatMap(([f, c]) => (c ? [[Number(f), c] as [number, number[]]] : []));
}

/** Observed stickers as flat lists: position, color, cost of a mismatch. */
function flatten(view: View) {
  const pos: number[] = [], col: number[] = [], wt: number[] = [];
  for (const [f, colors] of faceList(view))
    colors.forEach((c, k) => {
      if (c < 0) return;
      pos.push(f * 9 + k);
      col.push(c);
      wt.push(k === 4 ? CENTER_MISMATCH_COST : f === 2 ? MISMATCH_COST : SIDE_MISMATCH_COST);
    });
  return { pos, col, wt };
}

interface Hyp {
  state: State;
  moves: TimedMove[];
  cost: number;
}

export class MoveTracker {
  private hyps: Hyp[];
  private lastObs = "";
  /** hypotheses after the last reading that fit well, and what happened since */
  private anchor: Hyp[] | null = null;
  private log: ({ ev: TurnEvent } | { view: View; weight: number })[] = [];

  constructor(start: State) {
    // The solver can pick the cube up in any orientation.
    this.hyps = ORIENTATIONS.map((rot) => ({
      state: applyMoves(start, rot),
      moves: rot.map((move) => ({ move, t: 0 })),
      cost: rot.length * 0.01,
    }));
  }

  /**
   * A burst of motion finished: extend every hypothesis by a turn of each layer the motion could
   * be (or by nothing). The next reading decides which, so several turns between readings can be
   * followed as long as each one moved.
   */
  motion(ev: TurnEvent): void {
    this.log.push({ ev });
    this.hyps = this.extend(this.hyps, ev, MAX_PENDING);
    // A new reading after motion must be compared again, even if it looks like the last one.
    this.lastObs = "";
  }

  private extend(hyps: Hyp[], ev: TurnEvent, beam: number): Hyp[] {
    const opts: { moves: string[]; cost: number }[] = [{ moves: [], cost: SKIP_COST - GUIDED_WEIGHT * Math.log(Math.max(ev.pNone, 0.02)) * 0.5 }];
    const ranked = LAYERS.map((b, l) => [b, ev.p[l]] as const).sort((a, b) => b[1] - a[1]);
    // The likeliest layers, plus every layer on the most likely one's axis (a U turn blurred by
    // a finger can look like y), each at least a little likely.
    const axis = moveAxis(ranked[0][0][0]);
    const picks = ranked.filter(([b, p], i) => (i < 5 && p >= 0.005) || moveAxis(b[0]) === axis).map(([b, p]) => [b, Math.max(p, 0.004)] as const);
    for (const [b, p] of picks) {
      const c = -GUIDED_WEIGHT * Math.log(p);
      const amounts = (x: string) => [x, x + "'", x + "2"];
      if (b.length === 2)
        for (const m1 of amounts(b[0])) for (const m2 of amounts(b[1])) opts.push({ moves: [m1, m2], cost: 1.1 + c });
      else for (const mv of amounts(b)) opts.push({ moves: [mv], cost: 0.3 + MOVE_COST(mv) * 0.4 + c + (mv.endsWith("2") ? 0.15 : 0) });
    }
    const next: Hyp[] = [];
    for (const h of hyps)
      for (const o of opts) {
        next.push({
          state: o.moves.length ? applyMoves(h.state, o.moves) : h.state,
          moves: o.moves.length ? [...h.moves, ...o.moves.map((move) => ({ move, t: ev.t1, t0: ev.t0 }))] : h.moves,
          cost: h.cost + o.cost,
        });
      }
    next.sort((a, b) => a.cost - b.cost);
    const seen = new Set<string>();
    const out: Hyp[] = [];
    for (const h of next) {
      if (out.length >= beam) break;
      const k = stateKey(h.state);
      if (seen.has(k)) continue;
      seen.add(k);
      out.push(h);
    }
    return out;
  }

  /**
   * Re-rank hypotheses by a partial reading taken mid-motion (stickers the current turn isn't
   * moving), without adding moves: between two quick turns this tells R from R' from R2.
   */
  check(view: View, weight = 0.6): void {
    this.log.push({ view, weight });
    this.rerank(this.hyps, view, weight);
  }

  private rerank(hyps: Hyp[], view: View, weight: number) {
    const { pos, col, wt } = flatten(view);
    if (pos.length < 4) return;
    for (const h of hyps) {
      let m = 0;
      for (let n = 0; n < pos.length; n++) if (h.state[pos[n]] !== col[n]) m += wt[n];
      h.cost += weight * m;
    }
    hyps.sort((a, b) => a.cost - b.cost);
    const base = hyps[0].cost;
    for (const h of hyps) h.cost -= base;
  }

  /**
   * Feed a stable reading of the visible faces. `freePenalty` is added per move that no burst of
   * motion accounts for: when the motion detector was watching, a reading that changed without
   * motion is more likely a misread than a turn.
   */
  observe(view: View, t: number, freePenalty = 0): void {
    const faces = faceList(view);
    const front = faces.find(([f]) => f === 2)?.[1];
    if (!front || front.filter((c) => c >= 0).length < 6) return;
    const key = JSON.stringify(faces);
    if (key === this.lastObs) return;
    this.lastObs = key;

    const res = this.explain(this.hyps, view, t, freePenalty);
    if (!res) return;
    // Lost (nothing explains the reading): replay the motion since the last reading that fit
    // well with a much wider beam, in case the right hypothesis was pruned along the way.
    if (res.mis > 2 * MISMATCH_COST && this.anchor && this.log.length && this.log.length <= 30) {
      let hyps = this.anchor.map((h) => ({ ...h }));
      for (const op of this.log) {
        if ("ev" in op) hyps = this.extend(hyps, op.ev, WIDE_BEAM);
        else this.rerank(hyps, op.view, op.weight);
      }
      const wide = this.explain(hyps, view, t, freePenalty, 400);
      if (wide && wide.mis < res.mis - 1) Object.assign(res, wide);
    }
    this.hyps = res.next;
    if (res.mis <= MISMATCH_COST || this.log.length > 30) {
      this.anchor = res.next.map((h) => ({ ...h }));
      this.log = [];
    }
  }

  /** Best hypotheses after a reading, each extended by the moves that best explain it. */
  private explain(hyps: Hyp[], view: View, t: number, freePenalty: number, deep = DEEP_HYPS): { next: Hyp[]; mis: number } | null {
    const { pos, col, wt } = flatten(view);
    const mismatch = (s: State, src: Uint8Array) => {
      let m = 0;
      for (let n = 0; n < pos.length; n++) if (s[src[pos[n]]] !== col[n]) m += wt[n];
      return m;
    };

    type Cand = { hyp: Hyp; seq: string[]; cost: number; mis: number };
    let cands: Cand[] = [];
    // Keep everything within a margin of the best explanation found so far.
    let floor = Infinity;
    hyps.forEach((h, hi) => {
      for (const sq of hi < deep ? SEQS : SHORT_SEQS) {
        const base = h.cost + sq.cost + freePenalty * sq.moves.length;
        if (base > floor + 14) continue;
        const mis = mismatch(h.state, sq.src);
        const cost = base + mis;
        if (cost > floor + 14) continue;
        floor = Math.min(floor, cost);
        cands.push({ hyp: h, seq: sq.moves, cost, mis });
      }
    });
    cands = cands.filter((c) => c.cost <= floor + 14);
    if (!cands.length) return null;
    cands.sort((a, b) => a.cost - b.cost);

    // If nothing within two moves explains the reading well, try three (face turns and rotations only).
    if (cands[0].mis > MISMATCH_COST) {
      for (const h of hyps.slice(0, cands[0].mis > 3 * MISMATCH_COST ? 10 : 5))
        for (const a of CHEAP_MOVES) {
          const s1 = applyMove(h.state, a);
          for (const b of CHEAP_MOVES) {
            if (a[0] === b[0]) continue;
            const s2 = applyMove(s1, b);
            for (const c of CHEAP_MOVES) {
              if (b[0] === c[0]) continue;
              const mis = mismatch(s2, MOVE_PERMS.get(c)!.src);
              const cost = h.cost + MOVE_COST(a) + MOVE_COST(b) + MOVE_COST(c) + 3 * freePenalty + mis;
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
    const mis = cands[0].mis;
    const base = next[0].cost;
    for (const h of next) h.cost -= base;
    return { next, mis };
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

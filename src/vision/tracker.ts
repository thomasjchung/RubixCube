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

import { applyMove, isSolved, mirrorY2, moveAxis, MOVE_PERMS, ORIENTATIONS, State, stateKey, applyMoves, simplify } from "../cube/model";
import type { TimedMove } from "../cube/analysis";
import { LAYERS, type TurnEvent } from "./motion";
import { PRIOR, PRIOR_VOCAB } from "../cube/movePrior";

const PRIOR_INDEX = new Map(PRIOR_VOCAB.map((m, i) => [m, i]));
// Relative to each context's likeliest next turn, so the prior only ever adds cost: it ranks
// alternatives without making any turn cheaper to invent than it was.
const PRIOR_REL = PRIOR.map((row) => {
  const lo = Math.min(...row);
  return row.map((c) => Math.min(4, c - lo));
});

const BASES = ["U", "R", "F", "D", "L", "B", "r", "l", "u", "d", "f", "b", "M", "E", "S", "x", "y", "z"];
const MOVES = BASES.flatMap((b) => [b, b + "'", b + "2"]);
const CHEAP_MOVES = MOVES.filter((m) => "URFDLBxyz".includes(m[0]));
const MOVE_COST = (m: string) => ("xyz".includes(m[0]) ? 1.1 : "MES".includes(m[0]) ? 1.6 : m[0] === m[0].toLowerCase() ? 1.4 : 1);
const MISMATCH_COST = 2.5; // a front-face sticker that doesn't match
const SIDE_MISMATCH_COST = 1.5; // side faces are seen at an angle and read less reliably
const CENTER_MISMATCH_COST = 6;
const MAX_HYPS = 40;
/**
 * Most a single reading can cost a hypothesis. A misdetected face (the grid slid onto the wrong
 * stickers for a frame or two) mismatches everywhere; without a cap, the right hypothesis would
 * lose to whatever invented moves happen to explain the bad reading, and never catch up.
 */
const OUTLIER_CAP = 5;
/** hypotheses kept between readings, while turns are only seen as motion */
const MAX_PENDING = 600;
/** hypotheses extended by two unseen moves at a reading (the rest by at most one) */
const DEEP_HYPS = 40;
// Motion evidence: a turn the motion detector saw costs less than one invented to explain a
// reading, and ignoring a burst (it was a hand, not a turn) costs a little.
const GUIDED_WEIGHT = 0.7;
const SKIP_COST = 0.8;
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

/**
 * The same reading as if the front's grid had slid one row or column onto a neighbouring face
 * (a camera a little above the cube sees the top face's front row right above the front, and a
 * fit can take it for the front's top row). Each is the front's stickers mapped to where they
 * would really be; other faces are kept.
 */
const SLIDES: ((r: number, c: number) => number)[] = [
  (r, c) => (r === 0 ? 6 + c : 18 + (r - 1) * 3 + c), // slid up: top row is the top face's
  (r, c) => (r === 2 ? 27 + c : 18 + (r + 1) * 3 + c), // slid down: bottom row is the bottom face's
  (r, c) => (c === 2 ? 9 + r * 3 : 18 + r * 3 + c + 1), // slid right: right column is the right face's
  (r, c) => (c === 0 ? 36 + r * 3 + 2 : 18 + r * 3 + c - 1), // slid left: left column is the left face's
];
/** extra cost of reading a view as slid */
const SLIDE_COST = 1.5;

function slidViews(view: View) {
  const front = faceList(view).find(([f]) => f === 2)?.[1];
  if (!front) return [];
  const rest = flatten(Object.fromEntries(faceList(view).filter(([f]) => f !== 2)));
  return SLIDES.map((map) => {
    const pos = [...rest.pos], col = [...rest.col], wt = [...rest.wt];
    front.forEach((c, k) => {
      if (c < 0) return;
      pos.push(map(Math.floor(k / 3), k % 3));
      col.push(c);
      wt.push(MISMATCH_COST);
    });
    return { pos, col, wt };
  });
}

interface Hyp {
  state: State;
  moves: TimedMove[];
  cost: number;
}

const FACE_TURNS = ["U", "R", "F", "D", "L", "B"].flatMap((f) => [f, f + "'", f + "2"]);
const OPPOSITE: Record<string, string> = { U: "D", D: "U", R: "L", L: "R", F: "B", B: "F" };
/** Each hold as one permutation (applied after the turns), with the rotation that makes it. */
const HOLDS = ORIENTATIONS.map((rot) => ({ rot, src: applyMoves(Uint8Array.from({ length: 54 }, (_, i) => i), rot) }));

/**
 * Depth-first search over up to `depth` face turns from each of `hyps`, comparing the reading
 * under every hold. Returns the best explanations that beat `bound` (mismatch).
 */
function relocalize(hyps: Hyp[], pos: number[], col: number[], wt: number[], depth: number, bound: number, holds = HOLDS) {
  const out: { hyp: Hyp; seq: string[]; mis: number }[] = [];
  const idx = holds.map((h) => pos.map((p) => h.src[p]));
  const levels = Array.from({ length: depth + 1 }, () => new Uint8Array(54));
  const path: string[] = [];
  let worst = bound - 0.01;
  const keep = 12;
  const visit = (hyp: Hyp, s: Uint8Array, d: number) => {
    if (d > 0) {
      for (let o = 0; o < idx.length; o++) {
        const ix = idx[o];
        let m = 0;
        for (let n = 0; n < ix.length && m <= worst; n++) if (s[ix[n]] !== col[n]) m += wt[n];
        if (m > worst) continue;
        out.push({ hyp, seq: [...path, ...holds[o].rot], mis: m });
        if (out.length > keep * 4) {
          out.sort((a, b) => a.mis + a.seq.length - (b.mis + b.seq.length));
          out.length = keep;
          worst = Math.min(worst, out[out.length - 1].mis);
        }
      }
    }
    if (d === depth) return;
    const last = path[path.length - 1]?.[0];
    const next = levels[d + 1];
    for (const mv of FACE_TURNS) {
      const f = mv[0];
      if (f === last) continue;
      // opposite faces commute: only try them in one order
      if (last && OPPOSITE[f] === last && "URF".includes(f)) continue;
      const src = MOVE_PERMS.get(mv)!.src;
      for (let i = 0; i < 54; i++) next[i] = s[src[i]];
      path.push(mv);
      visit(hyp, next, d + 1);
      path.pop();
    }
  };
  for (const h of hyps) {
    levels[0].set(h.state);
    visit(h, levels[0], 0);
  }
  out.sort((a, b) => a.mis + a.seq.length - (b.mis + b.seq.length));
  return out.slice(0, keep);
}

export class MoveTracker {
  /** how many unseen turns the search tries when lost (5 is fine offline, slow live) */
  static relocalizeDepth = 3;
  /**
   * Hypotheses kept after each reading. Live, 40 keeps up with the camera; analysing a recording
   * afterwards can keep far more, so a turn that was invisible at the time (a B turn seen only from
   * the front) survives as an alternative until a later reading shows which happened.
   */
  static maxHyps = MAX_HYPS;
  /** known stickers a reading needs on its main face */
  static minKnown = 5;
  /** most one reading can cost (see OUTLIER_CAP) */
  static outlierCap = OUTLIER_CAP;

  private hyps: Hyp[];
  private lastObs = "";
  /** hypotheses after the last reading that fit well, and what happened since */
  private anchor: Hyp[] | null = null;
  private log: ({ ev: TurnEvent } | { view: View; weight: number })[] = [];

  /** whether a reading may be one whose grid slid a row or column (see SLIDES) */
  static slides = true;
  /** how much the hands' reading of a turn counts (see handModel.ts); 0 turns it off */
  static handWeight = 0.6;
  /** how likely a turn is after the one before, in CFOP solves (see movePrior.ts); 0 turns it off */
  static priorWeight = 0;
  /** turns are named from the camera's side, which is the solver's mirrored by a y2 when the camera faces them */
  private mirror: boolean;

  /** Prior cost of doing `moves` after hypothesis `h`'s history. */
  private seqPrior(h: Hyp, moves: string[]): number {
    const w = MoveTracker.priorWeight;
    if (!w || !moves.length) return 0;
    let last = h.moves.length ? h.moves[h.moves.length - 1] : null;
    let prev = last && last.t ? this.priorIndex(last.move) : 0;
    let c = 0;
    for (const m of moves) {
      const k = this.priorIndex(m);
      if (k > 0 && prev >= 0) c += PRIOR_REL[prev][k - 1];
      prev = k;
    }
    return w * c;
  }

  /** Index into PRIOR's rows (0 = start; -1 unknown). */
  private priorIndex(m: string): number {
    const k = PRIOR_INDEX.get(this.mirror ? mirrorY2(m) : m);
    return k === undefined ? -1 : k + 1;
  }

  /** the cube is never turned over: no x or z rotations (see constructor) */
  private upright: boolean;
  private seqs = SEQS;
  private shortSeqs = SHORT_SEQS;
  private cheap = CHEAP_MOVES;
  private holds = HOLDS;

  /**
   * `up`: the color the solver keeps on top the whole solve (yellow, for white-on-the-bottom
   * CFOP). The cube then only ever turns about the vertical: y rotations, never x or z, which
   * rules out a whole class of wrong guesses (a top face read as the front looks like a flip).
   */
  constructor(start: State, opts: { up?: number; mirror?: boolean } = {}) {
    this.mirror = !!opts.mirror;
    this.upright = opts.up !== undefined;
    if (this.upright) {
      const ok = (m: string) => !"xz".includes(m[0]);
      this.seqs = SEQS.filter((q) => q.moves.every(ok));
      this.shortSeqs = SHORT_SEQS.filter((q) => q.moves.every(ok));
      this.cheap = CHEAP_MOVES.filter(ok);
      this.holds = HOLDS.filter((h) => h.rot.every((m) => m[0] === "y"));
    }
    // The solver can pick the cube up in any orientation (with `up` on top, if given).
    this.hyps = ORIENTATIONS.map((rot) => ({
      state: applyMoves(start, rot),
      moves: rot.map((move) => ({ move, t: 0 })),
      cost: rot.length * 0.01,
    })).filter((h) => opts.up === undefined || h.state[4] === opts.up);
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
    const opts: { moves: string[]; cost: number }[] = [{ moves: [], cost: SKIP_COST - 0.25 * Math.log(Math.max(ev.pNone, 0.05)) }];
    const ranked = LAYERS.map((b, l) => [b, ev.p[l]] as const).sort((a, b) => b[1] - a[1]);
    // The likeliest layers, plus every layer on the most likely one's axis (a U turn blurred by
    // a finger can look like y), each at least a little likely.
    const axis = moveAxis(ranked[0][0][0]);
    const picks = ranked.filter(([b, p], i) => (i < 5 && p >= 0.005) || moveAxis(b[0]) === axis).map(([b, p]) => [b, Math.max(p, 0.004)] as const);
    for (const [b, p] of picks) {
      if (this.upright && "xz".includes(b)) continue;
      const c = -GUIDED_WEIGHT * Math.log(p);
      const amounts = (x: string) => [x, x + "'", x + "2"];
      if (b.length === 2)
        for (const m1 of amounts(b[0])) for (const m2 of amounts(b[1])) opts.push({ moves: [m1, m2], cost: 1.1 + c });
      else for (const mv of amounts(b)) opts.push({ moves: [mv], cost: 0.3 + MOVE_COST(mv) * 0.4 + c + (mv.endsWith("2") ? 0.15 : 0) });
    }
    // The hands' reading of the turn: turns they find likely are tried even when the cube's
    // motion pattern didn't suggest that layer, and each option costs more the less the hands
    // agree with it.
    if (ev.hand && MoveTracker.handWeight) {
      const top = Math.max(...ev.hand.values());
      for (const [mv, p] of ev.hand) {
        if (p < 0.12 || opts.some((o) => o.moves.length === 1 && o.moves[0] === mv)) continue;
        if (this.upright && "xz".includes(mv[0])) continue;
        const l = LAYERS.indexOf(mv[0]);
        const pl = Math.max(l >= 0 ? ev.p[l] : 0, 0.01);
        opts.push({ moves: [mv], cost: 0.3 + MOVE_COST(mv) * 0.4 - GUIDED_WEIGHT * Math.log(pl) });
      }
      for (const o of opts)
        if (o.moves.length === 1) o.cost += MoveTracker.handWeight * (Math.log(top) - Math.log(Math.max(ev.hand.get(o.moves[0]) ?? 0.01, 0.01)));
    }
    const next: Hyp[] = [];
    for (const h of hyps)
      for (const o of opts) {
        next.push({
          state: o.moves.length ? applyMoves(h.state, o.moves) : h.state,
          moves: o.moves.length ? [...h.moves, ...o.moves.map((move) => ({ move, t: ev.t1, t0: ev.t0 }))] : h.moves,
          cost: h.cost + o.cost + this.seqPrior(h, o.moves),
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
    // the front, or the top face alone (seen from above, cube kept upright)
    const main = front ?? (this.upright ? faces.find(([f]) => f === 0)?.[1] : undefined);
    if (!main || main.filter((c) => c >= 0).length < MoveTracker.minKnown) return;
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
    // A reading of many stickers (front and sides) that disagrees is real evidence; a front-only
    // one that disagrees is as likely a grid that slid. Cap accordingly.
    const cap = Math.max(MoveTracker.outlierCap, 0.2 * wt.reduce((a, b) => a + b, 0));
    const slides = MoveTracker.slides ? slidViews(view) : [];
    const mismatch = (s: State, src: Uint8Array) => {
      let m = 0;
      for (let n = 0; n < pos.length; n++) if (s[src[pos[n]]] !== col[n]) m += wt[n];
      for (const v of slides) {
        let ms = SLIDE_COST;
        for (let n = 0; n < v.pos.length && ms < m; n++) if (s[src[v.pos[n]]] !== v.col[n]) ms += v.wt[n];
        if (ms < m) m = ms;
      }
      return m;
    };

    type Cand = { hyp: Hyp; seq: string[]; cost: number; mis: number };
    let cands: Cand[] = [];
    // Keep everything within a margin of the best explanation found so far.
    let floor = Infinity;
    hyps.forEach((h, hi) => {
      for (const sq of hi < deep ? this.seqs : this.shortSeqs) {
        const base = h.cost + sq.cost + freePenalty * sq.moves.length + this.seqPrior(h, sq.moves);
        if (base > floor + 14) continue;
        const mis = mismatch(h.state, sq.src);
        const cost = base + Math.min(mis, cap);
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
        for (const a of this.cheap) {
          const s1 = applyMove(h.state, a);
          for (const b of this.cheap) {
            if (a[0] === b[0]) continue;
            const s2 = applyMove(s1, b);
            for (const c of this.cheap) {
              if (b[0] === c[0]) continue;
              const mis = mismatch(s2, MOVE_PERMS.get(c)!.src);
              const cost = h.cost + MOVE_COST(a) + MOVE_COST(b) + MOVE_COST(c) + 3 * freePenalty + Math.min(mis, cap);
              if (cost < cands[cands.length - 1].cost) cands.push({ hyp: h, seq: [a, b, c], cost, mis });
            }
          }
        }
      cands.sort((p, q) => p.cost - q.cost);
    }

    // Still nothing fits: several turns went by unseen (a fast run of turns, the cube hidden
    // while being picked up). Search deeper from the best few guesses, allowing any change of hold.
    if (cands[0].mis > 2 * MISMATCH_COST && MoveTracker.relocalizeDepth > 3) {
      const found = relocalize(hyps.slice(0, 3), pos, col, wt, MoveTracker.relocalizeDepth, cands[0].mis, this.holds);
      for (const f of found) cands.push({ hyp: f.hyp, seq: f.seq, cost: f.hyp.cost + f.seq.length * (1 + freePenalty) + Math.min(f.mis, cap), mis: f.mis });
      cands.sort((p, q) => p.cost - q.cost);
    }

    const next: Hyp[] = [];
    const seen = new Set<string>();
    for (const c of cands) {
      if (next.length >= MoveTracker.maxHyps) break;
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

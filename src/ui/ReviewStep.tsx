import { useEffect, useMemo, useState } from "react";
import { analyzeSolve, LEVEL_NAMES, SolveReview, StageReview, TimedMove } from "../cube/analysis";
import type { Drill } from "../cube/drills";
import { applyMoves, COLOR_NAMES, parseAlg, rotationTo, simplify, State, stateKey } from "../cube/model";
import { alg, formatTime } from "./format";
import type { SolveResult } from "./TimerStep";
import { SolveReplay } from "./SolveReplay";
import { Twisty } from "./Twisty";

interface Props {
  start: State;
  setup: string[];
  result: SolveResult;
  drill?: Drill | null;
  onNext: () => void;
}

export function ReviewStep({ start, setup, result, drill, onNext }: Props) {
  const [moves, setMoves] = useState<TimedMove[]>(result.moves);
  const [text, setText] = useState(alg(simplify(result.moves.map((m) => m.move))));
  const [err, setErr] = useState<string | null>(null);
  const review = useMemo(() => analyzeSolve(start, moves, setup), [start, moves, setup]);

  const reanalyze = () => {
    try {
      const parsed = parseAlg(text);
      // Timestamps only survive if the moves are unchanged.
      const same = parsed.join(" ") === alg(simplify(result.moves.map((m) => m.move)));
      setMoves(same ? result.moves : parsed.map((move) => ({ move })));
      setErr(null);
    } catch (e) {
      setErr((e as Error).message);
    }
  };

  // A test drill: save what the camera saw for tuning, once.
  useEffect(() => {
    // (once per result: React runs effects twice in development)
    if (!drill || savedDrills.has(result)) return;
    savedDrills.add(result);
    const name = drill.name.toLowerCase().replace(/[^a-z0-9]+/g, "-");
    if (result.log) download(new Blob([JSON.stringify(result.log)], { type: "application/json" }), `drill-${name}-${stamp()}.json`);
    if (result.video) setTimeout(() => download(result.video!, `drill-${name}-${stamp()}.${result.video!.type.includes("mp4") ? "mp4" : "webm"}`), 800);
  }, [drill, result]);

  const tps = review.totalMoves / (result.ms / 1000);
  const tracked = moves.length > 0;

  return (
    <section className="panel">
      <p className="eyebrow">Step 4 · Review</p>
      {drill && <DrillScore drill={drill} start={start} moves={moves} />}
      <div className="summary">
        <Stat label="Time" value={formatTime(result.ms)} />
        <Stat label="Moves" value={tracked ? String(review.totalMoves) : "—"} />
        <Stat label="TPS" value={tracked ? tps.toFixed(2) : "—"} />
        <Stat label="Cross" value={COLOR_NAMES[review.crossColor]} />
        <Stat label="Example CFOP" value={`${review.exampleCount} moves`} />
      </div>

      {result.source === "camera" && !result.trackedSolved && tracked && (
        <p className="warn">
          The camera tracker lost the cube partway (it reached <b>{LEVEL_NAMES[review.reached]}</b>). Fix the
          reconstruction below and re-analyze to get a full review.
        </p>
      )}
      {!tracked && (
        <p className="warn">No moves were recorded. Type your solution below (like a cstimer reconstruction) to get a review, or study the example solve.</p>
      )}

      {tracked && (
        <>
          <h3>Replay</h3>
          <SolveReplay setup={setup} moves={moves} ms={result.ms} video={result.video} videoStart={result.videoStart} />
          {(result.video || result.log) && (
            <p className="muted small">
              {result.video && <button className="link" onClick={() => download(result.video!, `solve-${stamp()}.${result.video!.type.includes("mp4") ? "mp4" : "webm"}`)}>Download video</button>}
              {result.video && result.log && " · "}
              {result.log && (
                <button className="link" onClick={() => download(new Blob([JSON.stringify(result.log)], { type: "application/json" }), `solve-${stamp()}.json`)}>
                  Download tracking data
                </button>
              )}
              {" "}(to replay the tracker offline when it got a solve wrong)
            </p>
          )}
        </>
      )}

      <details className="recon" open={!tracked || (result.source === "camera" && !result.trackedSolved)}>
        <summary>Reconstruction ({review.totalMoves} moves) — edit & re-analyze</summary>
        <p className="muted small">Scramble: <span className="mono">{alg(setup)}</span></p>
        <textarea className="mono" rows={4} value={text} onChange={(e) => setText(e.target.value)} />
        {err && <p className="error">{err}</p>}
        <button onClick={reanalyze}>Re-analyze</button>
      </details>

      {review.stages.length > 0 && <h3>Your solve, stage by stage</h3>}
      {review.stages.map((s, i) => (
        <StageCard key={i} stage={s} mine />
      ))}

      {review.remaining.length > 0 && tracked && (
        <>
          <h3>How to finish from where tracking stopped</h3>
          {review.remaining.map((s, i) => (
            <StageCard key={i} stage={s} />
          ))}
        </>
      )}

      <ExampleSolve review={review} />

      <div className="row center">
        <button className="primary" onClick={onNext}>Next scramble</button>
      </div>
    </section>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="stat">
      <div className="stat-v mono">{value}</div>
      <div className="stat-l">{label}</div>
    </div>
  );
}

function StageCard({ stage, mine }: { stage: StageReview; mine?: boolean }) {
  const [show, setShow] = useState<"none" | "better" | "mine">("none");
  const saved = stage.userCount - stage.suggestedCount;
  const verdict = !mine ? "" : saved >= 3 ? "bad" : saved > 0 ? "meh" : "good";
  return (
    <article className={`stage ${verdict}`}>
      <header>
        <h4>{stage.title}</h4>
        {mine && (
          <span className={`badge ${verdict}`}>
            {saved > 0 ? `${saved} moves to save` : "efficient"}
          </span>
        )}
      </header>
      <div className="cols">
        {mine && (
          <div>
            <div className="label">
              You · {stage.userCount} moves{stage.userMs !== undefined ? ` · ${formatTime(stage.userMs)}s` : ""}
            </div>
            <div className="mono algtext">{alg(simplify(stage.userMoves)) || "—"}</div>
          </div>
        )}
        <div>
          <div className="label">
            {mine ? "Better" : "Suggested"} · {stage.suggestedCount} moves
            {stage.suggestion.caseName ? ` · ${stage.suggestion.caseName}` : ""}
          </div>
          <div className="mono algtext">{alg(stage.suggestion.moves) || "(nothing to do)"}</div>
          <div className="muted small">{stage.suggestion.hold}</div>
        </div>
      </div>
      {stage.tips.length > 0 && (
        <ul className="tips">
          {stage.tips.map((t, i) => (
            <li key={i}>{t}</li>
          ))}
        </ul>
      )}
      <div className="row">
        <button className={show === "better" ? "on" : "ghost"} onClick={() => setShow(show === "better" ? "none" : "better")}>
          {show === "better" ? "Hide" : "Show me the better way"}
        </button>
        {mine && stage.userMoves.length > 0 && (
          <button className={show === "mine" ? "on" : "ghost"} onClick={() => setShow(show === "mine" ? "none" : "mine")}>
            {show === "mine" ? "Hide" : "Replay mine"}
          </button>
        )}
      </div>
      {show !== "none" && (
        <Twisty setup={alg(stage.setup)} alg={alg(show === "better" ? stage.suggestion.moves : stage.userMoves)} />
      )}
    </article>
  );
}

function ExampleSolve({ review }: { review: SolveReview }) {
  return (
    <details className="example">
      <summary>Example CFOP solve for this scramble ({review.exampleCount} moves, beginner 2-look last layer)</summary>
      {review.example.map((s, i) => (
        <StageCard key={i} stage={s} />
      ))}
    </details>
  );
}

const savedDrills = new WeakSet<object>();

const stamp = () => new Date().toISOString().replace(/[:.]/g, "-").slice(0, 19);

function download(blob: Blob, name: string) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

/** How a test drill went: the drill's moves, the tracked ones, and how far they agree. */
function DrillScore({ drill, start, moves }: { drill: Drill; start: State; moves: TimedMove[] }) {
  // Compared as cube states up to how the cube is held, so rotations needn't match.
  const held = (s: State) => stateKey(applyMoves(s, rotationTo(s, start[4], start[22])));
  const turns = drill.moves.filter((m) => !"xyz".includes(m[0]));
  const truth: string[] = [];
  let s = start;
  for (const m of drill.moves) {
    s = applyMoves(s, [m]);
    if (!"xyz".includes(m[0])) truth.push(held(s));
  }
  let k = start, right = 0;
  const visited = new Set<string>();
  for (const m of moves) {
    k = applyMoves(k, [m.move]);
    const key = held(k);
    visited.add(key);
    // the furthest point of the drill the tracked moves reached, in order
    const at = truth.indexOf(key, right);
    if (at >= right && at <= right + 1) right = at + 1;
  }
  const hit = truth.filter((key) => visited.has(key)).length;
  return (
    <div className="drill-score">
      <h3>Test drill: {drill.name}</h3>
      <p>
        <b>{right} of {turns.length}</b> turns followed in order before the first miss; {hit} of {turns.length} of the
        drill's positions were reached at some point. The recording and tracking data are in your Downloads.
      </p>
      <p className="muted small">Drill: <span className="mono">{drill.moves.join(" ")}</span></p>
    </div>
  );
}

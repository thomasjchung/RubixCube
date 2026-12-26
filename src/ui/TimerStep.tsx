import { useEffect, useRef, useState } from "react";
import type { HandLandmarker } from "@mediapipe/tasks-vision";
import type { TimedMove } from "../cube/analysis";
import type { Drill } from "../cube/drills";
import { COLOR_HEX, COLOR_NAMES, mirrorY2, normalizeMove, simplify, State } from "../cube/model";
import { classifyLive, DEFAULT_MEANS, grabFrame, Lab, RGB, sampleGrid } from "../vision/colors";
import { FaceTracker } from "../vision/cubeFinder";
import { HandTimer, STOP_R, TimerMode, TimerPhase } from "../vision/handTimer";
import { DEFAULT_PADS, loadHandLandmarker, loadPads, Pad, Point, readHands, savePads } from "../vision/hands";
import { LiveFace, LiveFaceDetector, squareFace } from "../vision/stickers";
import { retrackInWorker } from "../vision/retrack";
import { FrameInput, SolveLog, SolveTracking } from "../vision/solveTracking";
import { CameraStage, Overlay, PadState, PointerKind } from "./CameraStage";
import { formatTime } from "./format";
import { saveFrame } from "./saveFrame";
import { useOpenCV } from "./useOpenCV";

export type MoveSource = "camera" | "smart" | "none";

export interface SolveResult {
  ms: number;
  moves: TimedMove[];
  source: MoveSource;
  trackedSolved: boolean;
  /** camera recording of the solve, and where the timer started in it (ms) */
  video?: Blob;
  videoStart?: number;
  /** what the tracker saw each frame, to replay it offline (npm run replay) */
  log?: SolveLog;
}

const MODE_KEY = "cfop-coach-timer-mode";
/** a paced drill's first move is called this long after the timer starts */
const PACE_LEAD_MS = 1500;

let audio: AudioContext | null = null;
/** A short tick for the beat. */
function tick() {
  try {
    audio ??= new AudioContext();
    const o = audio.createOscillator(), g = audio.createGain();
    o.frequency.value = 1200;
    g.gain.setValueAtTime(0.15, audio.currentTime);
    g.gain.exponentialRampToValueAtTime(0.001, audio.currentTime + 0.06);
    o.connect(g).connect(audio.destination);
    o.start();
    o.stop(audio.currentTime + 0.07);
  } catch {
    /* no audio */
  }
}
const FACING_KEY = "cfop-coach-camera-facing";

const UPRIGHT_KEY = "cfop-coach-keeps-bottom";

/** Whether the solver keeps the same color on the bottom all solve (never x or z rotations). */
function keepsBottom(): boolean {
  try {
    return localStorage.getItem(UPRIGHT_KEY) !== "no";
  } catch {
    return true;
  }
}

/** Whether the camera looks at you across the cube (a webcam in front of you), not over your shoulder. */
function cameraFacesYou(): boolean {
  try {
    return localStorage.getItem(FACING_KEY) !== "behind";
  } catch {
    return true;
  }
}

/**
 * The tracker names turns from the camera's side: the face toward the camera is its F, and its R is
 * on the camera's right. Facing the camera, you see the cube from the other side (that face is your
 * B, your right is the camera's left), so name every turn from there instead: a y2, then each turn
 * mirrored to the other side.
 */
function solverView(moves: TimedMove[]): TimedMove[] {
  if (!moves.length || !cameraFacesYou()) return moves;
  return [{ move: "y2", t: 0 }, ...moves.map((m) => ({ ...m, move: mirrorY2(m.move) }))];
}

interface Props {
  stream: MediaStream;
  start: State;
  means: Lab[] | null;
  /** a test drill: these known moves instead of a solve */
  drill?: Drill | null;
  onDone: (r: SolveResult) => void;
}

interface SmartPuzzle {
  name(): string | undefined;
  disconnect(): void;
  addAlgLeafListener(l: (e: { latestAlgLeaf: { toString(): string } }) => void): void;
}

function loadMode(): TimerMode {
  try {
    return localStorage.getItem(MODE_KEY) === "pads" ? "pads" : "anywhere";
  } catch {
    return "anywhere";
  }
}

export function TimerStep({ stream, start, means, drill, onDone }: Props) {
  const [phase, setPhase] = useState<TimerPhase>("idle");
  const [mode, setMode] = useState<TimerMode>(loadMode);
  const [pads, setPads] = useState<Pad[]>(loadPads);
  const [source, setSource] = useState<MoveSource>(means ? "camera" : "none");
  const [handsStatus, setHandsStatus] = useState("Loading hand detection…");
  const [live, setLive] = useState<string[]>([]);
  const [motion, setMotion] = useState("");
  const [analyzing, setAnalyzing] = useState(false);
  const [facing, setFacing] = useState(cameraFacesYou);
  const [upright, setUpright] = useState(keepsBottom);
  const [paced, setPaced] = useState(true);
  const [tempo, setTempo] = useState(800);
  const [smart, setSmart] = useState<SmartPuzzle | null>(null);
  const timeEl = useRef<HTMLDivElement>(null);

  const lm = useRef<HandLandmarker | null>(null);
  const timer = useRef(new HandTimer(mode, pads));
  const finder = useRef(new FaceTracker());
  const opencv = useOpenCV();
  const detector = useRef<LiveFaceDetector | null>(null);
  if (opencv.cv && !detector.current) detector.current = new LiveFaceDetector(opencv.cv);
  const video = useRef<HTMLVideoElement | null>(null);
  const m = useRef({
    space: false,
    tracking: null as SolveTracking | null,
    log: null as SolveLog | null,
    recorder: null as MediaRecorder | null,
    chunks: [] as Blob[],
    recStart: 0,
    smartMoves: [] as TimedMove[],
    lastLayer: "",
    /** center color of the face currently treated as the front (-1 = none yet) */
    frontColor: -1,
    drag: null as null | { pad: number; resize: boolean; dx: number; dy: number },
  });

  useEffect(() => {
    timer.current.mode = mode;
    timer.current.pads = pads;
    try {
      localStorage.setItem(MODE_KEY, mode);
    } catch {
      /* storage unavailable */
    }
  }, [mode, pads]);

  useEffect(() => {
    loadHandLandmarker()
      .then((l) => {
        lm.current = l;
        setHandsStatus("Hand detection ready");
      })
      .catch((e) => setHandsStatus(`Hand detection unavailable (${e.message ?? e}). Use the space bar instead`));
  }, []);

  const begin = () => {
    const st = m.current;
    const cal = means ?? DEFAULT_MEANS;
    // Keeping the cross color on the bottom all solve: whatever is on top now stays on top.
    const up = upright ? start[4] : undefined;
    st.tracking = source === "camera" ? new SolveTracking(start, cal, { up, mirror: facing }) : null;
    st.log = source === "camera"
      ? { version: 1, start: Array.from(start), means: cal, frames: [], up, facing, expected: drill?.moves, drill: drill?.name, cues: drill && paced ? [] : undefined }
      : null;
    st.smartMoves = [];
    setLive([]);
    setMotion("");
    // Record the solve so the review can play it beside the 3D replay.
    st.chunks = [];
    st.recorder = null;
    try {
      const type = ["video/webm;codecs=vp9", "video/webm", "video/mp4"].find((t) => MediaRecorder.isTypeSupported(t));
      const rec = new MediaRecorder(stream, { mimeType: type, videoBitsPerSecond: 2_500_000 });
      rec.ondataavailable = (e) => e.data.size && st.chunks.push(e.data);
      rec.onstart = () => (st.recStart = performance.now());
      st.recStart = performance.now();
      rec.start(1000);
      st.recorder = rec;
    } catch {
      /* recording unsupported: the review just won't have video */
    }
  };

  const finish = (now: number) => {
    const st = m.current;
    const ms = now - timer.current.startAt;
    let moves: TimedMove[] = [];
    let trackedSolved = false;
    if (source === "camera" && st.tracking) {
      const r = st.tracking.finish(ms);
      moves = solverView(r.moves);
      trackedSolved = r.solved;
    } else if (source === "smart") moves = st.smartMoves;
    const log = st.log ? { ...st.log, moves, ms } : undefined;
    const live: SolveResult = { ms, moves, source, trackedSolved, log };
    const rec = st.recorder;
    st.recorder = null;
    // The recording: keep a moment after the stop, then hand it over.
    const video = new Promise<Pick<SolveResult, "video" | "videoStart">>((resolve) => {
      if (!rec || rec.state === "inactive") return resolve({});
      const videoStart = timer.current.startAt - st.recStart;
      setTimeout(() => {
        rec.onstop = () => resolve({ video: new Blob(st.chunks, { type: rec.mimeType }), videoStart });
        rec.stop();
      }, 300);
    });
    // Live tracking was a preview: track the solve again from what the camera saw, with the
    // slower search live tracking can't afford, and keep whichever got the cube solved.
    const again = log && log.frames.length
      ? retrackInWorker(log).then(
          (r) => (r.solved || !trackedSolved ? { moves: solverView(r.moves), trackedSolved: r.solved } : {}),
          () => ({}),
        )
      : Promise.resolve({});
    if (log) setAnalyzing(true);
    Promise.all([video, again]).then(([v, a]) => onDone({ ...live, ...a, ...v }));
  };

  // Space bar works like a stackmat too; any key stops a running solve.
  useEffect(() => {
    const down = (e: KeyboardEvent) => {
      if (e.repeat) return;
      if (timer.current.phase === "running") {
        e.preventDefault();
        timer.current.stop();
        finish(performance.now());
      } else if (e.code === "Space") {
        e.preventDefault();
        m.current.space = true;
      }
    };
    const up = (e: KeyboardEvent) => {
      if (e.code === "Space") m.current.space = false;
    };
    window.addEventListener("keydown", down);
    window.addEventListener("keyup", up);
    return () => {
      window.removeEventListener("keydown", down);
      window.removeEventListener("keyup", up);
    };
  });

  const connectSmart = async () => {
    try {
      const { connectSmartPuzzle } = await import("cubing/bluetooth");
      const p = (await connectSmartPuzzle()) as unknown as SmartPuzzle;
      p.addAlgLeafListener((e) => {
        if (timer.current.phase !== "running") return;
        const mv = normalizeMove(e.latestAlgLeaf.toString());
        if (!mv) return;
        const st = m.current;
        st.smartMoves.push({ move: mv, t: performance.now() - timer.current.startAt });
        setLive(simplify(st.smartMoves.map((x) => x.move)));
      });
      setSmart(p);
      setSource("smart");
    } catch (e) {
      alert(`Could not connect: ${(e as Error).message}`);
    }
  };
  useEffect(() => () => smart?.disconnect(), [smart]);

  // Drag pads to move them; drag the corner dot to resize.
  const onPointer = (kind: PointerKind, p: Point) => {
    const st = m.current;
    if (mode !== "pads" || timer.current.phase === "running") return;
    if (kind === "down") {
      const near = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y) < 0.04;
      const i = pads.findIndex((r) => near(p, { x: r.x + r.w, y: r.y + r.h }) || (p.x >= r.x && p.x <= r.x + r.w && p.y >= r.y && p.y <= r.y + r.h));
      if (i < 0) return;
      const r = pads[i];
      st.drag = { pad: i, resize: near(p, { x: r.x + r.w, y: r.y + r.h }), dx: p.x - r.x, dy: p.y - r.y };
    } else if (kind === "move" && st.drag) {
      const { pad, resize, dx, dy } = st.drag;
      const next = pads.map((r) => ({ ...r }));
      const r = next[pad];
      if (resize) {
        r.w = Math.min(1 - r.x, Math.max(0.08, p.x - r.x));
        r.h = Math.min(1 - r.y, Math.max(0.08, p.y - r.y));
      } else {
        r.x = Math.min(1 - r.w, Math.max(0, p.x - dx));
        r.y = Math.min(1 - r.h, Math.max(0, p.y - dy));
      }
      setPads(next);
    } else if (kind === "up" && st.drag) {
      st.drag = null;
      savePads(pads);
    }
  };

  const track = (input: FrameInput, t: number) => {
    const st = m.current;
    const r = st.tracking!.frame(input, t);
    st.log?.frames.push({ t: Math.round(t), input: roundInput(input) });
    const layer = r.motion.moving ? r.motion.layer ?? "" : "";
    if (layer !== st.lastLayer) {
      st.lastLayer = layer;
      setMotion(layer);
    }
    const notation = simplify(solverView(st.tracking!.tracker.best().moves).map((x) => x.move));
    setLive((prev) => (prev.join(" ") === notation.join(" ") ? prev : notation));
  };

  // A paced drill calls out one move per beat (with a tick), so the recording says when each
  // move happened: labeled examples of what each turn looks like, hands included.
  const cueEl = useRef<HTMLDivElement>(null);
  const cue = useRef(-2);
  const pace = (elapsed: number) => {
    if (!drill || !cueEl.current) return;
    const i = elapsed < 0 ? -2 : Math.floor((elapsed - PACE_LEAD_MS) / tempo);
    if (i === cue.current) return;
    cue.current = i;
    const mv = drill.moves;
    if (i === -2) cueEl.current.textContent = "Start the timer, then follow the moves on the beat";
    else if (i < 0) cueEl.current.textContent = "Get ready…";
    else if (i >= mv.length) cueEl.current.textContent = "Done: stop the timer";
    else {
      cueEl.current.innerHTML = `<b>${mv[i]}</b> <span class="muted">${mv.slice(i + 1, i + 4).join(" ")}</span>`;
      tick();
      m.current.log?.cues?.push({ move: mv[i], t: Math.round(PACE_LEAD_MS + i * tempo) });
    }
  };

  const onFrame = (v: HTMLVideoElement, now: number): Overlay => {
    video.current = v;
    const st = m.current;
    const t = timer.current;
    t.aspect = v.videoWidth / v.videoHeight;
    let palms: Point[] = [];
    let hands: Point[][] = [];
    let handedness: string[] = [];
    if (lm.current) {
      try {
        ({ palms, landmarks: hands, handedness } = readHands(lm.current, v, now));
      } catch {
        /* a dropped frame is fine */
      }
    }

    const ev = t.update(palms, now, st.space);
    if (ev === "start") begin();
    if (t.phase !== phase) setPhase(t.phase);
    if (ev === "stop") {
      finish(now);
      return {};
    }
    if (timeEl.current) timeEl.current.textContent = formatTime(t.phase === "running" ? now - t.startAt : 0);
    if (drill && paced) pace(t.phase === "running" ? now - t.startAt : -1);

    // Camera move tracking: find the cube wherever it is (searching near the hands first).
    let face: Overlay["face"] = null;
    let sideFaces: Overlay["sides"] = [];
    if (source === "camera") {
      const cal = means ?? DEFAULT_MEANS;
      const classify = (rgbs: RGB[]) => rgbs.map((rgb) => classifyLive(rgb, cal));
      // Small stickers need resolution: the shape detector reads a larger frame than the color finder.
      const big = detector.current ? grabFrame(v, 720) : null;
      // Keep the same face as "front" (known by its center color) while it's still head-on enough.
      const det = big ? detector.current!.view(big, st.frontColor >= 0 ? (rgb) => classifyLive(rgb, cal) === st.frontColor : undefined) : null;
      const img = det ? big : grabFrame(v, 480);
      if (img) {
        // Shape-based detector first; the color-based finder (with calibrated colors) as a fallback.
        let geo: Pick<LiveFace, "corners" | "centers"> | null = null;
        let rgbs: RGB[] | null = null;
        if (det) [geo, rgbs] = [det, det.colors];
        else {
          const near = palms.length
            ? {
                x0: 1 - Math.max(...palms.map((p) => p.x)) - 0.3,
                x1: 1 - Math.min(...palms.map((p) => p.x)) + 0.3,
                y0: Math.min(...palms.map((p) => p.y)) - 0.45,
                y1: Math.max(...palms.map((p) => p.y)) + 0.3,
              }
            : null;
          const box = finder.current.update(img, cal, means ? 32 : 45, near);
          if (box) [geo, rgbs] = [squareFace(box), sampleGrid(img, box)];
        }
        if (geo && rgbs) {
          const reading = classify(rgbs);
          st.frontColor = reading[4];
          face = { ...geo, colors: reading.map((c) => (c >= 0 ? COLOR_HEX[c] : null)) };
          for (const sd of det?.sides ?? []) {
            if (sd.seen < 7) continue;
            sideFaces.push({ corners: sd.corners, centers: sd.centers, colors: classify(sd.colors).map((c) => (c >= 0 ? COLOR_HEX[c] : null)) });
          }
          // (only the shape detector's faces: the color-only fallback often lands on a wall or skin)
          if (t.phase === "running" && st.tracking && !det) track({ front: null, sides: [], hands, handedness, aspect: t.aspect }, now - t.startAt);
          else if (t.phase === "running" && st.tracking) {
            const input: FrameInput = {
              front: { centers: geo.centers, colors: rgbs, seen: det?.seen ?? 9, uniform: det?.uniform },
              sides: (det?.sides ?? []).map((sd) => ({ side: sd.side, centers: sd.centers, colors: sd.colors, seen: sd.seen, uniform: sd.uniform })),
              hands,
              handedness,
              aspect: t.aspect,
              shift: det?.shift,
            };
            track(input, now - t.startAt);
          }
        } else if (t.phase === "running" && st.tracking) track({ front: null, sides: [], hands, handedness, aspect: t.aspect }, now - t.startAt);
      }
    }

    const armed: PadState = t.phase === "ready" ? "ready" : "on";
    if (mode === "pads") {
      const hit = t.padsHit(palms);
      return {
        face,
        sides: sideFaces,
        palms,
        pads: pads.map((pad, i) => ({ pad, state: hit[i] || st.space ? armed : "off", editable: t.phase !== "running" })),
      };
    }
    return {
      face,
      sides: sideFaces,
      palms,
      rest: t.rest && (t.phase === "ready" || t.phase === "running")
        ? t.rest.map((at) => ({ at, r: STOP_R, state: t.phase === "ready" ? "ready" : "off" }))
        : undefined,
    };
  };

  const statusText = {
    idle: mode === "anywhere" ? "Rest both hands anywhere and keep them still (or hold Space)" : "Put both hands on the pads (or hold Space)",
    holding: "Hold…",
    ready: "Ready — lift your hands to start",
    running: mode === "anywhere"
      ? "Solving… put your hands back where they rested (or press any key) to stop"
      : "Solving… put both hands back on the pads (or press any key) to stop",
  }[phase];

  const locked = phase === "running";
  return (
    <section className="panel">
      <p className="eyebrow">Step 3 · Solve</p>
      {drill && (
        <p className="drill-note">
          <b>Test drill: {drill.name}.</b> From solved (white on the bottom, green in front), do:{" "}
          <span className="mono">{drill.moves.join(" ")}</span>. {drill.tip}
          <span className="row small">
            <label className="check">
              <input type="checkbox" checked={paced} disabled={locked} onChange={(e) => setPaced(e.target.checked)} /> Call out the moves on a beat
            </label>
            {paced &&
              ([["Slow", 1200], ["Medium", 800], ["Fast", 500]] as const).map(([label, ms]) => (
                <button key={ms} className={tempo === ms ? "on" : "ghost"} disabled={locked} onClick={() => setTempo(ms)}>
                  {label}
                </button>
              ))}
          </span>
        </p>
      )}
      {drill && paced && <div ref={cueEl} className="cue mono" />}
      <div className={`timer ${phase}`}>
        <div ref={timeEl} className="time mono">0.00</div>
        <div className="status">{analyzing ? "Analyzing your solve…" : statusText}</div>
      </div>
      <div className="scan-layout">
        <CameraStage stream={stream} onFrame={onFrame} onPointer={onPointer} />
        <div className="side">
          <h3>Start / stop</h3>
          <div className="seg horizontal">
            <button className={mode === "anywhere" ? "on" : ""} disabled={locked} onClick={() => setMode("anywhere")}>
              Hands anywhere
            </button>
            <button className={mode === "pads" ? "on" : ""} disabled={locked} onClick={() => setMode("pads")}>
              Pads
            </button>
          </div>
          <p className="muted small">
            {mode === "anywhere"
              ? "Wherever your hands rest when the timer turns green becomes the stop spot."
              : "Drag a pad to move it, or drag its white dot to resize. Positions are remembered."}
            {mode === "pads" && (
              <>
                {" "}
                <button className="link" disabled={locked} onClick={() => { const d = DEFAULT_PADS.map((p) => ({ ...p })); setPads(d); savePads(d); }}>
                  Reset pads
                </button>
              </>
            )}
          </p>

          <h3>Move tracking</h3>
          <div className="seg">
            <button className={source === "camera" ? "on" : ""} disabled={locked} onClick={() => setSource("camera")}>
              Camera (experimental)
            </button>
            <button className={source === "smart" ? "on" : ""} disabled={locked} onClick={smart ? () => setSource("smart") : connectSmart}>
              {smart ? `Smart cube: ${smart.name() ?? "connected"}` : "Connect smart cube"}
            </button>
            <button className={source === "none" ? "on" : ""} disabled={locked} onClick={() => setSource("none")}>
              Off — I'll type it
            </button>
          </div>
          {source === "camera" && (
            <label className="muted small check">
              <input
                type="checkbox"
                checked={upright}
                disabled={locked}
                onChange={(e) => {
                  setUpright(e.target.checked);
                  try {
                    localStorage.setItem(UPRIGHT_KEY, e.target.checked ? "yes" : "no");
                  } catch {
                    /* storage unavailable */
                  }
                }}
              />{" "}
              I keep {COLOR_NAMES[start[31]]} on the bottom the whole solve (only y rotations)
            </label>
          )}
          {source === "camera" && (
            <label className="muted small check">
              <input
                type="checkbox"
                checked={facing}
                disabled={locked}
                onChange={(e) => {
                  setFacing(e.target.checked);
                  try {
                    localStorage.setItem(FACING_KEY, e.target.checked ? "facing" : "behind");
                  } catch {
                    /* storage unavailable */
                  }
                }}
              />{" "}
              The camera faces me (uncheck for a camera over my shoulder), so moves are named as I see them
            </label>
          )}
          {source === "camera" && (
            <p className="muted small">
              The cube is found wherever it is in view (purple grid). Tracking works best when the camera sees the
              cube corner-on, a little from above: the front, the top and one side at once, so back turns show up
              on the sides. Brief pauses between turns help. {!means && "Scan the cube first for reliable colors."}
            </p>
          )}
          <p className="muted small">
            {handsStatus}. {opencv.cv ? "Face detector ready." : opencv.error ? "Face detector unavailable." : "Loading face detector…"}{" "}
            <button className="link" onClick={() => video.current && saveFrame(video.current, "solve")}>
              Save frame
            </button>
          </p>
          {source === "camera" && locked && (
            <p className="muted small">Turning: <b className="mono">{motion || "—"}</b></p>
          )}
          <div className="live mono">{live.length ? live.join(" ") : <span className="muted">Moves appear here</span>}</div>
          <p className="muted small">{live.filter((x) => !"xyz".includes(x[0])).length} moves</p>
        </div>
      </div>
    </section>
  );
}

/** Round coordinates and colors so a solve log stays small. */
function roundInput(i: FrameInput): FrameInput {
  const pt = (p: { x: number; y: number; z?: number }) => ({
    x: Math.round(p.x * 1e4) / 1e4,
    y: Math.round(p.y * 1e4) / 1e4,
    ...(p.z !== undefined ? { z: Math.round(p.z * 1e4) / 1e4 } : {}),
  });
  const face = <F extends { centers: { x: number; y: number }[]; colors: RGB[]; uniform?: number[] }>(f: F): F => ({
    ...f,
    uniform: f.uniform?.map((u) => Math.round(u * 100) / 100),
    centers: f.centers.map(pt),
    colors: f.colors.map((c) => c.map(Math.round) as RGB),
  });
  const r2 = (v: number) => Math.round(v * 100) / 100;
  return {
    front: i.front && face(i.front),
    sides: i.sides.map(face),
    hands: i.hands.map((h) => h.map(pt)),
    handedness: i.handedness,
    aspect: i.aspect,
    shift: i.shift && { dx: r2(i.shift.dx), dy: r2(i.shift.dy), rot: r2(i.shift.rot) },
  };
}

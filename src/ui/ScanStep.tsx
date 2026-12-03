import { useEffect, useRef, useState } from "react";
import { CENTER, COLOR_NAMES, FACES, State, validateState } from "../cube/model";
import { classifyScan, DEFAULT_MEANS, grabFrame, guideBox, Lab, labDist, RGB, rgbCss, rgbToLab, sampleGrid } from "../vision/colors";
import { bestFaceTurns, turnFaces } from "../vision/alignScan";
import { FaceHint, LiveFaceDetector, squareFace } from "../vision/stickers";
import { CameraStage, Overlay } from "./CameraStage";
import { CubeNet } from "./CubeNet";
import { saveFrame } from "./saveFrame";
import { useOpenCV } from "./useOpenCV";

// Faces to show, in order, and which face's center should be on top while showing each.
// Positions are faces of the cube as held for scrambling (U R F D L B = 0..5).
// `sides` are the neighbouring faces on the camera's top, right, bottom and left.
const ORDER = [
  { face: 2, top: 0, sides: [0, 1, 3, 4], how: (c: string[]) => `${c[2]} center facing the camera, ${c[0]} on top.` },
  { face: 1, top: 0, sides: [0, 5, 3, 2], how: (c: string[]) => `Turn the cube left: ${c[1]} faces the camera, ${c[0]} still on top.` },
  { face: 5, top: 0, sides: [0, 4, 3, 1], how: (c: string[]) => `Turn left again: ${c[5]} faces the camera, ${c[0]} on top.` },
  { face: 4, top: 0, sides: [0, 2, 3, 5], how: (c: string[]) => `Turn left again: ${c[4]} faces the camera, ${c[0]} on top.` },
  { face: 0, top: 5, sides: [5, 1, 2, 4], how: (c: string[]) => `Tip the top toward the camera: ${c[0]} faces the camera, ${c[5]} on top.` },
  { face: 3, top: 2, sides: [2, 1, 5, 4], how: (c: string[]) => `${c[3]} faces the camera, ${c[2]} on top.` },
];

interface Props {
  stream: MediaStream;
  expected: State;
  onConfirm: (start: State, means: Lab[], matchesScramble: boolean) => void;
  onBack: () => void;
}

export function ScanStep({ stream, expected, onConfirm, onBack }: Props) {
  const [step, setStep] = useState(0);
  const [samples, setSamples] = useState<(RGB | null)[]>(() => new Array(54).fill(null));
  const [result, setResult] = useState<{ colors: Uint8Array; means: Lab[]; turns: number[] } | null>(null);
  const live = useRef<RGB[]>([]);
  const video = useRef<HTMLVideoElement | null>(null);
  const opencv = useOpenCV();
  const detector = useRef<LiveFaceDetector | null>(null);
  if (opencv.cv && !detector.current) detector.current = new LiveFaceDetector(opencv.cv);
  const [auto, setAuto] = useState(true);
  // How many stickers the detector saw (0 = not found); only re-rendered when it changes.
  const [seen, setSeen] = useState(0);
  const seenRef = useRef(0);
  const [status, setStatus] = useState("none");
  const statusRef = useRef("none");

  const [autoCapture, setAutoCapture] = useState(loadAutoCapture);
  // Auto-capture: how long the wanted face has been held steady, as a fraction of HOLD_MS.
  const [hold, setHold] = useState(0);
  const holdRef = useRef({ since: 0, prev: null as Lab[] | null, shown: 0, doneStep: -1 });
  const lastFrame = useRef<{ time: number; overlay: Overlay } | null>(null);

  const onFrame = (v: HTMLVideoElement, now: number): Overlay | void => {
    video.current = v;
    // Webcams deliver ~30 frames/s while the screen redraws at 60: don't re-detect the same frame.
    if (lastFrame.current && lastFrame.current.time === v.currentTime) return lastFrame.current.overlay;
    // Full-ish resolution: a cube held at arm's length has small stickers.
    const img = grabFrame(v, 960);
    if (!img) return;
    const face = auto && detector.current ? detector.current.update(img, hintFor(step, samples, expected)) : null;
    const n = face ? face.seen : 0;
    if (n !== seenRef.current) setSeen((seenRef.current = n));
    const st = face?.oriented ? "oriented" : face ? "found" : (detector.current?.candidates ?? 0) >= 3 ? "partial" : "none";
    if (st !== statusRef.current) setStatus((statusRef.current = st));

    let overlay: Overlay;
    if (face) {
      live.current = face.colors;
      overlay = { face: { corners: face.corners, centers: face.centers, colors: face.colors.map(rgbCss) } };
    } else {
      // Fallback: fixed guide square in the middle.
      const box = guideBox(v.videoWidth / v.videoHeight);
      live.current = sampleGrid(img, box);
      overlay = { face: { ...squareFace(box), colors: live.current.map(rgbCss), dashed: auto } };
    }

    // Auto-capture once the wanted face is clearly in view and steady.
    const h = holdRef.current;
    const labs = live.current.map(rgbToLab);
    const steady = !!h.prev && labs.every((l, k) => labDist(l, h.prev![k]) < 10);
    h.prev = labs;
    const ready = autoCapture && !result && h.doneStep !== step && !!face && face.seen >= 7 && steady && isWanted(step, samples, expected, face.colors[4]);
    if (!ready) h.since = 0;
    else if (!h.since) h.since = now;
    const frac = h.since ? Math.min(1, (now - h.since) / HOLD_MS) : 0;
    if (Math.round(frac * 10) !== h.shown) setHold((h.shown = Math.round(frac * 10)) / 10);
    if (frac >= 1) {
      h.since = 0;
      capture();
    }
    lastFrame.current = { time: v.currentTime, overlay };
    return overlay;
  };

  const capture = () => {
    const grid = live.current;
    if (grid.length !== 9 || holdRef.current.doneStep === step) return;
    // Until React re-renders with the next step, frames still see this one: don't capture it twice.
    holdRef.current.doneStep = step;
    const f = ORDER[step].face;
    const next = samples.slice();
    grid.forEach((rgb, k) => (next[f * 9 + k] = rgb));
    if (step < ORDER.length - 1) {
      setSamples(next);
      setStep(step + 1);
      return;
    }
    // A face captured turned from the asked-for orientation still counts: turn each face to
    // whichever of its four rotations best fits the scramble (classification is per sticker,
    // so it doesn't depend on the turn).
    const { colors, means } = toColors(classifyScan(next as RGB[]), expected);
    const turns = bestFaceTurns(colors, expected);
    setSamples(turnFaces(next, turns));
    setResult({ colors: Uint8Array.from(turnFaces(colors, turns)), means, turns });
  };

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.code === "Space" && !result) {
        e.preventDefault();
        capture();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  if (result) {
    return (
      <ScanReview
        colors={result.colors}
        samples={samples as RGB[]}
        expected={expected}
        turns={result.turns}
        onChange={(colors) => setResult({ ...result, colors })}
        onRescan={() => {
          holdRef.current.doneStep = -1;
          setResult(null);
          setStep(0);
          setSamples(new Array(54).fill(null));
        }}
        onConfirm={(matches) => onConfirm(result.colors, result.means, matches)}
      />
    );
  }

  const cur = ORDER[step];
  const centerName = (f: number) => COLOR_NAMES[expected[CENTER(f)]];
  const names = FACES.map((_, f) => centerName(f));
  return (
    <section className="panel">
      <p className="eyebrow">Step 2 · Scan face {step + 1} of 6</p>
      <h2>
        Show the <span className={`chip c${expected[CENTER(cur.face)]}`}>{centerName(cur.face)}</span> face
      </h2>
      <p>
        {capitalize(cur.how(names))}{" "}
        {auto && autoCapture ? (
          <>Hold it up anywhere in view and keep it steady: it's captured automatically, then turn to the next face.</>
        ) : (
          <>
            {auto
              ? "Hold it up anywhere in view; the purple grid locks onto the face. Then press "
              : "Fill the grid with the face so each dot lands on a sticker, hold still, then press "}
            <kbd>Space</kbd> or Capture.
          </>
        )}
      </p>
      <p className="small">
        {!auto ? (
          <span className="muted">Using the fixed grid. </span>
        ) : opencv.error ? (
          <span className="error">Face detector failed to load ({opencv.error}); using the fixed grid. </span>
        ) : !opencv.cv ? (
          <span className="muted">Loading the face detector… </span>
        ) : seen ? (
          <span className="good">
            Face found ✓ ({seen}/9 stickers seen{seen < 9 ? ", rest estimated" : ""}
            {status === "oriented" ? "; turned to match the neighbouring face" : ""}){" "}
          </span>
        ) : status === "partial" ? (
          <span className="muted">I can see some stickers but not a whole face — keep your fingers on the edges. </span>
        ) : (
          <span className="muted">Looking for the face… if it isn't picked up, hold it inside the dashed square. </span>
        )}
        {auto && autoCapture && hold > 0 && <span className="good">Hold still… {Math.round(hold * 100)}% </span>}
        <button className="link" onClick={() => setAuto(!auto)}>
          {auto ? "Use the fixed grid instead" : "Detect the face automatically"}
        </button>
        {auto && (
          <>
            {" · "}
            <button
              className="link"
              onClick={() => {
                setAutoCapture(!autoCapture);
                saveAutoCapture(!autoCapture);
              }}
            >
              {autoCapture ? "Turn off auto-capture" : "Turn on auto-capture"}
            </button>
          </>
        )}
      </p>
      <div className="scan-layout">
        <CameraStage
          stream={stream}
          onFrame={onFrame}
        />
        <div className="side">
          <CubeNet state={new Array(54).fill(-1)} rawColors={samples.map((s) => (s ? rgbCss(s) : "#2a2f3a"))} size={18} />
          <p className="muted">Captured so far</p>
        </div>
      </div>
      <div className="row center">
        <button
          className="ghost"
          onClick={() => {
            holdRef.current.doneStep = -1;
            if (step) setStep(step - 1);
            else onBack();
          }}
        >
          Back
        </button>
        <button className="ghost" onClick={() => video.current && saveFrame(video.current, `scan-${FACES[cur.face]}`)}>
          Save frame
        </button>
        <button className="primary" onClick={capture}>Capture {FACES[cur.face]} face</button>
      </div>
    </section>
  );
}

const capitalize = (t: string) => t[0].toUpperCase() + t.slice(1);

const HOLD_MS = 600;
const AUTO_KEY = "cfop-coach-autocapture";

function loadAutoCapture(): boolean {
  try {
    return localStorage.getItem(AUTO_KEY) !== "off";
  } catch {
    return true;
  }
}

function saveAutoCapture(on: boolean) {
  try {
    localStorage.setItem(AUTO_KEY, on ? "on" : "off");
  } catch {
    /* storage unavailable */
  }
}

/** Reference color per cube color: centers already captured where possible, else defaults. */
function references(samples: (RGB | null)[], expected: State): Lab[] {
  const ref: Lab[] = DEFAULT_MEANS.slice();
  for (let f = 0; f < 6; f++) {
    const c = samples[f * 9 + 4];
    if (c) ref[expected[CENTER(f)]] = rgbToLab(c);
  }
  return ref;
}

/**
 * Whether a center is the one this step asks for, strictly enough to capture without a key
 * press: it must not look like a face already captured, and of all six colors (captured
 * centers where available, defaults otherwise) it must be nearest the wanted one.
 *
 * Before calibration, warm or cool light easily turns orange into red or white into yellow, so
 * the wanted color's look-alike also counts. If the look-alike was already captured, the center
 * must instead differ from it the right way: redder or more orange (hue), whiter or yellower.
 */
function isWanted(step: number, samples: (RGB | null)[], expected: State, center: RGB): boolean {
  const ref = references(samples, expected);
  const lab = rgbToLab(center);
  const { face } = ORDER[step];
  const target = expected[CENTER(face)];
  const twin = PARTNER[target];
  // (The face being scanned may already have a capture if the user went back to redo it.)
  const captured = FACES.map((_, f) => f).filter((f) => f !== face && !!samples[f * 9 + 4]);
  const twinFace = captured.find((f) => expected[CENTER(f)] === twin);
  const labOf = (f: number) => rgbToLab(samples[f * 9 + 4]!);
  if (captured.some((f) => f !== twinFace && labDist(lab, labOf(f)) < 18)) return false;
  const d = ref.map((m) => labDist(lab, m));
  const nearest = d.indexOf(Math.min(...d));
  if (nearest !== target && nearest !== twin) return false;
  if (twinFace === undefined) return true;
  const other = labOf(twinFace);
  const hue = (l: Lab) => (Math.atan2(l[2], l[1]) * 180) / Math.PI;
  if (target === 1) return hue(lab) < hue(other) - 6; // red: redder than the orange captured
  if (target === 4) return hue(lab) > hue(other) + 6; // orange
  if (target === 3) return lab[2] > other[2] + 15; // yellow: yellower than the white captured
  return lab[2] < other[2] - 15; // white
}

const TURN_NAMES = ["", "90° clockwise", "180°", "90° counterclockwise"];

// Colors (white red green yellow orange blue = 0..5) most often mistaken for each other.
const PARTNER = [3, 4, -1, 0, 1, -1];

/**
 * Centers never move, so the scramble tells us which center color should face the camera and
 * which colors belong on each side of it. Colors aren't calibrated yet: compare against centers
 * already captured where possible, and only trust a side when one color is clearly nearest.
 */
function hintFor(step: number, samples: (RGB | null)[], expected: State): FaceHint {
  const ref = references(samples, expected);
  const { face, sides } = ORDER[step];
  const target = expected[CENTER(face)];
  return {
    center: (rgb) => labDist(rgbToLab(rgb), ref[target]),
    side: (rgb) => {
      const lab = rgbToLab(rgb);
      const d = ref.map((m) => labDist(lab, m));
      const order = d.map((_, c) => c).sort((a, b) => d[a] - d[b]);
      if (d[order[1]] - d[order[0]] < 10) return null;
      const k = sides.findIndex((f) => expected[CENTER(f)] === order[0]);
      return k >= 0 ? k : null;
    },
  };
}

/**
 * classifyScan labels stickers by the face position whose center they match; convert that to
 * color indices using the center colors expected for the scrambling hold (centers never move).
 */
function toColors(r: { colors: Uint8Array; means: Lab[] }, expected: State): { colors: Uint8Array; means: Lab[] } {
  const colorAt = FACES.map((_, f) => expected[CENTER(f)]);
  const means: Lab[] = [];
  colorAt.forEach((c, f) => (means[c] = r.means[f]));
  return { colors: r.colors.map((f) => colorAt[f]), means };
}

function ScanReview({
  colors, samples, expected, turns, onChange, onRescan, onConfirm,
}: {
  colors: Uint8Array;
  samples: RGB[];
  expected: State;
  turns: number[];
  onChange: (c: Uint8Array) => void;
  onRescan: () => void;
  onConfirm: (matches: boolean) => void;
}) {
  const problem = validateState(colors);
  const diff = new Set<number>();
  for (let i = 0; i < 54; i++) if (colors[i] !== expected[i]) diff.add(i);
  const matches = diff.size === 0;

  return (
    <section className="panel">
      <p className="eyebrow">Step 2 · Confirm the scramble</p>
      <h2>{matches ? "Scramble verified ✓" : "Check the scan"}</h2>
      <div className="row center wrap gap-lg">
        <figure>
          <CubeNet
            state={colors}
            size={24}
            highlight={diff}
            onSticker={(i) => {
              if (i % 9 === 4) return;
              const next = colors.slice();
              next[i] = (next[i] + 1) % 6;
              onChange(next);
            }}
          />
          <figcaption>Scanned — click a sticker to fix its color</figcaption>
        </figure>
        <figure>
          <CubeNet state={expected} size={24} />
          <figcaption>Expected from the scramble</figcaption>
        </figure>
        <figure>
          <CubeNet state={colors} rawColors={samples.map(rgbCss)} size={14} />
          <figcaption>Raw camera colors</figcaption>
        </figure>
      </div>
      {turns.some((t) => t) && (
        <p className="muted center">
          Turned to match the scramble:{" "}
          {turns
            .map((t, f) => (t ? `${COLOR_NAMES[expected[CENTER(f)]]} face ${TURN_NAMES[t]}` : ""))
            .filter(Boolean)
            .join(", ")}
          .
        </p>
      )}
      {problem && <p className="error center">{problem}</p>}
      {!problem && !matches && (
        <p className="warn center">
          {diff.size} stickers differ from the scramble (outlined). Fix misread stickers by clicking them, re-do the
          scramble and rescan, or continue with the cube as scanned.
        </p>
      )}
      <div className="row center">
        <button className="ghost" onClick={onRescan}>Rescan</button>
        <button className="primary" disabled={!!problem} onClick={() => onConfirm(matches)}>
          {matches ? "Continue to the timer" : "Use scanned state anyway"}
        </button>
      </div>
    </section>
  );
}

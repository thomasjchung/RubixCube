import { useEffect, useMemo, useRef, useState } from "react";
import type { TimedMove } from "../cube/analysis";
import { formatTime } from "./format";

interface Props {
  /** moves from solved to the solve's start (the scramble) */
  setup: string[];
  moves: TimedMove[];
  ms: number;
  video?: Blob;
  /** where the timer started in the recording, ms */
  videoStart?: number;
}

interface Leaf {
  move: string | null; // null = pause
  start: number;
  end: number;
  index: number; // index into moves, -1 for pauses
}

/** Lay the moves out on the solve's own clock: each turn runs from when it was first seen moving to when it was seen done. */
function timeline(moves: TimedMove[], ms: number): Leaf[] {
  const out: Leaf[] = [];
  let at = 0;
  const even = !moves.some((m) => m.t !== undefined && m.t > 0);
  moves.forEach((m, i) => {
    const t = even ? ((i + 1) * ms) / Math.max(1, moves.length) : (m.t ?? at + 200);
    const start = Math.max(at, m.t0 ?? t - 160);
    const end = Math.max(start + 90, t);
    if (start > at) out.push({ move: null, start: at, end: start, index: -1 });
    out.push({ move: m.move, start, end, index: i });
    at = end;
  });
  out.push({ move: null, start: at, end: Math.max(at + 1, ms + 300), index: -1 });
  return out;
}

/**
 * The whole solve replayed in 3D on its real clock, rotations included, next to the camera
 * recording when there is one (the video drives the cube).
 */
export function SolveReplay({ setup, moves, ms, video, videoStart = 0 }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const vid = useRef<HTMLVideoElement>(null);
  // eslint-disable-next-line @typescript-eslint/no-explicit-any
  const player = useRef<any>(null);
  const [now, setNow] = useState(0);
  const [rate, setRate] = useState(1);
  const [playing, setPlaying] = useState(false);
  const toggle = () => {
    const v = vid.current;
    if (!v) return;
    if (v.paused) {
      if (v.currentTime * 1000 - videoStart >= ms) v.currentTime = Math.max(0, videoStart / 1000);
      void v.play();
    } else v.pause();
  };
  const leaves = useMemo(() => timeline(moves, ms), [moves, ms]);
  const url = useMemo(() => (video ? URL.createObjectURL(video) : null), [video]);
  useEffect(() => () => void (url && URL.revokeObjectURL(url)), [url]);

  useEffect(() => {
    let cancelled = false;
    let el: HTMLElement | null = null;
    Promise.all([import("cubing/twisty"), import("cubing/alg")]).then(([{ TwistyPlayer }, { Move, Pause }]) => {
      if (cancelled || !host.current) return;
      const p = new TwistyPlayer({
        puzzle: "3x3x3",
        experimentalSetupAlg: setup.join(" "),
        alg: leaves.map((l) => l.move ?? ".").join(" "),
        background: "none",
        controlPanel: url ? "none" : "bottom-row",
        hintFacelets: "floating",
        viewerLink: "none",
      });
      p.experimentalModel.animationTimelineLeavesRequest.set(
        // eslint-disable-next-line @typescript-eslint/no-explicit-any
        leaves.map((l) => ({ animLeaf: l.move ? Move.fromString(l.move) : new Pause(), start: l.start, end: l.end })) as any,
      );
      // Without a video the player has its own clock: follow it for the move list.
      if (!url) p.experimentalModel.detailedTimelineInfo.addFreshListener((info: { timestamp: number }) => setNow(info.timestamp));
      p.style.width = "100%";
      p.style.height = "340px";
      host.current.appendChild(p);
      el = p;
      player.current = p;
    });
    return () => {
      cancelled = true;
      el?.remove();
      player.current = null;
    };
  }, [setup, leaves, url]);

  // The video is the clock: keep the cube on the same moment.
  useEffect(() => {
    if (!url) return;
    let raf = 0;
    const loop = () => {
      raf = requestAnimationFrame(loop);
      const v = vid.current;
      if (!v) return;
      const t = Math.max(0, Math.min(ms + 300, v.currentTime * 1000 - videoStart));
      if (player.current) player.current.timestamp = t;
      setNow((prev) => (Math.abs(prev - t) > 30 ? t : prev));
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [url, ms, videoStart]);

  // MediaRecorder files don't know their length until read to the end, which breaks seeking.
  const fixDuration = () => {
    const v = vid.current;
    if (!v || Number.isFinite(v.duration)) return;
    v.currentTime = 1e9;
    v.addEventListener("timeupdate", () => (v.currentTime = Math.max(0, videoStart / 1000)), { once: true });
  };

  const seek = (t: number) => {
    if (vid.current) vid.current.currentTime = (t + videoStart) / 1000;
    else if (player.current) player.current.timestamp = t;
    setNow(t);
  };

  const current = leaves.find((l) => l.move && now >= l.start && now < l.end + 120)?.index ?? -1;
  const done = leaves.filter((l) => l.move && l.end <= now).length;

  return (
    <div className="replay">
      <div className={url ? "replay-cols" : ""}>
        {url && (
          <div>
            {/* mirrored like the live preview, so it looks the way you saw it */}
            <video ref={vid} className="replay-video" src={url} muted playsInline onLoadedMetadata={fixDuration}
              onPlay={() => setPlaying(true)} onPause={() => setPlaying(false)} onEnded={() => setPlaying(false)} onClick={toggle} />
            <input type="range" className="scrub" min={0} max={ms + 300} step={10} value={now} onChange={(e) => seek(Number(e.target.value))} />
            <div className="row small">
              <button onClick={toggle}>{playing ? "Pause" : "Play"}</button>
              <span className="muted">Speed</span>
              {[0.25, 0.5, 1].map((r) => (
                <button key={r} className={rate === r ? "on" : "ghost"} onClick={() => { setRate(r); if (vid.current) vid.current.playbackRate = r; }}>
                  {r}×
                </button>
              ))}
              <span className="grow" />
              <span className="mono muted">{formatTime(now)}</span>
            </div>
          </div>
        )}
        <div className="twisty" ref={host} />
      </div>
      <div className="mono replay-moves">
        {moves.map((m, i) => (
          <button
            key={i}
            className={`mv ${i === current ? "cur" : i < done ? "done" : ""} ${"xyz".includes(m.move[0]) ? "rot" : ""}`}
            title={m.t !== undefined ? `${formatTime(m.t)}s` : undefined}
            onClick={() => seek(Math.max(0, (leaves.find((l) => l.index === i)?.start ?? 0) - 400))}
          >
            {m.move}
          </button>
        ))}
      </div>
      <p className="muted small">
        Rotations (x, y, z) are shown in purple. Click a move to jump there{url ? "; the video and cube stay in step" : ""}.
      </p>
    </div>
  );
}

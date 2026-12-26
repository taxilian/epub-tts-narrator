// The page's one audio player: a take, or a chapter's takes in order. `>` switches 1x/2x (pitch kept), Space stops,
// as on every terminal screen (renderer/playback_speed).
import { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState, type ReactNode } from "react";

export interface Track {
  audio: string;
  label: string;
  segmentId?: string;
}

/** What the server says to play, in order: one recording, or a voice's clips one after another. */
export function tracksOf(audio: string[], label: string): Track[] {
  return audio.map((url) => ({ audio: url, label }));
}

export type Ended = "ended" | "stopped" | "interrupted";

interface Player {
  play: (tracks: Track[], onEnd?: (how: Ended) => void) => void;
  stop: () => void;
  playing: Track | null;
  speed: 1 | 2;
  toggleSpeed: () => void;
}

const PlayerContext = createContext<Player | null>(null);

export function usePlayer(): Player {
  const player = useContext(PlayerContext);
  if (!player) throw new Error("usePlayer outside PlayerProvider");
  return player;
}

export function isTyping(target: EventTarget | null): boolean {
  return target instanceof HTMLInputElement || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement;
}

/** Audio this long (a chapter, the audiobook) is moved about in; a take is only played again. */
const LONG_SECONDS = 45;

function clock(seconds: number): string {
  const whole = Math.floor(seconds);
  const parts = [Math.floor(whole / 60) % 60, whole % 60].map((part) => String(part).padStart(2, "0"));
  return whole >= 3600 ? `${Math.floor(whole / 3600)}:${parts.join(":")}` : parts.join(":").replace(/^0/, "");
}

export function PlayerProvider({ children }: { children: ReactNode }) {
  const audio = useRef<HTMLAudioElement | null>(null);
  const queue = useRef<Track[]>([]);
  const finish = useRef<((how: Ended) => void) | null>(null);
  const [playing, setPlaying] = useState<Track | null>(null);
  const [speed, setSpeed] = useState<1 | 2>(1);
  const [problem, setProblem] = useState("");
  const [at, setAt] = useState({ now: 0, length: 0 });

  const end = useCallback((how: Ended) => {
    const callback = finish.current;
    finish.current = null;
    queue.current = [];
    setPlaying(null);
    callback?.(how);
  }, []);

  const start = useCallback((track: Track) => {
    const element = audio.current;
    if (!element) return;
    element.src = track.audio;
    element.preservesPitch = true;
    element.playbackRate = speedRef.current;
    setPlaying(track);
    setProblem("");
    setAt({ now: 0, length: 0 });
    element.play().catch(() => {
      setProblem(`Could not play ${track.label}`);
      end("interrupted");
    });
  }, [end]);

  const speedRef = useRef<1 | 2>(1);
  const toggleSpeed = useCallback(() => {
    const next = speedRef.current === 1 ? 2 : 1;
    speedRef.current = next;
    setSpeed(next);
    if (audio.current) audio.current.playbackRate = next;
  }, []);

  const play = useCallback((tracks: Track[], onEnd?: (how: Ended) => void) => {
    if (finish.current) end("interrupted");
    const [first, ...rest] = tracks;
    if (!first) {
      onEnd?.("ended");
      return;
    }
    queue.current = rest;
    finish.current = onEnd ?? null;
    start(first);
  }, [end, start]);

  const stop = useCallback(() => {
    audio.current?.pause();
    if (playing) end("stopped");
  }, [end, playing]);

  const onEnded = useCallback(() => {
    const [next, ...rest] = queue.current;
    if (next) {
      queue.current = rest;
      start(next);
    } else end("ended");
  }, [end, start]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (isTyping(event.target) || event.metaKey || event.ctrlKey || event.altKey) return;
      if (event.key === ">") {
        event.preventDefault();
        toggleSpeed();
      } else if (event.key === " " && playing) {
        event.preventDefault();
        stop();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [playing, stop, toggleSpeed]);

  const value = useMemo(() => ({ play, stop, playing, speed, toggleSpeed }), [play, stop, playing, speed, toggleSpeed]);
  return (
    <PlayerContext.Provider value={value}>
      {children}
      <audio ref={audio} onEnded={onEnded} onTimeUpdate={(event) => {
        const { currentTime, duration } = event.currentTarget;
        if (Number.isFinite(duration) && duration >= LONG_SECONDS) setAt({ now: currentTime, length: duration });
      }} onError={() => {
        if (playing) {
          setProblem(`Could not play ${playing.label}`);
          end("interrupted");
        }
      }} />
      {(playing !== null || problem) && (
        <div className="player" aria-live="polite">
          <span className="now">{playing ? `Playing ${playing.label}` : problem}</span>
          {playing && at.length > 0 && (
            <span className="seek">
              <input type="range" min={0} max={at.length} step={1} value={at.now} aria-label="Position"
                     aria-valuetext={`${clock(at.now)} of ${clock(at.length)}`}
                     onChange={(event) => { if (audio.current) audio.current.currentTime = Number(event.target.value); }} />
              <span className="quiet">{clock(at.now)} / {clock(at.length)}</span>
            </span>
          )}
          {playing ? <button type="button" onClick={stop}>Stop<kbd>Space</kbd></button>
            : <button type="button" onClick={() => setProblem("")}>Close</button>}
          <button type="button" onClick={toggleSpeed} aria-label={`Listening speed: ${speed}x`}>{speed}x<kbd>&gt;</kbd></button>
        </div>
      )}
    </PlayerContext.Provider>
  );
}

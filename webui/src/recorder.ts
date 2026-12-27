// Recording a clip without losing anything: raw samples from an AudioWorklet, kept as a 32-bit-float WAV at the rate
// they were made at. (MediaRecorder would give lossy Opus or AAC.) The words said about a problem are the server's
// (renderer/cast_editors.MICROPHONE), by the codes used here.
import workletUrl from "./recorder.worklet.js?url&no-inline";

/** Why the microphone could not be used: the browser's error name, or one of the page's own codes. */
export class MicrophoneProblem extends Error {
  readonly code: string;
  constructor(code: string) {
    super(code);
    this.code = code;
  }
}

export const PROCESSING = ["echoCancellation", "noiseSuppression", "autoGainControl"] as const;
type Processing = (typeof PROCESSING)[number];

/** What the browser says it still does to the sound, and what it does not tell. */
export function processingOf(settings: Partial<Record<Processing, unknown>>): { on: Processing[]; unknown: Processing[] } {
  return {
    on: PROCESSING.filter((name) => settings[name] !== undefined && settings[name] !== false),
    unknown: PROCESSING.filter((name) => settings[name] === undefined),
  };
}

/** The samples as a WAV file of 32-bit floats, one channel. */
export function wavOf(pieces: readonly Float32Array[], rate: number): Blob {
  const frames = pieces.reduce((sum, piece) => sum + piece.length, 0);
  const header = new DataView(new ArrayBuffer(58));
  const word = (at: number, text: string) => { for (let i = 0; i < 4; i += 1) header.setUint8(at + i, text.charCodeAt(i)); };
  word(0, "RIFF"); header.setUint32(4, 50 + frames * 4, true); word(8, "WAVE");
  word(12, "fmt "); header.setUint32(16, 18, true);
  header.setUint16(20, 3, true);                 // IEEE float
  header.setUint16(22, 1, true);
  header.setUint32(24, rate, true); header.setUint32(28, rate * 4, true);
  header.setUint16(32, 4, true); header.setUint16(34, 32, true); header.setUint16(36, 0, true);
  word(38, "fact"); header.setUint32(42, 4, true); header.setUint32(46, frames, true);
  word(50, "data"); header.setUint32(54, frames * 4, true);
  const data = new DataView(new ArrayBuffer(frames * 4));
  let at = 0;
  for (const piece of pieces) for (const sample of piece) { data.setFloat32(at, sample, true); at += 4; }
  return new Blob([header.buffer, data.buffer], { type: "audio/wav" });
}

export interface Level { peak: number; rms: number }

export function levelOf(piece: Float32Array): Level {
  let peak = 0;
  let sum = 0;
  for (const sample of piece) {
    peak = Math.max(peak, Math.abs(sample));
    sum += sample * sample;
  }
  return { peak, rms: piece.length ? Math.sqrt(sum / piece.length) : 0 };
}

/** A level on the meter, 0 to 1: -60 dB and below is empty, full scale is full. */
export function meterOf(level: number): number {
  return level > 0 ? Math.max(0, Math.min(1, 1 + Math.log10(level) / 3)) : 0;
}

/** Samples missing for longer than this were lost, not merely late. */
const LOST_SECONDS = 0.5;
const START_SECONDS = 5;

export interface Take { wav: Blob; seconds: number; rate: number; lost: boolean }

export interface Listener {
  /** The first sound arrived: only now is anything recorded. */
  onStarted: () => void;
  onLevel: (level: Level, seconds: number) => void;
  /** It ended by itself: the longest clip ("limit", kept), or the microphone or page was interrupted (not kept). */
  onEnded: (why: "limit" | "interrupted") => void;
}

export interface Recorder {
  readonly rate: number;
  readonly microphone: string;
  readonly processing: ReturnType<typeof processingOf>;
  /** Stop and give what was recorded. */
  stop: () => Promise<Take>;
  /** Stop and forget it. */
  cancel: () => void;
}

function problemOf(error: unknown): MicrophoneProblem {
  return error instanceof MicrophoneProblem ? error : new MicrophoneProblem(error instanceof DOMException ? error.name : "other");
}

async function openMicrophone(): Promise<MediaStream> {
  if (!window.isSecureContext) throw new MicrophoneProblem("insecure");
  // Declared as always there, but older browsers have neither.
  const devices: MediaDevices | undefined = navigator.mediaDevices;
  if (typeof devices?.getUserMedia !== "function" || typeof AudioWorkletNode === "undefined") {
    throw new MicrophoneProblem("unsupported");
  }
  // Wishes, not demands: a browser that cannot turn one off still records, and processingOf says so.
  return devices.getUserMedia({
    audio: { echoCancellation: false, noiseSuppression: false, autoGainControl: false, channelCount: 1 },
  });
}

/** The microphone in an audio context at its own rate, so the browser converts nothing where that can be had. */
function listenTo(stream: MediaStream, rate: number | undefined): { context: AudioContext; source: MediaStreamAudioSourceNode } {
  for (const wanted of rate ? [rate, undefined] : [undefined]) {
    let context: AudioContext | null = null;
    try {
      context = wanted ? new AudioContext({ sampleRate: wanted }) : new AudioContext();
      return { context, source: context.createMediaStreamSource(stream) };
    } catch (error) {
      void context?.close();
      if (!wanted) throw error;
    }
  }
  throw new MicrophoneProblem("other");
}

/** Ask for the microphone and record from it until `stop`, `cancel` or `maxSeconds`. Rejects with MicrophoneProblem. */
export async function record(maxSeconds: number, listener: Listener): Promise<Recorder> {
  let stream: MediaStream | null = null;
  let context: AudioContext | null = null;
  let lock: WakeLockSentinel | null = null;
  let live = true;
  const release = () => {
    live = false;
    // The microphone is let go at once: a phone plays quietly, or not at all, while it is held.
    stream?.getTracks().forEach((track) => track.stop());
    if (context && context.state !== "closed") void context.close();
    void lock?.release().catch(() => undefined);
  };
  try {
    stream = await openMicrophone();
    const track = stream.getAudioTracks()[0];
    if (!track) throw new MicrophoneProblem("NotFoundError");
    const settings = track.getSettings();
    const made = listenTo(stream, settings.sampleRate);
    context = made.context;
    await context.audioWorklet.addModule(workletUrl);
    const node = new AudioWorkletNode(context, "clip-recorder");
    const rate = context.sampleRate;
    const pieces: Float32Array[] = [];
    let frames = 0;
    let first = 0;
    let last = 0;
    let finished: (() => void) | null = null;
    let ready = false;
    let broken = false;
    const end = (why: "limit" | "interrupted") => {
      if (!live || finished) return;
      if (ready) listener.onEnded(why);
      else broken = true;
    };
    node.port.onmessage = (event: MessageEvent<Float32Array | "done">) => {
      if (event.data === "done") {
        finished?.();
        return;
      }
      if (!live) return;
      const piece = event.data;
      last = performance.now();
      if (!pieces.length) {
        first = last - (piece.length / rate) * 1000;
        listener.onStarted();
      }
      pieces.push(piece);
      frames += piece.length;
      listener.onLevel(levelOf(piece), frames / rate);
      if (frames / rate >= maxSeconds) end("limit");
    };
    track.addEventListener("ended", () => end("interrupted"));
    track.addEventListener("mute", () => end("interrupted"));
    made.source.connect(node);
    node.connect(context.destination);  // silent; some browsers run only what leads to the speakers
    // A browser that will not start the sound never answers.
    await Promise.race([context.resume(), new Promise((_, reject) => {
      window.setTimeout(() => reject(new MicrophoneProblem("other")), START_SECONDS * 1000);
    })]);
    context.addEventListener("statechange", () => { if (context?.state !== "running") end("interrupted"); });
    if ("wakeLock" in navigator) {
      // A phone's screen would lock while its owner reads.
      void navigator.wakeLock.request("screen").then((held) => { if (live) lock = held; else void held.release(); },
                                                     () => undefined);
    }
    if (broken) throw new MicrophoneProblem("interrupted");
    ready = true;
    return {
      rate, microphone: track.label, processing: processingOf(settings), cancel: release,
      stop: async () => {
        // What is still on its way comes first; a stopped audio thread answers nothing, so do not wait long.
        await new Promise<void>((resolve) => {
          finished = resolve;
          node.port.postMessage("stop");
          window.setTimeout(resolve, 1000);
        });
        release();
        const seconds = frames / rate;
        return { wav: wavOf(pieces, rate), seconds, rate, lost: (last - first) / 1000 - seconds > LOST_SECONDS };
      },
    };
  } catch (error) {
    release();
    throw problemOf(error);
  }
}

// Recordings the server does not have yet ---------------------------------------------------------------------------

const unsent = new Map<string, Blob>();
let recording = false;

/** Phones and tabs ask before the page is left only while something would be lost (not on an iPhone: WebKit 219102). */
const askFirst = (event: BeforeUnloadEvent) => { event.preventDefault(); };
function guard(): void {
  window.removeEventListener("beforeunload", askFirst);
  if (recording || unsent.size) window.addEventListener("beforeunload", askFirst);
}

export function setRecording(now: boolean): void {
  recording = now;
  guard();
}

/** Kept outside the page's parts, so going to another view and back loses nothing. */
export const waiting = {
  get: (key: string) => unsent.get(key),
  keep: (key: string, wav: Blob) => { unsent.set(key, wav); guard(); },
  forget: (key: string) => { unsent.delete(key); guard(); },
};

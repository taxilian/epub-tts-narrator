// A person's own clips for a new shared voice (web/editor_surfaces.RecordingEditor): each text to read, with record,
// stop, listen and redo. A clip goes to the server as soon as it is recorded; until it has arrived it is kept here.
// Every word is the server's (renderer/cast_editors.py) but the buttons'.
import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { RecordingClip } from "./api.gen";
import { Asking, Leaving, useEdit } from "./editing";
import { Frame } from "./FlowDialog";
import type { OpenProps } from "./flows";
import { useNotify } from "./notices";
import { Problem } from "./Problem";
import { meterOf, MicrophoneProblem, record, setRecording, waiting, type Level, type Recorder } from "./recorder";

interface Active { position: number; stage: "asking" | "starting" | "recording" | "sending" }

const FULL = 0.99;
const SILENT = 0.0001;
/** This long without any sound, and the microphone is probably muted. */
const SILENT_SECONDS = 2;

function clock(seconds: number): string {
  return `${Math.floor(seconds / 60)}:${String(Math.floor(seconds) % 60).padStart(2, "0")}`;
}

export function RecordingEditor(props: OpenProps) {
  const view = useQuery({ queryKey: ["recording", props.surface], queryFn: () => api.recordingView(props.surface) });
  const data = view.data;
  const { edit, error, setError, player } = useEdit(props.surface);
  const notify = useNotify();
  const [active, setActive] = useState<Active | null>(null);
  const [seconds, setSeconds] = useState(0);
  const [hint, setHint] = useState("");
  const [about, setAbout] = useState<{ microphone: string; notes: string[] } | null>(null);
  const [typing, setTyping] = useState<{ position: number; text: string } | null>(null);
  /** The clip an error is about: said beside it, since the foot of this dialog is out of sight on a phone. */
  const [at, setAt] = useState<number | null>(null);
  const [asking, setAsking] = useState(false);
  const [leaving, setLeaving] = useState(false);
  const recorder = useRef<Recorder | null>(null);
  const bar = useRef<HTMLDivElement | null>(null);
  const gone = useRef(false);

  useEffect(() => {
    gone.current = false;
    return () => {
      gone.current = true;
      recorder.current?.cancel();
      recorder.current = null;
      setRecording(false);
    };
  }, []);

  if (!data) {
    return <Frame title={props.title} help="" error={null} wide onCancel={props.onClose}>
      {view.isError && <Problem error={view.error} />}
    </Frame>;
  }
  const words = (code: string) => data.microphone[code] ?? data.microphone.other ?? "";
  const keyOf = (position: number) => `${data.recording_id}:${position}`;
  const unsent = data.clips.filter((clip) => waiting.get(keyOf(clip.position)));

  const send = (position: number, audio: Blob, recorded: boolean) => {
    setAt(position);
    setActive({ position, stage: "sending" });
    return api.sendRecording(props.surface, position, audio).then((result) => {
      waiting.forget(keyOf(position));
      if (!result.ok) setError(result.error);
    }, (problem: unknown) => {
      const why = problem instanceof Error ? problem.message : "";
      setError(recorded ? words("unsent") : why || "Not sent");
    }).finally(() => { if (!gone.current) setActive(null); });
  };

  const finish = async (position: number, why: "stop" | "limit" | "interrupted") => {
    const running = recorder.current;
    if (!running) return;
    recorder.current = null;
    if (why === "interrupted") {
      running.cancel();
      setRecording(false);
      setActive(null);
      setError(words("interrupted"));
      return;
    }
    const take = await running.stop();
    waiting.keep(keyOf(position), take.wav);
    setRecording(false);
    if (why === "limit") notify(words("limit"), "warning");
    if (take.lost) notify(words("lost"), "warning");
    await send(position, take.wav, true);
  };

  const begin = async (position: number) => {
    player.stop();
    setAt(position);
    setError(null);
    setSeconds(0);
    setHint("");
    setActive({ position, stage: "asking" });
    let heard = 0;       // when a sound last arrived, in the clip's own seconds
    let loud = -10;
    const show = (level: Level, at: number) => {
      if (bar.current) bar.current.style.width = `${Math.round(meterOf(level.rms) * 100)}%`;
      if (level.peak > SILENT) heard = at;
      if (level.peak >= FULL) loud = at;
      setSeconds(Math.floor(at));
      setHint(at - loud < 2 ? words("loud") : at - heard > SILENT_SECONDS ? words("silent") : "");
    };
    try {
      const running = await record(data.max_seconds, {
        onStarted: () => setActive({ position, stage: "recording" }), onLevel: show,
        onEnded: (why) => void finish(position, why),
      });
      if (gone.current) {
        running.cancel();
        return;
      }
      recorder.current = running;
      setRecording(true);
      const named = (names: readonly string[], joined: string) => names.map((name) => data.processing.names[name] ?? name).join(joined);
      const { on, unknown } = running.processing;
      setAbout({
        microphone: `${running.microphone || "The microphone"}, ${running.rate / 1000} kHz`,
        notes: [...(on.length ? [data.processing.on.replace("{names}", named(on, " and "))] : []),
                ...(unknown.length ? [data.processing.unknown.replace("{names}", named(unknown, " or "))] : [])],
      });
      setActive((now) => now?.stage === "asking" ? { position, stage: "starting" } : now);
    } catch (problem) {
      if (gone.current) return;
      setActive(null);
      setError(words(problem instanceof MicrophoneProblem ? problem.code : "other"));
    }
  };

  const save = () => {
    setAt(null);
    if (active || unsent.length) setError(unsent.length ? words("unsent") : null);
    else if (!data.savable) setError(data.nothing);
    else if (data.save_question) setAsking(true);
    else props.onAnswer("save");
  };
  const cancel = () => {
    if (active || typing || asking || leaving) return;
    if (data.begun || unsent.length) setLeaving(true);
    else props.onClose();
  };
  const leave = (discard: boolean) => {
    data.clips.forEach((clip) => waiting.forget(keyOf(clip.position)));
    player.stop();
    if (discard) void edit("discard").then(props.onClose);
    else props.onClose();
  };
  const keep = () => {
    if (typing) void edit("set_text", { position: typing.position, text: typing.text }).then((ok) => { if (ok) setTyping(null); });
  };

  const buttons = (clip: RecordingClip) => {
    const left = waiting.get(keyOf(clip.position));
    if (active?.position === clip.position) {
      if (active.stage === "sending") return <p role="status">{words("sending")}</p>;
      if (active.stage !== "recording") return <p role="status">{words("waiting")}</p>;
      return (
        <div className="recording-now">
          <button type="button" className="record-stop" autoFocus onClick={() => void finish(clip.position, "stop")}>Stop</button>
          <span className="record-time" role="timer">{clock(seconds)}</span>
          <div className="level" role="presentation"><div ref={bar} /></div>
          <span className="tone-warn" role="status">{hint}</span>
        </div>
      );
    }
    return (
      <div className="buttons left">
        {left ? (
          <>
            <button type="button" disabled={!!active} onClick={() => { setError(null); void send(clip.position, left, true); }}>Send again</button>
            <SaveHere audio={left} name={`${clip.name} of ${props.title}.wav`} />
          </>
        ) : clip.recorded && (
          <button type="button" disabled={!!active} onClick={() => { setAt(clip.position); void edit("listen", { position: clip.position }, clip.name); }}>Listen</button>
        )}
        <button type="button" className={clip.recorded || left ? "" : "primary"} disabled={!!active} onClick={() => void begin(clip.position)}>
          {clip.recorded || left ? "Record again" : "Record"}</button>
        <button type="button" disabled={!!active} onClick={() => { setAt(clip.position); setTyping({ position: clip.position, text: clip.text }); }}>Change the text</button>
        <label className={`button file-button${active ? " off" : ""}`} title={data.file_help}>
          Use a file
          <input type="file" accept="audio/*,.wav,.flac,.aif,.aiff,.m4a" className="visually-hidden" disabled={!!active}
                 onChange={(event) => {
                   const file = event.target.files?.[0];
                   event.target.value = "";
                   if (!file) return;
                   setError(null);
                   waiting.forget(keyOf(clip.position));
                   void send(clip.position, file, false);
                 }} />
        </label>
        {clip.recorded && <button type="button" disabled={!!active}
                                  onClick={() => { player.stop(); void edit("remove", { position: clip.position }); }}>Remove</button>}
      </div>
    );
  };

  return (
    <Frame title={props.title} help="" error={at === null ? error : null} wide onCancel={cancel}>
      <p className="lead">{data.note} {data.tip}</p>
      <ul className="recording-clips">
        {data.clips.map((clip) => (
          <li key={clip.position} className={active?.position === clip.position ? "chosen" : undefined}>
            <strong>{clip.name}</strong> <span className={clip.recorded ? "tone-ok" : "quiet"}>{clip.state}</span>
            {typing?.position === clip.position ? (
              <>
                <textarea className="text" autoFocus rows={5} value={typing.text} aria-label={clip.edit_title}
                          onChange={(event) => setTyping({ position: clip.position, text: event.target.value })} />
                <div className="buttons left">
                  <button type="button" onClick={keep}>Keep</button>
                  <button type="button" onClick={() => { setTyping(null); setError(null); }}>Cancel</button>
                </div>
              </>
            ) : (
              <>
                <p className="read-aloud">{clip.text}</p>
                {clip.warnings.map((warning) => <p key={warning} className="tone-caution">{warning}</p>)}
                {clip.said && <p className={clip.differs ? "tone-caution" : "tone-ok"}>{clip.said}</p>}
                {buttons(clip)}
              </>
            )}
            {error && at === clip.position && <p className="dialog-error" role="alert">{error}</p>}
          </li>
        ))}
      </ul>
      {data.together.map((warning) => <p key={warning} className="tone-caution">{warning}</p>)}
      {about && <p className="quiet">{about.microphone}</p>}
      {about?.notes.map((note) => <p key={note} className="tone-caution">{note}</p>)}
      <p className="quiet">{data.kept}</p>
      <div className="buttons">
        {data.savable && <button type="button" disabled={!!active}
                                 onClick={() => { setAt(null); void edit("check").then((ok) => { if (ok) notify(data.checking); }); }}>Check the words</button>}
        <span className="spacer" />
        <button type="button" className={data.savable ? "primary" : ""} disabled={!!active || !!typing} onClick={save}>Save the voice</button>
        <button type="button" disabled={!!active || !!typing} onClick={cancel}>Close</button>
      </div>
      {asking && <Asking title={data.save_title} words={data.save_question} onYes={() => props.onAnswer("save")}
                         onNo={() => setAsking(false)} />}
      {leaving && <Leaving words={unsent.length ? words("unsent") : data.leaving} save={data.keep}
                           onSave={() => { if (unsent.length) setLeaving(false); else leave(false); }}
                           onDiscard={() => leave(true)} onStay={() => setLeaving(false)} />}
    </Frame>
  );
}

/** A recording that will not go through can still be saved on this device, and used as a file later. */
function SaveHere({ audio, name }: { audio: Blob; name: string }) {
  const [url, setUrl] = useState<string>();
  useEffect(() => {
    const made = URL.createObjectURL(audio);
    setUrl(made);
    return () => URL.revokeObjectURL(made);
  }, [audio]);
  return <a className="button" href={url} download={name}>Save it on this device</a>;
}

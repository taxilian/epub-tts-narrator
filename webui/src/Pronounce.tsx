// pronounce and the pronunciation listening queue (web/pronounce_surface.py, hosted by their job): the tool's
// loop runs on the server as on the terminal; this page offers its actions, asks what one needs, and plays the
// words it asks to play, telling the server when each ends. Every word is the server's.
import { useCallback, useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api } from "./api";
import type { FlowAsk, PronounceNeeds, PronounceSnapshot } from "./api.gen";
import { FlowDialog } from "./FlowDialog";
import { modalOpen } from "./flows";
import { useNotify } from "./notices";
import { isTyping, usePlayer } from "./player";
import { Problem } from "./Problem";

export function PronounceView({ surface, onClosed }: { surface: string; onClosed: () => void }) {
  const view = useQuery({ queryKey: ["pronounce", surface], queryFn: () => api.pronounceView(surface) });
  if (view.isError) return <Problem error={view.error} />;
  if (!view.data) return <p className="quiet">Starting…</p>;
  return <PronouncePage data={view.data} onClosed={onClosed} />;
}

interface Asking {
  key: string;
  number: number | null;
  ask: FlowAsk;
}

/** A question the flow dialogs draw, made from what the action needs. */
function question(needs: PronounceNeeds, error: string | null = null): FlowAsk | null {
  if (needs.kind === "typed") {
    return { kind: "text", ask_id: "typed", title: needs.title, help: needs.help, error, initial: needs.value,
             limit: null, single_line: true };
  }
  if (needs.kind === "parts") {
    return { kind: "multi", ask_id: "parts", title: needs.title, help: "", error,
             options: needs.options.map((option) => ({ ...option, detail: "", disabled: false })),
             selected: needs.selected, minimum: 1, order: "options", too_few: needs.too_few, none: [] };
  }
  return null;
}

function PronouncePage({ data, onClosed }: { data: PronounceSnapshot; onClosed: () => void }) {
  const surface = data.surface_id;
  const notify = useNotify();
  const player = usePlayer();
  const queueMode = data.kind === "queue";
  const [asking, setAsking] = useState<Asking | null>(null);
  const [chosen, setChosen] = useState<number | null>(null);
  const [detail, setDetail] = useState<{ text: string; tone: string }[]>([]);
  const played = useRef<string | null>(null);
  const highlighted = chosen ?? data.highlighted;

  // A word the tool asks to play: play it here, and say when it ended or was stopped.
  useEffect(() => {
    const playing = data.playing;
    if (!playing || played.current === playing.id) return;
    played.current = playing.id;
    if (!playing.audio) {
      void api.pronouncePlayed(surface, playing.id, "failed");
      notify("This word's audio is outside the library, so it cannot play here", "warning");
      return;
    }
    player.play([{ audio: playing.audio, label: playing.title }],
                (how) => void api.pronouncePlayed(surface, playing.id, how === "ended" ? "finished" : "stopped"));
  }, [data.playing, notify, player, surface]);

  // A walk that stopped moves the highlight to where listening resumes (the server says where).
  useEffect(() => { setChosen(null); }, [data.highlighted]);

  useEffect(() => {
    if (!queueMode || highlighted === null) return;
    api.queueDetail(surface, highlighted).then((answer) => setDetail(answer.lines), () => setDetail([]));
  }, [queueMode, highlighted, surface, data.version.counter]);

  const send = useCallback((key: string, value: string | string[] | null, number: number | null) => {
    api.pronounceAct(surface, key, value, number).then(() => setAsking(null), (error: unknown) => {
      const message = error instanceof Error ? error.message : "Not done";
      // A reading the tool would refuse keeps the box open with the reason, as the terminal does.
      setAsking((current) => current ? { ...current, ask: { ...current.ask, error: message } } : null);
      if (!asking) notify(message, "warning");
    });
  }, [asking, notify, surface]);

  const act = useCallback((key: string) => {
    const number = queueMode ? highlighted : null;
    api.pronounceNeeds(surface, key, number).then((needs) => {
      const ask = question(needs);
      if (ask) setAsking({ key, number, ask });
      else send(key, null, number);
    }, (error: unknown) => notify(error instanceof Error ? error.message : "Not done", "error"));
  }, [highlighted, notify, queueMode, send, surface]);

  const interrupt = useCallback(() => {
    player.stop();
    void api.pronounceInterrupt(surface);
  }, [player, surface]);

  const close = (now: boolean) => {
    api.closeScreen(surface, now).then((answer) => {
      if (answer.closed) {
        onClosed();
        return;
      }
      if (window.confirm(`${answer.running.join("; ")}. Quit now? The step in progress is lost; every choice already `
                         + "saved stays.")) close(true);
    }, (error: unknown) => notify(error instanceof Error ? error.message : "Not closed", "error"));
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || isTyping(event.target)) return;
      if (event.key === data.speed_key) { event.preventDefault(); player.toggleSpeed(); return; }
      // While a word plays or in the pause after it, any key interrupts (the queue); Space stops it (pronounce).
      if (!data.waiting) {
        if (queueMode || event.key === " ") { event.preventDefault(); interrupt(); }
        if (event.key === "q" || event.key === "Escape") close(false);
        return;
      }
      if (event.key === " ") { event.preventDefault(); interrupt(); return; }
      if (event.key === "Escape") { event.preventDefault(); act("q"); return; }
      if (queueMode && (event.key === "ArrowDown" || event.key === "j" || event.key === "ArrowUp" || event.key === "k")) {
        event.preventDefault();
        const index = data.rows.findIndex((row) => row.number === highlighted)
          + (event.key === "ArrowDown" || event.key === "j" ? 1 : -1);
        const next = data.rows[Math.max(0, Math.min(data.rows.length - 1, index))];
        if (next) setChosen(next.number);
        return;
      }
      if (queueMode && event.key === "Enter") { event.preventDefault(); act("play"); return; }
      const key = event.key === "O" ? "o all" : event.key.toLowerCase();
      if (data.actions.some((action) => action.key === key)) {
        event.preventDefault();
        act(key);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <section className="pronounce">
      <header className="cast-head">
        <h2>{data.heading}</h2>
        <span className="spacer" />
        <span className="quiet">{player.speed}x</span>
        {!data.ended && <button type="button" onClick={() => close(false)}>Quit</button>}
      </header>
      <div className="pron-body">
        <div className="pron-main">
          {queueMode ? (
            <ul className="queue-entries">
              {data.rows.map((row) => (
                <li key={row.number} className={row.number === highlighted ? "chosen" : undefined}
                    onClick={() => setChosen(row.number)} onDoubleClick={() => act("play")}>
                  <span className="queued">{row.queued ? "● " : "  "}</span>
                  {row.number}. <strong>{row.word}</strong> <span className="quiet">— {row.description}</span>
                  {row.error && <span className="tone-fail"> audio unavailable</span>}
                  {row.conflict && <span className="tone-warn"> capitalization differs</span>}
                </li>
              ))}
            </ul>
          ) : data.define ? (
            <>
              <div className="pron-box">
                <span className="quiet">Reading </span>
                {data.define.say_as ? <><span className="quiet">said as </span><strong>{data.define.say_as}</strong></>
                  : <strong>{data.define.reading}</strong>}
                {data.define.respelling && <em>   say it like {data.define.respelling}</em>}
                <div><span className="quiet">Applies to </span>{data.define.applies}</div>
                {data.define.forms.map((form) => (
                  <div key={form.label}><span className="quiet">{form.label} </span>{form.word} → {form.value}</div>
                ))}
              </div>
              <div className="pron-box">
                <div className="quiet">Test sentence</div>
                {data.define.sentence.map((piece, index) => piece.marked
                  ? <mark key={index}>{piece.text}</mark> : <span key={index}>{piece.text}</span>)}
              </div>
            </>
          ) : data.tag ? (
            <>
              <div className="pron-box"><strong>{data.tag.question}</strong><div className="quiet">{data.tag.label}</div></div>
              <div className="pron-box">{data.tag.before}<mark>{data.tag.word}</mark>{data.tag.after}</div>
            </>
          ) : null}
          {data.status && <div className="pron-status" role="status">{data.status}</div>}
          {data.ended && <p className="quiet">Finished; the command is ending.</p>}
        </div>
        <div className="pron-actions">
          {queueMode && (
            <div className="pron-box">
              {detail.map((line, index) => <div key={index} className={line.tone ? `tone-${line.tone}` : undefined}>{line.text}</div>)}
            </div>
          )}
          {data.actions.map((action) => (
            <button key={action.key || "keep"} type="button" className="action" disabled={!data.waiting}
                    onClick={() => act(action.key)}>{action.label}</button>
          ))}
        </div>
      </div>
      <div className="log">
        {data.lines.map((line) => <div key={line.seq} className="line">{line.text}</div>)}
      </div>
      <p className="quiet">{data.help}{data.help && " · "}Space stops audio · {data.speed_key} speed ({player.speed}x)</p>
      {asking && (
        <FlowDialog ask={asking.ask} onCancel={() => setAsking(null)}
                    onAnswer={(value) => {
                      if (typeof value === "string" || Array.isArray(value)) send(asking.key, value, asking.number);
                    }} />
      )}
    </section>
  );
}

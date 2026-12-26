// A book's accent plan (web/accent_surface.py), at /book/accents and, showing one character's place, /book/accents/mara.
// It belongs to the book's open cast, as the terminal's `v` does: one plan, kept while going between the two pages,
// each character with its voice to hear and one tap from its page there. (`accents BOOK` run as a command has a plan
// of its own; leaving that one asks save/discard/stay, the `leave` flow.) Every action is the terminal's accent flow.
import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type AccentTarget, type OwnAccent } from "./api";
import type { AccentMember, AccentPickerRow, AccentsSnapshot, FlowRow, LibraryBook } from "./api.gen";
import { matches, touch } from "./FlowDialog";
import { FlowButtons, flowForKey, modalOpen, useFlowRunner, type OpenProps } from "./flows";
import { useNotify } from "./notices";
import { Pieces, toneClass } from "./pieces";
import { isTyping, tracksOf, usePlayer } from "./player";
import { InTheWay } from "./InTheWay";
import { Problem } from "./Problem";
import { navigate, viewHref } from "./route";

const PICKERS = { accent_picker: (props: OpenProps) => <AccentPicker {...props} /> };

interface AccentsProps {
  surface: string;
  /** The character in the address, by its name there (as the cast's). */
  item: string | null;
  book: LibraryBook | null;
  onClosed: () => void;
}

/** The plan of the book's open cast: opened on the first visit, then the same one. */
export function AccentsBesideCast({ cast, item, book }: { cast: string; item: string | null; book: LibraryBook }) {
  const beside = useQuery({ queryKey: ["accents-beside", cast], queryFn: () => api.accentsBeside(cast),
                            staleTime: 0, gcTime: 0, retry: false });
  if (beside.isError) {
    return (
      <>
        <InTheWay error={beside.error} />
        <p><button type="button" className="primary" onClick={() => void beside.refetch()}>Try again</button></p>
      </>
    );
  }
  if (!beside.data) return <p className="quiet" role="status">Reading the accent plan…</p>;
  return <AccentsView surface={beside.data.surface_id} item={item} book={book} onClosed={() => undefined} />;
}

export function AccentsView(props: AccentsProps) {
  const view = useQuery({ queryKey: ["accents", props.surface], queryFn: () => api.accentsView(props.surface) });
  if (view.isError) return <Problem error={view.error} />;
  if (!view.data) return <p className="quiet">Reading the accent plan…</p>;
  return <AccentsPage {...props} data={view.data} />;
}

function AccentsPage({ data, item, book, onClosed }: AccentsProps & { data: AccentsSnapshot }) {
  const surface = data.surface_id;
  const notify = useNotify();
  const player = usePlayer();
  const beside = data.beside !== null;             // the open cast's plan: nothing to close or leave here
  const [groupKey, setGroupKey] = useState<string | null>(null);
  const [voiceId, setVoiceId] = useState<string | null>(null);
  const [focus, setFocus] = useState<"groups" | "members">("groups");
  const leaving = useRef(false);
  const runner = useFlowRunner(surface, data.version, {
    opens: PICKERS,
    onResult: (flow, result) => {
      if (flow === "leave" && result.ok) close(true);
      if (flow === "leave") leaving.current = false;
    },
  });
  const { start } = runner;
  const place = item ? data.places[item] : undefined;  // the group of the character in the address
  const current = data.groups.find((group) => group.key === (groupKey ?? place)) ?? data.groups[0] ?? null;
  const detail = useQuery({
    queryKey: ["accent-group", surface, current?.key ?? "", data.drawn, data.version.counter],
    queryFn: () => api.accentGroup(surface, current?.key ?? null),
    placeholderData: (previous) => previous,
  });
  const members = detail.data?.members ?? [];
  const member = members.find((one) => one.voice_id === voiceId)
    ?? (voiceId === null && item ? members.find((one) => one.voice?.slug === item) : undefined) ?? null;
  const flows = detail.data?.flows ?? data.flows;
  // A new address shows its character, wherever the person was looking.
  useEffect(() => { setGroupKey(null); setVoiceId(null); if (item) setFocus("members"); }, [item]);
  const target = (): AccentTarget => ({ group: current?.key ?? null,
                                        voice_id: focus === "members" ? member?.voice_id ?? null : null });

  const close = (now: boolean) => {
    api.closeScreen(surface, now).then((answer) => {
      if (answer.closed) onClosed();
      else if (window.confirm(`${answer.running.join("; ")}. Quit now? Its answer is not kept.`)) close(true);
    }, (error: unknown) => notify(error instanceof Error ? error.message : "Not closed", "error"));
  };
  const leave = () => {
    if (leaving.current || runner.running) return;
    leaving.current = true;
    start("leave", target());
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || isTyping(event.target) || runner.running) return;
      if (event.key === "Tab") {
        event.preventDefault();
        setFocus(focus === "groups" ? "members" : "groups");
        return;
      }
      const move = event.key === "ArrowDown" || event.key === "j" ? 1 : event.key === "ArrowUp" || event.key === "k" ? -1 : 0;
      if (move !== 0) {
        event.preventDefault();
        if (focus === "groups") {
          const index = data.groups.findIndex((group) => group.key === current?.key) + move;
          const next = data.groups[Math.max(0, Math.min(data.groups.length - 1, index))];
          if (next) setGroupKey(next.key);
        } else {
          const index = members.findIndex((one) => one.voice_id === member?.voice_id) + move;
          const next = members[Math.max(0, Math.min(members.length - 1, index))];
          if (next) setVoiceId(next.voice_id);
        }
        return;
      }
      if (beside && book && event.key === "v") {
        event.preventDefault();
        navigate(viewHref(book.slug, "cast"));
        return;
      }
      if (!beside && (event.key === "q" || event.key === "Escape")) {
        event.preventDefault();
        leave();
        return;
      }
      const flow = flowForKey(flows, event);
      if (flow) {
        event.preventDefault();
        start(flow.id, target());
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  const of = (scope: string) => flows.filter((flow) => flow.menu && flow.scope === scope);
  const saving = data.flows.filter((flow) => data.dirty && flow.available && (flow.id === "save" || flow.id === "discard"));
  const move = flows.find((flow) => flow.id === "move" && flow.available);
  const first = data.first ? data.flows.find((flow) => flow.id === data.first) : undefined;
  const latest = data.log[data.log.length - 1];
  return (
    <section className="accents" aria-label="Accents">
      <header className="page-head">
        <h1>Accents</h1>
        <span className="quiet">{data.status}</span>
        <span className="spacer" />
        {!first && <FlowButtons flows={of("plan").filter((flow) => flow.id !== "save" || !beside)} onStart={(flow) => start(flow, target())} />}
        {!beside && <button type="button" className="small" onClick={leave}
                            title="Leave the plan; unsaved changes are asked about">Close</button>}
      </header>
      {data.busy.length > 0 && <div className="banner busy-banner" role="status">{data.busy.join("; ")}</div>}
      {beside && saving.length > 0 && (
        <div className="banner strip" role="status">
          <span>Changes to this plan are not saved: the cast still uses the saved accents.</span>
          {saving.map((flow) => (
            <button key={flow.id} type="button" className={flow.id === "save" ? "primary" : undefined} title={flow.help}
                    onClick={() => start(flow.id, target())}>{flow.label}</button>
          ))}
        </div>
      )}
      {first && data.busy.length === 0 && (
        <div className="callout">
          <p>No accents are planned for this book yet. {first.help}; nothing is asked of it until you do.</p>
          <button type="button" className="primary" onClick={() => start(first.id, target())}>{first.label}</button>
        </div>
      )}
      <div className="accents-main">
        <ul className="accent-groups">
          {data.groups.map((group) => {
            const [accent = [], origin = [], count = []] = group.cells;
            return (
              <li key={group.key}>
                <button type="button" className={group.key === current?.key ? "chosen" : undefined}
                        aria-pressed={group.key === current?.key}
                        onClick={() => { setGroupKey(group.key); setFocus("groups"); }}>
                  <span className="accent-name"><Pieces pieces={accent} /></span>
                  <span className="accent-count quiet"><Pieces pieces={count} /></span>
                  <span className="accent-origin quiet"><Pieces pieces={origin} /></span>
                </button>
              </li>
            );
          })}
        </ul>
        <div className="accent-detail">
          <FlowButtons flows={of("group").filter((flow) => flow.available)} onStart={(flow) => start(flow, target())} />
          {(detail.data?.lines ?? []).map((line, index) => <p key={index}><Pieces pieces={line} /></p>)}
          <ul className="accent-members">
            {members.map((one) => (
              <Member key={one.voice_id} member={one} move={move} chosen={one.voice_id === member?.voice_id && focus === "members"}
                      page={book && one.voice ? viewHref(book.slug, "cast", one.voice.slug) : null}
                      onChoose={() => { setVoiceId(one.voice_id); setFocus("members"); }}
                      onPlay={() => { if (one.voice) player.play(tracksOf(one.voice.audio, one.label)); }}
                      onMove={(flow) => {
                        setVoiceId(one.voice_id);
                        setFocus("members");
                        start(flow, { group: current?.key ?? null, voice_id: one.voice_id });
                      }} />
            ))}
          </ul>
        </div>
      </div>
      {(data.log.length > 0 || data.jobs.length > 0) && (
        <details className="done-here">
          <summary>What was done here <span className="quiet">{latest?.text}</span></summary>
          {data.jobs.map((job) => (
            <div key={job.job_id} className={job.error ? "tone-fail" : undefined}>
              {job.label}: {job.state}{job.error ? `: ${job.error}` : ""}
            </div>
          ))}
          {data.log.map((line) => <div key={line.seq} className={line.severity === "error" ? "tone-fail" : undefined}>{line.text}</div>)}
        </details>
      )}
      {runner.element}
    </section>
  );
}

/** A character of the group: its voice to hear, its page in the cast, and moving it to another accent. */
function Member({ member, move, chosen, page, onChoose, onPlay, onMove }: {
  member: AccentMember; move: FlowRow | undefined; chosen: boolean; page: string | null;
  onChoose: () => void; onPlay: () => void; onMove: (flow: string) => void;
}) {
  const { voice } = member;
  return (
    <li className={[chosen ? "chosen" : "", toneClass(member.tone) ?? ""].join(" ").trim() || undefined} onClick={onChoose}>
      {voice && <button type="button" className="play" disabled={voice.audio.length === 0} onClick={onPlay}
                        aria-label={`Play ${member.label}`} title={voice.audio.length ? "Play this voice" : "No recording yet"}>▶</button>}
      <div className="member-words">
        <strong>{member.label}</strong>
        {voice && <span className={`status status-${voice.status.replace(/ /g, "-")}`}>{voice.status}</span>}
        <div className="quiet">{member.about}</div>
      </div>
      <span className="member-actions">
        {page && <a className="button small" href={page}>Voice</a>}
        {move && <button type="button" className="small" title={move.help} onClick={() => onMove(move.id)}>{move.label}</button>}
      </span>
    </li>
  );
}

/** The accent list a flow opens (accent_picker): filter as you type; Enter chooses; a filter matching nothing
 * (or the last row) types an accent of your own starting from what was typed. */
function AccentPicker({ surface, title, onAnswer, onClose }: OpenProps) {
  const view = useQuery({ queryKey: ["accent-picker", surface], queryFn: () => api.accentPicker(surface) });
  const [typed, setTyped] = useState("");
  const [chosen, setChosen] = useState(0);
  const rows = view.data?.rows ?? [];
  const shown: AccentPickerRow[] = useMemo(
    () => rows.filter((row) => !typed || row.search === "" || matches(row.search, typed)), [rows, typed]);
  const own = shown.find((row) => row.value === view.data?.own);
  const choose = (row: AccentPickerRow | undefined) => {
    if (!row) return;
    const answer: string | OwnAccent = row.value === view.data?.own ? { own: typed || view.data.typed_default } : row.value;
    onAnswer(answer);
  };
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        setChosen(Math.max(0, Math.min(shown.length - 1, chosen + (event.key === "ArrowDown" ? 1 : -1))));
      } else if (event.key === "Enter") {
        event.preventDefault();
        choose(shown[chosen] ?? own);
      } else if (event.key === "Escape") {
        event.preventDefault();
        onClose();
      }
    };
    window.addEventListener("keydown", onKey, true);
    return () => window.removeEventListener("keydown", onKey, true);
  });
  let family = "";
  return (
    <div className="modal" role="dialog" aria-modal="true" aria-label={title}>
      <div className="dialog wide">
        <h2>{title}</h2>
        {view.isError && <Problem error={view.error} />}
        <input className="filter" autoFocus={!touch()} value={typed} aria-label="Filter"
               onChange={(event) => { setTyped(event.target.value); setChosen(0); }} />
        <ul className="picker-list">
          {shown.map((row, index) => {
            const heading = !typed && row.family && row.family !== family;
            if (row.family) family = row.family;
            return [
              heading ? <li key={`h-${row.family}`} className="family">{row.family}</li> : null,
              <li key={row.value} className={index === chosen ? "chosen" : undefined} onClick={() => choose(row)}
                  onMouseEnter={() => setChosen(index)}>
                <Pieces pieces={typed ? row.label : row.grouped} />
              </li>,
            ];
          })}
        </ul>
        <div className="quiet dialog-help">{view.data?.help ?? ""}</div>
        <div className="buttons"><button type="button" onClick={onClose}>Cancel</button></div>
      </div>
    </div>
  );
}

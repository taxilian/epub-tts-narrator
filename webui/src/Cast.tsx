// A book's cast (web/cast_surface.py, hosted by its `cast BOOK` job): every voice on the left, the chosen one's page on
// the right; on a phone one or the other, each voice with its own address (/book/cast/mara). Every action is the
// terminal's cast flow with its own words; the keys work here too, but every action has a button.
import { useCallback, useEffect, useMemo, useState, type ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type CastTarget } from "./api";
import type { CastDetail, CastJob, CastRow, CastSnapshot, CastTake, CastVoice, FlowResult, FlowRow, LibraryBook } from "./api.gen";
import { useFollowNewest } from "./follow";
import { FlowButtons, flowForKey, modalOpen, useFlowRunner } from "./flows";
import { EDITORS } from "./Editors";
import { useNotify } from "./notices";
import { isTyping, tracksOf, usePlayer } from "./player";
import { Problem } from "./Problem";
import { useRemembered } from "./remembered";
import { navigate, viewHref } from "./route";
import { takeLines } from "./tryLines";
import { Log } from "./Log";

interface CastProps {
  surface: string;
  /** The voice in the address, by its name there. */
  item: string | null;
  /** The book whose page this is; none on the activity page, where the address stays as it is. */
  book: LibraryBook | null;
  onClosed: () => void;
}

export function CastView(props: CastProps) {
  const cast = useQuery({ queryKey: ["cast", props.surface], queryFn: () => api.castView(props.surface) });
  if (cast.isError) return <Problem error={cast.error} />;
  if (!cast.data) return <p className="quiet" role="status">Reading the cast…</p>;
  return <CastPage {...props} data={cast.data} />;
}

type Focus = "voices" | "takes" | "jobs";

/** Room for the list and a voice beside each other (styles.css draws them so from the same width). */
const sideBySide = () => window.matchMedia("(min-width: 821px)").matches;

function CastPage({ surface, item, book, data, onClosed }: CastProps & { data: CastSnapshot }) {
  const notify = useNotify();
  const player = usePlayer();
  const onResult = useCallback((_flow: string, result: FlowResult) => {
    if (result.page) navigate(viewHref(result.page, "cast"));
  }, []);
  const runner = useFlowRunner(surface, data.version, { opens: EDITORS, onResult });
  const start = (flow: string, on: CastTarget) => {
    // The accent plan is the book's own page, beside this one: the same plan, kept while going between them.
    if (flow === "accents" && book) navigate(viewHref(book.slug, "accents"));
    else runner.start(flow, on);
  };
  const [here, setHere] = useState<string | null>(null);      // the voice chosen where the address stays
  const [last, setLast] = useRemembered(`voice:${book?.slug ?? ""}`);
  const [takeId, setTakeId] = useState<string | null>(null);
  const [jobId, setJobId] = useState<string | null>(null);
  const followJobs = useFollowNewest(data.jobs[data.jobs.length - 1]?.job_id);
  const [focus, setFocus] = useState<Focus>("voices");
  const [text, setText] = useState(data.filter.text);

  const rows = data.rows;
  const chosen = book ? item : here;
  // The voice last shown, kept as its name in the address and its ID: a rename changes the name, and the cast opens
  // again after one.
  const [lastName, lastId] = last?.split(" ") ?? [];
  const kept = lastId !== undefined && Object.values(data.slugs).includes(lastId) ? lastId : null;
  const named = chosen === null ? null : data.slugs[chosen] ?? null;
  const voiceId = named ?? kept ?? rows[0]?.voice_id ?? null;
  useEffect(() => {
    if (chosen === null) return;
    if (named !== null) {
      setLast(`${chosen} ${named}`);
      return;
    }
    // Nothing is called that (any more): the address of the voice that was, else the list.
    const now = kept !== null && lastName === chosen ? slugOf(data, kept) : null;
    // One shown here until now was removed by the person looking at it: no news to them.
    if (now === null && lastName !== chosen) notify(`This cast has no voice called “${chosen}”`, "warning");
    if (book) navigate(viewHref(book.slug, "cast", now), { replace: true });
    else setHere(now);
  }, [chosen, named, lastName, kept, data, book, setLast, notify]);
  const voice = useQuery({
    queryKey: ["cast-voice", surface, voiceId ?? "", data.drawn, data.version.counter],
    queryFn: () => api.castVoice(surface, voiceId ?? ""),
    enabled: voiceId !== null,
    placeholderData: (previous) => previous,
  });
  const shown = voice.data && voice.data.voice_id === voiceId ? voice.data : null;
  const take = shown?.takes.find((one) => one.take === takeId) ?? null;

  const choose = (row: Pick<CastRow, "slug">) => {
    setTakeId(null);
    if (book) navigate(viewHref(book.slug, "cast", row.slug), { replace: sideBySide() });
    else setHere(row.slug);
  };
  const toList = () => {
    if (book) navigate(viewHref(book.slug, "cast"));
    else setHere(null);
  };

  const target = (over: Partial<CastTarget> = {}): CastTarget => ({
    voice_id: voiceId, take: focus === "takes" ? take?.take ?? null : null, job: focus === "jobs" ? jobId : null, ...over,
  });
  const castFlows = data.flows.filter((flow) => flow.scope === "cast");
  const voiceFlows = (shown?.flows ?? data.flows).filter((flow) => flow.scope === "voice" || flow.scope === "take");
  const jobFlows = data.flows.filter((flow) => flow.scope === "job");
  const allFlows: FlowRow[] = useMemo(() => [...castFlows, ...voiceFlows, ...jobFlows],
                                      [castFlows, voiceFlows, jobFlows]);

  const list = (change: Parameters<typeof api.castList>[1]) => {
    api.castList(surface, change).catch((error: unknown) =>
      notify(error instanceof Error ? error.message : "The list did not change", "error"));
  };
  const showEvery = () => { setText(""); list({ status: null, text: "" }); };
  // The typed filter is sent once typing pauses.
  useEffect(() => {
    if (text === data.filter.text) return undefined;
    const timer = window.setTimeout(() => list({ text }), 250);
    return () => window.clearTimeout(timer);
  });

  const playTake = (one: CastTake) => {
    if (one.audio.length) player.play(tracksOf(one.audio, `${shown?.label ?? ""} · ${takeName(one)}`));
    else notify("That take has no saved audio", "warning");
  };
  // The highlighted take, else the accepted one (as the terminal's Enter/p).
  const play = (one: CastTake | null) => {
    const wanted = one ?? shown?.takes.find((row) => row.accepted) ?? null;
    if (wanted) playTake(wanted);
    else notify(`${shown?.label ?? "This voice"} has no voice yet`, "warning");
  };
  const playRow = (row: CastRow) => player.play(tracksOf(row.audio, row.label));

  // Lines chosen on the Read page: heard in another voice here, for the voice that speaks them.
  const { start: startFlow } = runner;
  const slug = book?.slug ?? null;
  useEffect(() => {
    const lines = slug === null ? null : takeLines(slug);
    if (!lines || slug === null) return;
    const its = slugOf(data, lines.voiceId);
    if (its !== null) navigate(viewHref(slug, "cast", its), { replace: true });
    startFlow("try", { voice_id: lines.voiceId, take: null, job: null, segments: lines.segments });
  }, [slug, data, startFlow]);

  const close = (now: boolean) => {
    api.closeScreen(surface, now).then((answer) => {
      if (answer.closed) {
        onClosed();
        return;
      }
      const lost = [answer.running.length > 0 ? `Still running: ${answer.running.join("; ")}.` : "",
                    answer.unsaved.length > 0 ? `Not saved: ${answer.unsaved.join("; ")}.` : ""].filter(Boolean).join(" ");
      if (window.confirm(`${lost} Close now and lose that?`)) close(true);
    }, (error: unknown) => notify(error instanceof Error ? error.message : "The cast did not close", "error"));
  };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || isTyping(event.target) || runner.running) return;
      if (event.target instanceof HTMLElement && event.target.closest("button, a, summary")
          && (event.key === "Enter" || event.key === " " || event.key === "Tab")) return;
      const move = event.key === "ArrowDown" || event.key === "j" ? 1 : event.key === "ArrowUp" || event.key === "k" ? -1 : 0;
      if (move !== 0) {
        event.preventDefault();
        if (focus === "takes" && shown) {
          const next = stepped(shown.takes, (one) => one.take === take?.take, move);
          if (next) setTakeId(next.take);
        } else if (focus === "jobs") {
          const next = stepped(data.jobs, (job) => job.job_id === jobId, move);
          if (next) setJobId(next.job_id);
        } else {
          const next = stepped(rows, (row) => row.voice_id === voiceId, move);
          if (next) choose(next);
        }
        return;
      }
      if (event.key === "/") {
        event.preventDefault();
        document.getElementById("cast-filter")?.focus();
        return;
      }
      if (event.key === "f") { event.preventDefault(); list({ status: "next" }); return; }
      if (event.key === "o") { event.preventDefault(); list({ by_status: !data.filter.by_status }); return; }
      if (event.key === "H" && data.in_book) { event.preventDefault(); list({ show_all: !data.filter.show_all }); return; }
      if (event.key === "Enter" || event.key === "p") { event.preventDefault(); play(take); return; }
      if (event.key === " ") { event.preventDefault(); player.stop(); return; }
      if (event.key === ">") { event.preventDefault(); player.toggleSpeed(); return; }
      if (event.key === "q") { event.preventDefault(); close(false); return; }
      const flow = flowForKey(allFlows, event);
      if (flow) {
        event.preventDefault();
        start(flow.id, target());
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  });

  return (
    <section className={chosen ? "cast with-voice" : "cast"}>
      <header className="cast-head">
        <h1>{data.in_book ? "Cast" : "Shared voices"}</h1>
        <span className="quiet">{data.summary}</span>
        <span className="spacer" />
        <FlowButtons flows={castFlows} onStart={(flow) => start(flow, target())} />
        <button type="button" className="small" onClick={() => close(false)}
                title="Everything is saved; it opens again when you come back">Close</button>
      </header>
      {data.busy.length > 0 && (
        <div className="banner busy-banner" role="status">
          Asking the model: {data.busy.join("; ")}. Its answer appears here when it arrives; other work goes on meanwhile.
        </div>
      )}
      <Working jobs={data.jobs} onCancel={jobFlows.some((flow) => flow.id === "cancel_job")
        ? (job) => start("cancel_job", target({ take: null, job })) : null} />
      {book && data.accents_unsaved ? (
        <div className="banner strip" role="status">
          <span>The accent plan has changes that are not saved: the voices still use the saved accents.</span>
          <a className="button" href={viewHref(book.slug, "accents")}>Go to the plan</a>
        </div>
      ) : book && data.undecided.length > 0 && (
        <div className="banner strip" role="status">
          <span>{undecidedWords(data.undecided)} A voice is made with its accent, so plan the accents first.</span>
          <a className="button" href={viewHref(book.slug, "accents")}>Plan the accents</a>
        </div>
      )}
      <div className="cast-main">
        <section className="cast-voices" aria-label="Voices" onClick={() => setFocus("voices")}>
          <div className="cast-list-tools">
            <input id="cast-filter" type="search" value={text} placeholder="Find a voice" aria-label="Find a voice"
                   title="By name, voice ID, description or accent"
                   onChange={(event) => setText(event.target.value)}
                   onKeyDown={(event) => { if (event.key === "Escape" || event.key === "Enter") event.currentTarget.blur(); }} />
            <select aria-label="Only voices with this status" value={data.filter.status ?? ""}
                    onChange={(event) => list({ status: event.target.value || null })}>
              <option value="">Any status</option>
              {data.statuses.map((one) => <option key={one.status} value={one.status}>{one.status} ({one.count})</option>)}
              {data.filter.status && !data.statuses.some((one) => one.status === data.filter.status)
                && <option value={data.filter.status}>{data.filter.status} (0)</option>}
            </select>
            <label><input type="checkbox" checked={data.filter.by_status}
                          onChange={(event) => list({ by_status: event.target.checked })} /> Sort by status</label>
            {data.in_book && <label title="Also list this book's voices with no line in it and earlier books' characters">
              <input type="checkbox" checked={data.filter.show_all}
                     onChange={(event) => list({ show_all: event.target.checked })} /> Whole series</label>}
          </div>
          <ul className="voice-list">
            {rows.map((row) => (
              <VoiceRow key={row.voice_id} row={row} chosen={row.voice_id === voiceId}
                        onChoose={() => choose(row)} onPlay={() => playRow(row)} />
            ))}
          </ul>
          {data.empty && (
            <p role="status">{data.empty.text}{" "}
              {data.empty.filtered && <button type="button" className="small" onClick={showEvery}>Clear the filter</button>}
            </p>
          )}
        </section>
        <section className="cast-voice" aria-label="The chosen voice">
          <button type="button" className="link back" onClick={toList}>‹ All voices</button>
          {shown ? (
            <VoicePage voice={shown} flows={voiceFlows} take={take?.take ?? null} comparing={data.compare?.[0] === voiceId}
                       accents={book && data.in_book && shown.earlier_book === null
                         ? viewHref(book.slug, "accents", slugOf(data, shown.voice_id)) : null}
                       onPlay={() => play(null)} onPlayTake={(one) => { setTakeId(one.take); setFocus("takes"); playTake(one); }}
                       onFlow={(flow, over) => start(flow, target({ take: null, job: null, ...over }))} />
          ) : voice.isError ? <Problem error={voice.error} /> : voiceId && <p className="quiet">Reading this voice…</p>}
        </section>
      </div>
      <details className="cast-activity" onToggle={(event) => setFocus(event.currentTarget.open ? "jobs" : "voices")}>
        <summary>What was done here <span className="quiet">{data.log[data.log.length - 1]?.text}</span></summary>
        <div className="cast-bottom">
          <Log lines={data.log} />
          <div className="cast-jobs" ref={followJobs.ref} onScroll={followJobs.onScroll} onClick={() => setFocus("jobs")}>
            <ul>
              {data.jobs.map((job) => (
                <li key={job.job_id} className={job.job_id === jobId ? "chosen" : undefined}>
                  <button type="button" className="option" onClick={() => setJobId(job.job_id)}>
                    <span className={`state-${job.state}`}>{job.state}</span> {job.label}
                    {job.error && <span className="quiet"> — {job.error}</span>}
                  </button>
                </li>
              ))}
            </ul>
            {data.jobs.length > 0 && <FlowButtons flows={jobFlows} onStart={(flow) => start(flow, target({ take: null, job: jobId }))} />}
          </div>
        </div>
      </details>
      {runner.element}
    </section>
  );
}

function stepped<T>(items: readonly T[], isCurrent: (item: T) => boolean, move: number): T | undefined {
  return items[Math.max(0, Math.min(items.length - 1, items.findIndex(isCurrent) + move))];
}

function slugOf(data: CastSnapshot, voiceId: string): string | null {
  return Object.entries(data.slugs).find(([, id]) => id === voiceId)?.[0] ?? null;
}

function undecidedWords(names: readonly string[]): string {
  const shown = names.length > 4 ? `${names.slice(0, 3).join(", ")} and ${names.length - 3} more` : names.join(", ");
  return `${shown} ${names.length === 1 ? "has" : "have"} no accent yet.`;
}

function takeName(take: CastTake): string {
  return take.created ? `take of ${take.created}` : `take ${take.take}`;
}

/** What runs now, in one line, and what a voice waits for (the speech model is in use); everything done is under
 *  "What was done here". */
function Working({ jobs, onCancel }: { jobs: readonly CastJob[]; onCancel: ((job: string) => void) | null }) {
  const running = jobs.filter((job) => job.state === "running" && job.lane !== "ask" && job.lane !== "playback");
  const queued = jobs.filter((job) => job.state === "queued" && job.lane !== "playback").length;
  const waiting = running.filter((job) => job.error !== "");
  if (running.length === 0 && queued === 0) return null;
  return (
    <div className="banner working" role="status">
      <span className="spinner" aria-hidden="true" />
      <span>{running.map((job) => job.label).join("; ")}{queued > 0 && ` · ${queued} waiting`}</span>
      {waiting.map((job) => (
        <span key={job.job_id}>
          {job.error}{" "}
          {onCancel && <button type="button" className="small" onClick={() => onCancel(job.job_id)}>Cancel</button>}
        </span>
      ))}
    </div>
  );
}

function VoiceRow({ row, chosen, onChoose, onPlay }: { row: CastRow; chosen: boolean; onChoose: () => void; onPlay: () => void }) {
  return (
    <li className={`voice-row${chosen ? " chosen" : ""}${row.member ? " member" : ""}`}>
      <button type="button" className="play" disabled={row.audio.length === 0} onClick={onPlay}
              aria-label={`Play ${row.label}`} title={row.audio.length ? "Play this voice" : "No recording yet"}>▶</button>
      <button type="button" className="voice-name" aria-current={chosen ? "true" : undefined} onClick={onChoose}>
        <span className="name">{row.label}{row.shared && <span className="quiet"> {row.mark}</span>}</span>
        <span className={`status status-${row.status.replace(/ /g, "-")}`}>{row.status}</span>
        {row.note && <span className="note quiet">{row.note}</span>}
      </button>
    </li>
  );
}

interface VoicePageProps {
  voice: CastVoice;
  flows: readonly FlowRow[];
  take: string | null;
  /** Take A is one of this voice's, so another can be compared with it. */
  comparing: boolean;
  /** Where the book's accent plan shows this voice. */
  accents: string | null;
  onPlay: () => void;
  onPlayTake: (take: CastTake) => void;
  onFlow: (flow: string, over?: Partial<CastTarget>) => void;
}

/** Actions of a voice that have a button of their own on its page, not under "More to do with this voice". */
const IN_SIGHT: readonly string[] = ["original", "remove_voice", "discard_others"];

function VoicePage({ voice, flows, take, comparing, accents, onPlay, onPlayTake, onFlow }: VoicePageProps) {
  const byKey = new Map(flows.filter((flow) => flow.menu && flow.available)
    .flatMap((flow) => flow.keys.split(",").map((key): [string, FlowRow] => [key, flow])));
  const flowOf = (detail: CastDetail) => detail.key ? byKey.get(detail.key) : undefined;
  const main = voice.details.filter((detail) => detail.main);
  const more = voice.details.filter((detail) => !detail.main && detail.title !== "Status");
  const beside = new Set(voice.details.flatMap((detail) => flowOf(detail)?.id ?? []));
  const generate = flows.find((flow) => flow.id === "generate");
  // Every other action, with what it does: nothing here is only a key or only a pointer's hint.
  const others = flows.filter((flow) => flow.scope === "voice" && flow.menu && flow.available
    && flow.id !== "play" && flow.id !== "generate" && !IN_SIGHT.includes(flow.id) && !beside.has(flow.id));
  const inSight = (ids: readonly string[], look?: string) => flows.filter((flow) => ids.includes(flow.id) && flow.menu && flow.available)
    .map((flow) => (
      <button key={flow.id} type="button" className={flow.id === "remove_voice" ? "danger" : look} title={flow.help}
              onClick={() => onFlow(flow.id)}>{flow.label}</button>
    ));
  return (
    <article className="voice-page">
      <div className="voice-facts">
        <header>
          <h2>{voice.label} <span className={`status status-${voice.status.replace(/ /g, "-")}`}>{voice.status}</span></h2>
          {voice.note && <p className="quiet">{voice.note}</p>}
          <div className="voice-actions">
            <button type="button" className={voice.ready ? "primary" : undefined} disabled={!voice.ready} onClick={onPlay}>▶ Play</button>
            {generate && <button type="button" className={voice.ready ? undefined : "primary"} disabled={!generate.available}
                                 title={generate.help} onClick={() => onFlow("generate")}>{generate.label}</button>}
            {inSight(["original", "remove_voice"])}
          </div>
        </header>
        {main.map((detail, index) => (
          <Detail key={index} detail={detail} flow={flowOf(detail)} onFlow={onFlow}>
            {detail.key === "A" && accents && <p><a href={accents}>See it in the accent plan</a></p>}
          </Detail>
        ))}
      </div>
      <section className="voice-takes" aria-label="Takes">
        <header><h3>Takes</h3>{inSight(["discard_others"], "small")}</header>
        {voice.takes.length === 0 && <p className="quiet">No takes yet.</p>}
        <ul>
          {voice.takes.map((one) => (
            <TakeCard key={one.take} take={one} chosen={one.take === take} comparing={comparing}
                      flows={flows.filter((flow) => flow.scope === "take")} onPlay={() => onPlayTake(one)}
                      onFlow={(flow) => onFlow(flow, { take: one.take })} />
          ))}
        </ul>
      </section>
      <div className="voice-facts">
        {others.length > 0 && (
          <details className="voice-more">
            <summary>More to do with this voice</summary>
            <ul className="action-list">
              {others.map((flow) => (
                <li key={flow.id}>
                  <button type="button" onClick={() => onFlow(flow.id)}>{flow.label}<kbd>{flow.keys.split(",")[0]}</kbd></button>
                  <span className="quiet">{flow.help}</span>
                </li>
              ))}
            </ul>
          </details>
        )}
        <details className="voice-more">
          <summary>More about this voice</summary>
          {more.map((detail, index) => <Detail key={index} detail={detail} flow={flowOf(detail)} onFlow={onFlow} small />)}
        </details>
      </div>
    </article>
  );
}

function Detail({ detail, flow, onFlow, small, children }: {
  detail: CastDetail; flow: FlowRow | undefined; onFlow: (flow: string) => void; small?: boolean; children?: ReactNode;
}) {
  return (
    <section className={small ? "voice-detail small" : "voice-detail"}>
      <h3>{detail.title}</h3>
      {flow && <button type="button" className="small" title={flow.help} onClick={() => onFlow(flow.id)}>
        {flow.label}<kbd>{detail.key}</kbd></button>}
      <p>{detail.text}</p>
      {children}
    </section>
  );
}

function TakeCard({ take, chosen, comparing, flows, onPlay, onFlow }: {
  take: CastTake; chosen: boolean; comparing: boolean; flows: readonly FlowRow[]; onPlay: () => void; onFlow: (flow: string) => void;
}) {
  const facts: ReactNode[] = [take.designer, take.clips > 1 ? `${take.clips} clips` : "", `verified: ${take.verified}`].filter(Boolean);
  const offered = flows.filter((flow) => flow.menu && take.actions.includes(flow.id)
    && !((flow.id === "accept" || flow.id === "discard") && take.accepted) && !(flow.id === "mark" && take.marked)
    && !(flow.id === "compare" && (!comparing || take.marked)));
  return (
    <li className={`take-card${chosen ? " chosen" : ""}${take.accepted ? " accepted" : ""}`}>
      <button type="button" className="play" onClick={onPlay} disabled={take.audio.length === 0}
              aria-label={`Play the ${takeName(take)}`}>▶</button>
      <div className="take-facts">
        <span className="name">{take.created || take.take}
          {take.accepted && <span className="badge ok">in use</span>}{take.marked && <span className="badge">A</span>}</span>
        <span className="quiet">{facts.join(" · ")}</span>
      </div>
      <span className="take-actions">
        {offered.map((flow) => (
          <button key={flow.id} type="button" className={flow.id === "accept" ? "small primary" : "small"} title={flow.help}
                  onClick={() => onFlow(flow.id)}>{flow.label}</button>
        ))}
      </span>
    </li>
  );
}

// Read & review: the whole book as one continuous text, coloured by speaker (WEB_DESIGN.md "Pages").
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import { api, type ViewOptions } from "./api";
import type { BookView, ChapterPage, ChapterRow, FlowRow, LibraryBook, LiveRender, PassageRow, SearchMatch } from "./api.gen";
import { Chapter } from "./Chapter";
import { FlowButtons, flowForKey, modalOpen, useFlowRunner } from "./flows";
import { HoverCard, type Hovered } from "./HoverCard";
import { isRendering, isUnfinished, makingByChapter, NO_TAKES, NONE_MAKING, takesByChapter, useListenSoFar, useLive } from "./live";
import { MakingNow } from "./MakingNow";
import { useNotify } from "./notices";
import { isTyping, usePlayer } from "./player";
import { Problem } from "./Problem";
import { slotColour } from "./colours";
import { rememberedChapter, rememberChapter } from "./remembered";
import { navigate, viewHref } from "./route";
import { giveLines, selectedPassages, type SelectedPassage } from "./tryLines";

const ESTIMATED_CHAPTER_HEIGHT = 2400;

/** `item` is the chapter in the address (/book/read/3): its number as the chapter list gives it. */
export function Read({ book, item }: { book: LibraryBook; item: string | null }) {
  const id = book.book_id;
  const open = useMutation({ mutationFn: () => api.openSurface("review", id) });
  const { mutate } = open;
  useEffect(() => mutate(), [mutate, id]);
  if (open.isError) return <Problem error={open.error} />;
  if (!open.data) return <p className="quiet">Opening the book…</p>;
  return <Book surface={open.data.surface_id} book={book} item={item} />;
}

const segmentsOf = (passages: readonly SelectedPassage[]) => passages.map((one) => one.segment);

function Book({ surface, book, item }: { surface: string; book: LibraryBook; item: string | null }) {
  const [view, setView] = useState<ViewOptions>({ showIgnored: false, voice: null });
  const bookView = useQuery({ queryKey: ["book", surface, view], queryFn: () => api.book(surface, view) });
  const live = useLive(book.book_id);
  if (bookView.isError) return <Problem error={bookView.error} />;
  if (!bookView.data) return <p className="quiet">Reading the book…</p>;
  return <BookPage surface={surface} data={bookView.data} view={view} setView={setView} live={live ?? null} bookId={book.book_id}
                   slug={book.slug} item={item} />;
}

interface BookPageProps {
  surface: string;
  bookId: string;
  live: LiveRender | null;
  data: BookView;
  view: ViewOptions;
  setView: (view: ViewOptions) => void;
  slug: string;
  item: string | null;
}

function BookPage({ surface, bookId, data, view, setView, live, slug, item }: BookPageProps) {
  const [sideOpen, setSideOpen] = useState(false);      // on a phone the side panel is a drawer
  const scroller = useRef<HTMLDivElement>(null);
  const searchBox = useRef<HTMLInputElement>(null);
  const [hovered, setHovered] = useState<Hovered | null>(null);
  const [pinned, setPinned] = useState<Hovered | null>(null);
  const [typed, setTyped] = useState("");
  const [query, setQuery] = useState("");
  const [matches, setMatches] = useState<SearchMatch[]>([]);
  const [matchIndex, setMatchIndex] = useState(0);
  const [notice, setNotice] = useState("");
  const [target, setTarget] = useState<string | null>(null);
  const chapters = data.chapters;
  const notify = useNotify();
  const player = usePlayer();
  const slots = useMemo(() => new Map(data.legend.map((role) => [role.role_id, role.colour_slot])), [data.legend]);
  const colour = useCallback((roleId: string) => slotColour(data.palette, slots.get(roleId)), [data.palette, slots]);
  const runner = useFlowRunner(surface, data.version, { colour });
  const { start } = runner;
  const passageFlows = useQuery({
    queryKey: ["flows", surface, pinned?.row.segment_id ?? "", data.version.counter],
    queryFn: () => api.flows(surface, pinned ? { segment_id: pinned.row.segment_id } : null),
    enabled: pinned !== null,
  });
  const chapterFlows = useQuery({
    queryKey: ["chapter-flows", surface, pinned?.chapter ?? -1, data.version.counter],
    queryFn: () => api.flows(surface, pinned ? { chapter: pinned.chapter } : null),
    enabled: pinned !== null,
  });
  const lastNotice = useRef("");
  useEffect(() => {
    if (data.notice && data.notice !== lastNotice.current) notify(data.notice);
    lastNotice.current = data.notice;
  }, [data.notice, notify]);

  const client = useQueryClient();
  const soFar = useListenSoFar(bookId);
  const listen = useCallback((chapter: number, segment: string | null) => {
    // A chapter the render has not put together yet is heard from the takes it has so far.
    const rows = client.getQueryData<ChapterPage>(["chapter", surface, chapter, view, query])?.rows;
    if (rows && isUnfinished(live, chapter) && soFar(rows, chapter, segment)) return;
    api.listen(surface, chapter, segment).then((list) => {
      if (list.items.length === 0) notify("Nothing in this chapter has a take yet.", "warning");
      player.play(list.items.map((item) => ({ audio: item.audio, label: item.label, segmentId: item.segment_id })));
    }, (error: unknown) => notify(error instanceof Error ? error.message : String(error), "error"));
  }, [surface, notify, player, client, soFar, live, view, query]);

  const positions = useMemo(() => new Map(chapters.map((row, index) => [row.chapter, index])), [chapters]);
  const liveTakes = useMemo(() => takesByChapter(live), [live]);
  const making = useMemo(() => makingByChapter(live), [live]);
  const known = useMemo(() => new Set(chapters.map((row) => row.chapter)), [chapters]);
  const listenChapter = useCallback((chapter: number) => listen(chapter, null), [listen]);

  const virtualizer = useVirtualizer({
    count: chapters.length,
    getScrollElement: () => scroller.current,
    estimateSize: () => ESTIMATED_CHAPTER_HEIGHT,
    overscan: 1,
  });

  const goTo = useCallback((chapter: number, segment: string | null) => {
    const index = positions.get(chapter);
    if (index === undefined) return;
    virtualizer.scrollToIndex(index, { align: "start" });
    setTarget(segment);
  }, [positions, virtualizer]);

  // The chapter on the screen is in the address: choosing one goes there, scrolling follows quietly. Without one, the
  // chapter last read here.
  const shownChapter = useRef<number | null>(null);
  useEffect(() => {
    const wanted = item === null ? rememberedChapter(slug) : Number(item) - 1;
    if (wanted === null || !Number.isInteger(wanted) || wanted === shownChapter.current) return;
    shownChapter.current = wanted;
    goTo(wanted, null);
  }, [item, slug, goTo]);
  const onScroll = useCallback(() => {
    const top = (scroller.current?.scrollTop ?? 0) + 80;
    const at = virtualizer.getVirtualItems().find((one) => one.end > top);
    const chapter = at && chapters[at.index]?.chapter;
    if (chapter === undefined || chapter === shownChapter.current) return;
    shownChapter.current = chapter;
    rememberChapter(slug, chapter);
    navigate(viewHref(slug, "read", String(chapter + 1)), { replace: true });
  }, [chapters, slug, virtualizer]);
  const pickChapter = (chapter: number) => {
    setSideOpen(false);
    shownChapter.current = chapter;
    rememberChapter(slug, chapter);
    navigate(viewHref(slug, "read", String(chapter + 1)));
    goTo(chapter, null);
  };

  const runSearch = useCallback(async (text: string) => {
    setQuery(text);
    if (!text.trim()) {
      setMatches([]);
      setNotice("");
      return;
    }
    const result = await api.search(surface, text, view);
    setMatches(result.matches);
    setMatchIndex(0);
    setNotice(result.notice);
    const first = result.matches[0];
    if (first) goTo(first.chapter, first.segment_id);
  }, [surface, view, goTo]);

  const step = useCallback((direction: 1 | -1) => {
    if (matches.length === 0) return;
    const next = (matchIndex + direction + matches.length) % matches.length;
    setMatchIndex(next);
    const match = matches[next];
    if (match) {
      goTo(match.chapter, match.segment_id);
      setNotice(`“${query}”: match ${next + 1} of ${matches.length}`);
    }
  }, [matches, matchIndex, goTo, query]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (modalOpen() || runner.running) return;
      const typing = isTyping(event.target);
      if (event.key === "Escape") {
        setPinned(null);
        if (typing && event.target instanceof HTMLElement) event.target.blur();
        return;
      }
      if (typing) return;
      // The review-ui's keys: a pinned passage's actions, its chapter's, then the book's.
      const offered: FlowRow[] = [...(pinned ? passageFlows.data?.flows ?? [] : []),
                                  ...(pinned ? chapterFlows.data?.flows ?? [] : []), ...data.flows];
      const flow = flowForKey(offered, event);
      if (flow) {
        event.preventDefault();
        const scope = passageFlows.data?.flows.includes(flow) ? "passage"
          : chapterFlows.data?.flows.includes(flow) ? "chapter" : "book";
        start(flow.id, scope === "passage" && pinned ? { segment_id: pinned.row.segment_id }
          : scope === "chapter" && pinned ? { chapter: pinned.chapter } : null);
        return;
      }
      if (event.key === "l" && pinned) {
        event.preventDefault();
        listen(pinned.chapter, pinned.row.segment_id);
        return;
      }
      if (event.key === "/") {
        event.preventDefault();
        searchBox.current?.focus();
      } else if (event.key === "n") {
        step(1);
      } else if (event.key === "N") {
        step(-1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [step, start, pinned, passageFlows.data, chapterFlows.data, data.flows, runner.running, listen]);

  const onHover = useCallback((row: PassageRow | null, element: HTMLElement | null, chapter: number) => {
    setHovered(row && element ? { row, rect: element.getBoundingClientRect(), chapter } : null);
  }, []);
  const onPick = useCallback((row: PassageRow, element: HTMLElement, chapter: number) => {
    if (window.getSelection()?.isCollapsed === false) return;  // the end of selecting text, not a click
    setPinned({ row, rect: element.getBoundingClientRect(), chapter });
  }, []);
  const onPinnedRow = useCallback((row: PassageRow) => {
    setPinned((current) => current && current.row.segment_id === row.segment_id && current.row !== row
      ? { ...current, row } : current);
  }, []);
  const onChapterFlow = useCallback((flow: string, chapter: number) => start(flow, { chapter }), [start]);
  const startPassageFlow = useCallback((flow: string) => {
    if (pinned) start(flow, { segment_id: pinned.row.segment_id });
  }, [pinned, start]);

  // Passages to hear in another voice: the selected ones, or the pinned one. The book's cast tries them.
  const [selected, setSelected] = useState<SelectedPassage[]>([]);
  useEffect(() => {
    const onSelection = () => {
      const now = selectedPassages(window.getSelection(), scroller.current);
      setSelected((before) => segmentsOf(before).join() === segmentsOf(now).join() ? before : now);
    };
    document.addEventListener("selectionchange", onSelection);
    return () => document.removeEventListener("selectionchange", onSelection);
  }, []);
  const tryPassages = async (passages: readonly SelectedPassage[]) => {
    const segments = segmentsOf(passages);
    let rows: PassageRow[];
    try {
      const pages = await Promise.all([...new Set(passages.map((one) => one.chapter))]
        .map((chapter) => api.chapter(surface, chapter, view, "")));
      rows = pages.flatMap((page) => page.rows).filter((row) => segments.includes(row.segment_id));
    } catch (error) {
      notify(error instanceof Error ? error.message : String(error), "error");
      return;
    }
    // Selecting what somebody says takes the narration between it along: their voice is the one meant.
    const voice = [...rows.filter((row) => row.reader === null), ...rows].flatMap((row) => row.role_ids)
      .map((role) => data.legend.find((one) => one.role_id === role)?.voice_id).find(Boolean);
    if (!voice) {
      notify("Nobody speaks these lines yet: choose their speaker first.", "warning");
      return;
    }
    if (rows.some((row) => row.pending)) {
      notify("Your unsaved changes to these lines are not heard until you save them.", "warning");
    }
    giveLines({ slug, voiceId: voice, segments });
    navigate(viewHref(slug, "cast"));
  };

  const shown = pinned ?? hovered;
  return (
    <div className="read">
      <button type="button" className="side-toggle" aria-expanded={sideOpen} onClick={() => setSideOpen(!sideOpen)}>
        {sideOpen ? "Close" : "Chapters, speakers, search"}{data.pending > 0 && !sideOpen && <span className="dot waiting" />}
      </button>
      {sideOpen && <div className="scrim" onClick={() => setSideOpen(false)} />}
      <aside className={sideOpen ? "side open" : "side"}>
        <h1 className="book-title">{data.title}</h1>
        <div className="quiet">{data.authors.join(", ")}</div>
        <form className="search" onSubmit={(event) => { event.preventDefault(); void runSearch(typed); }}>
          <input ref={searchBox} type="search" placeholder="Search the book ( / )" value={typed}
                 onChange={(event) => setTyped(event.target.value)} aria-label="Search the book" />
          {notice && <div className="quiet">{notice} {matches.length > 1 && "· n / N"}</div>}
        </form>
        <label className="toggle">
          <input type="checkbox" checked={view.showIgnored}
                 onChange={(event) => setView({ ...view, showIgnored: event.target.checked })} />
          Show ignored
        </label>
        {live && (
          <div className="banner live">
            <span>{live.words}{Object.keys(live.takes).length > 0 && ` · ${Object.keys(live.takes).length} new take(s)`}</span>
            <a className="button" href={viewHref(slug, "render")}>Watch it render</a>
          </div>
        )}
        <Unsaved surface={surface} slug={slug} data={data} onFlow={(flow) => start(flow, null)} />
        <Legend data={data} view={view} setView={setView} />
        <ChapterList chapters={chapters} live={live} onPick={pickChapter} />
      </aside>
      <div className="read-main">
      {live && isRendering(live) && (
        <div className="live-line"><MakingNow surface={surface} live={live} known={known} limit={1} onShow={goTo} /></div>
      )}
      <div className="page" ref={scroller} onScroll={onScroll}>
        <div style={{ height: virtualizer.getTotalSize(), position: "relative" }}>
          {virtualizer.getVirtualItems().map((item) => {
            const row = chapters[item.index];
            if (!row) return null;
            return (
              <div key={row.chapter} data-index={item.index} ref={virtualizer.measureElement}
                   style={{ position: "absolute", top: 0, left: 0, width: "100%", transform: `translateY(${item.start}px)` }}>
                <Chapter surface={surface} row={row} palette={data.palette} view={view} query={query}
                         target={target} onTargetShown={() => setTarget(null)}
                         onHover={onHover} onPick={onPick} onFlow={onChapterFlow}
                         pinned={pinned?.chapter === row.chapter ? pinned.row.segment_id : null}
                         onPinnedRow={onPinnedRow} liveTakes={liveTakes.get(row.chapter) ?? NO_TAKES}
                         liveState={live?.chapters[String(row.chapter + 1)] ?? null}
                         making={making.get(row.chapter) ?? NONE_MAKING} failed={live?.failed}
                         playing={player.playing?.segmentId ?? null}
                         onListen={isUnfinished(live, row.chapter) && liveTakes.has(row.chapter) ? listenChapter : undefined} />
              </div>
            );
          })}
        </div>
      </div>
      </div>
      {shown && <HoverCard hovered={shown} pinned={pinned !== null} palette={data.palette}
                           onClose={() => setPinned(null)} flows={passageFlows.data?.flows} onFlow={startPassageFlow}
                           onListen={() => { if (pinned) listen(pinned.chapter, pinned.row.segment_id); }}
                           onTry={() => { if (pinned) void tryPassages([{ chapter: pinned.chapter, segment: pinned.row.segment_id }]); }}
                           live={live?.takes[shown.row.segment_id]}
                           stage={making.get(shown.chapter)?.[shown.row.segment_id]?.stage}
                           onPlayLive={(take) => { if (take.audio) player.play([{ audio: take.audio, label: shown.row.speaker, segmentId: shown.row.segment_id }]); }} />}
      {selected.length > 0 && !runner.running && (
        <div className="selected-lines" role="region" aria-label="Selected passages">
          {/* Pressing it must not end the selection it acts on. */}
          <button type="button" className="primary" onPointerDown={(event) => event.preventDefault()}
                  onClick={() => void tryPassages(selected)}>
            Hear {selected.length === 1 ? "this passage" : `these ${selected.length} passages`} in another voice</button>
        </div>
      )}
      {runner.element}
    </div>
  );
}

/** Unsaved edits, and what the book needs said (a book changed elsewhere, edits kept from before a restart). */
function Unsaved({ surface, slug, data, onFlow }: {
  surface: string; slug: string; data: BookView; onFlow: (flow: string) => void;
}) {
  const notify = useNotify();
  const client = useQueryClient();
  const act = (id: string) => {
    if (id.startsWith("flow:")) {
      onFlow(id.slice("flow:".length));
      return;
    }
    if (id === "rerender") {
      // The changed chapters render again, then the book is packaged; the Render page shows it.
      api.rerender(surface).then(() => navigate(viewHref(slug, "render")),
        (error: unknown) => notify(error instanceof Error ? error.message : String(error), "error"));
      return;
    }
    const request = id === "reload" ? api.reload(surface).then(() => ({ notice: "" }))
      : api.journal(surface, id === "journal:restore" ? "restore" : "drop");
    request.then((result) => {
      if (result.notice) notify(result.notice);
      void client.invalidateQueries({ predicate: (query) => query.queryKey.includes(surface) });
    }, (error: unknown) => notify(error instanceof Error ? error.message : String(error), "error"));
  };
  return (
    <section className="unsaved" aria-label="Saving">
      {data.banners.map((banner) => (
        <div key={banner.id} className={`banner ${banner.severity}`}>
          <div>{banner.text}</div>
          {banner.actions.map((action) => (
            <button key={action.id} type="button" className={action.primary ? "small primary" : "small"}
                    onClick={() => act(action.id)}>{action.label}</button>
          ))}
        </div>
      ))}
      <div className="save-row">
        <span className={data.pending ? "pending-count" : "quiet"}>{data.pending_text}</span>
        <FlowButtons flows={data.flows} onStart={onFlow} only={["save", "discard"]} />
      </div>
      <FlowButtons flows={data.flows} onStart={onFlow} only={["book"]} />
    </section>
  );
}

function Legend({ data, view, setView }: { data: BookView; view: ViewOptions; setView: (view: ViewOptions) => void }) {
  return (
    <section className="legend" aria-label="Speakers">
      <h2>Speakers</h2>
      {view.voice !== null && (
        <button type="button" className="link" onClick={() => setView({ ...view, voice: null })}>Show every speaker</button>
      )}
      <ul>
        {data.legend.map((role) => (
          <li key={role.role_id}>
            <button type="button" className={`legend-role${role.voice_id === view.voice ? " chosen" : ""}`}
                    disabled={role.voice_id === null}
                    onClick={() => setView({ ...view, voice: role.voice_id === view.voice ? null : role.voice_id })}>
              <span className="swatch" style={{ background: slotColour(data.palette, role.colour_slot) ?? "transparent" }} />
              <span className={role.kind === "narration" ? "narration-label" : undefined}>{role.label}</span>
              <span className="count">{role.lines}</span>
            </button>
          </li>
        ))}
      </ul>
    </section>
  );
}

function ChapterList({ chapters, live, onPick }: {
  chapters: readonly ChapterRow[]; live: LiveRender | null; onPick: (chapter: number) => void;
}) {
  return (
    <nav className="chapters" aria-label="Chapters">
      <h2>Chapters</h2>
      <ol>
        {chapters.map((row) => (
          <li key={row.chapter}>
            <button type="button" className="link chapter-link" onClick={() => onPick(row.chapter)}>
              <span className="number">{row.chapter + 1}</span> {row.title}
            </button>
            <span className="marks">
              {row.unassigned > 0 && <span className="badge warn" title="passages without a speaker">{row.unassigned} unassigned</span>}
              {row.review > 0 && <span className="badge" title="passages flagged for review">{row.review} review</span>}
              {row.failed && <span className="badge fail" title={row.failure ?? ""}>failed</span>}
              {live?.chapters[String(row.chapter + 1)] && (
                <span className={`badge live-${live.chapters[String(row.chapter + 1)]}`}>{live.chapters[String(row.chapter + 1)]}</span>
              )}
              {row.ignored && <span className="badge">ignored</span>}
            </span>
          </li>
        ))}
      </ol>
    </nav>
  );
}

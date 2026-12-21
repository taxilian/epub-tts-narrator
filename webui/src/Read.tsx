// Read & review: the whole book as one continuous text, coloured by speaker (WEB_DESIGN.md "Pages").
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { useVirtualizer } from "@tanstack/react-virtual";
import { api, type ViewOptions } from "./api";
import type { BookView, ChapterRow, PassageRow, SearchMatch } from "./api.gen";
import { Chapter } from "./Chapter";
import { HoverCard, type Hovered } from "./HoverCard";
import { Problem } from "./Problem";
import { slotColour } from "./colours";

const ESTIMATED_CHAPTER_HEIGHT = 2400;

export function Read({ book }: { book: string }) {
  const open = useMutation({ mutationFn: () => api.openSurface("review", book) });
  const { mutate } = open;
  useEffect(() => mutate(), [mutate, book]);
  if (open.isError) return <Problem error={open.error} />;
  if (!open.data) return <p className="quiet">Opening the book…</p>;
  return <Book surface={open.data.surface_id} />;
}

function Book({ surface }: { surface: string }) {
  const [view, setView] = useState<ViewOptions>({ showIgnored: false, voice: null });
  const bookView = useQuery({ queryKey: ["book", surface, view], queryFn: () => api.book(surface, view) });
  if (bookView.isError) return <Problem error={bookView.error} />;
  if (!bookView.data) return <p className="quiet">Reading the book…</p>;
  return <BookPage surface={surface} data={bookView.data} view={view} setView={setView} />;
}

interface BookPageProps {
  surface: string;
  data: BookView;
  view: ViewOptions;
  setView: (view: ViewOptions) => void;
}

function BookPage({ surface, data, view, setView }: BookPageProps) {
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
  const positions = useMemo(() => new Map(chapters.map((row, index) => [row.chapter, index])), [chapters]);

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
      const typing = event.target instanceof HTMLInputElement || event.target instanceof HTMLTextAreaElement;
      if (event.key === "Escape") {
        setPinned(null);
        if (typing) (event.target as HTMLElement).blur();
        return;
      }
      if (typing) return;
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
  }, [step]);

  const onHover = useCallback((row: PassageRow | null, element: HTMLElement | null) => {
    setHovered(row && element ? { row, rect: element.getBoundingClientRect() } : null);
  }, []);
  const onPick = useCallback((row: PassageRow, element: HTMLElement) => {
    setPinned({ row, rect: element.getBoundingClientRect() });
  }, []);

  const shown = pinned ?? hovered;
  return (
    <div className="read">
      <aside className="side">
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
        <Legend data={data} view={view} setView={setView} />
        <ChapterList chapters={chapters} onPick={(chapter) => goTo(chapter, null)} />
      </aside>
      <div className="page" ref={scroller}>
        <div style={{ height: virtualizer.getTotalSize(), position: "relative" }}>
          {virtualizer.getVirtualItems().map((item) => {
            const row = chapters[item.index];
            if (!row) return null;
            return (
              <div key={row.chapter} data-index={item.index} ref={virtualizer.measureElement}
                   style={{ position: "absolute", top: 0, left: 0, width: "100%", transform: `translateY(${item.start}px)` }}>
                <Chapter surface={surface} row={row} palette={data.palette} view={view} query={query}
                         target={target} onTargetShown={() => setTarget(null)}
                         onHover={onHover} onPick={onPick} />
              </div>
            );
          })}
        </div>
      </div>
      {shown && <HoverCard hovered={shown} pinned={pinned !== null} palette={data.palette}
                           onClose={() => setPinned(null)} />}
    </div>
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

function ChapterList({ chapters, onPick }: { chapters: readonly ChapterRow[]; onPick: (chapter: number) => void }) {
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
              {row.ignored && <span className="badge">ignored</span>}
            </span>
          </li>
        ))}
      </ol>
    </nav>
  );
}

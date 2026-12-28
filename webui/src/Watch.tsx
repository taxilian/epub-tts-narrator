// The Book tab of a running render: the book's own text as it is spoken. The passages being made are marked where they
// stand, the ones with a take can be heard at once, and the page keeps up with the render until a person looks elsewhere.
import { useCallback, useEffect, useMemo, useRef, useState, type KeyboardEvent, type PointerEvent } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type ViewOptions } from "./api";
import type { BookView, LibraryBook, LiveRender, PassageRow } from "./api.gen";
import { Chapter } from "./Chapter";
import { followedChapter, isReady, makingByChapter, NO_TAKES, NONE_MAKING, takesByChapter, useListenSoFar, useLive } from "./live";
import { MakingNow } from "./MakingNow";
import { useNotify } from "./notices";
import { usePlayer } from "./player";
import { Problem } from "./Problem";
import { viewHref } from "./route";

const EVERYTHING: ViewOptions = { showIgnored: false, voice: null };
const SCROLL_KEYS = new Set(["ArrowUp", "ArrowDown", "PageUp", "PageDown", "Home", "End"]);
const nothing = () => undefined;

export function Watch({ book, onFailure }: { book: LibraryBook; onFailure: (id: number) => void }) {
  const opened = useQuery({ queryKey: ["surface", "review", book.book_id], queryFn: () => api.openSurface("review", book.book_id),
                            retry: false });
  const surface = opened.data?.surface_id ?? "";
  const text = useQuery({ queryKey: ["book", surface, EVERYTHING], queryFn: () => api.book(surface, EVERYTHING), enabled: surface !== "" });
  const live = useLive(book.book_id);
  if (opened.isError) return <Problem error={opened.error} />;
  if (text.isError) return <Problem error={text.error} />;
  if (!text.data || live === undefined) return <p className="quiet" role="status">Reading the book…</p>;
  if (live === null) return <p className="quiet">This book is not in the render any more.</p>;
  return <Following book={book} surface={surface} text={text.data} live={live} onFailure={onFailure} />;
}

function Following({ book, surface, text, live, onFailure }: {
  book: LibraryBook; surface: string; text: BookView; live: LiveRender; onFailure: (id: number) => void;
}) {
  const player = usePlayer();
  const notify = useNotify();
  const soFar = useListenSoFar(book.book_id);
  const pane = useRef<HTMLDivElement>(null);
  const chapters = text.chapters;
  const known = useMemo(() => new Set(chapters.map((row) => row.chapter)), [chapters]);
  const [following, setFollowing] = useState(true);
  const [chosen, setChosen] = useState<number | null>(null);   // the chapter shown; followed on from while following
  const followed = following ? followedChapter(live, chosen, known) : chosen;
  if (followed !== chosen) setChosen(followed);
  const row = chapters.find((one) => one.chapter === followed) ?? chapters[0];
  const chapter = row?.chapter ?? 0;
  const [target, setTarget] = useState<string | null>(null);

  const takes = useMemo(() => takesByChapter(live), [live]).get(chapter) ?? NO_TAKES;
  const making = useMemo(() => makingByChapter(live), [live]);
  const state = live.chapters[String(chapter + 1)];

  const page = useQuery({ queryKey: ["chapter", surface, chapter, EVERYTHING, ""],
                          queryFn: () => api.chapter(surface, chapter, EVERYTHING, "") });
  const rows = page.data?.rows;

  // While following, what is heard stays on the screen, else the earliest passage being made or still to be.
  const here = making.get(chapter) ?? NONE_MAKING;
  const heard = player.playing?.segmentId;
  const watched = rows?.find((one) => one.segment_id === heard)?.segment_id
    ?? rows?.find((one) => one.segment_id in here)?.segment_id
    ?? (state === undefined ? undefined : rows?.find((one) => !isReady(one, takes, state) && !(one.segment_id in live.failed))?.segment_id);
  useEffect(() => {
    const box = pane.current;
    if (!following || !watched || !box) return;
    const element = box.querySelector(`[data-segment="${CSS.escape(watched)}"]`);
    if (!element) return;
    const frame = box.getBoundingClientRect();
    const at = element.getBoundingClientRect();
    if (at.top >= frame.top + 40 && at.bottom <= frame.top + frame.height * 0.75) return;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    box.scrollTo({ top: box.scrollTop + at.top - frame.top - frame.height * 0.3, behavior: calm ? "auto" : "smooth" });
  }, [following, watched]);

  const lookAway = useCallback(() => setFollowing(false), []);
  const show = (next: number, segment: string | null) => {
    setFollowing(false);
    setChosen(next);
    setTarget(segment);
    if (segment === null) pane.current?.scrollTo({ top: 0 });
  };
  const listen = useCallback((passage: PassageRow) => {
    const failure = live.failed[passage.segment_id];
    if (failure !== undefined) {
      onFailure(failure);
      return;
    }
    if (passage.segment_id in takes) soFar(rows ?? [], chapter, passage.segment_id);
    else if (isReady(passage, takes, state)) {
      api.listen(surface, chapter, passage.segment_id).then(
        (list) => player.play(list.items.map((item) => ({ audio: item.audio, label: item.label, segmentId: item.segment_id }))),
        (error: unknown) => notify(error instanceof Error ? error.message : String(error), "error"));
    } else notify("This line has no take yet.", "warning");
  }, [live.failed, onFailure, rows, takes, state, surface, chapter, soFar, player, notify]);

  if (!row) return <p className="quiet">This book has no text to render.</p>;
  const ready = (rows ?? []).filter((one) => isReady(one, takes, state));
  const position = chapters.indexOf(row);
  const step = (by: number) => { const next = chapters[position + by]; if (next) show(next.chapter, null); };
  const first = ready[0];
  return (
    <div className="watch">
      <MakingNow surface={surface} live={live} known={known} onShow={show} />
      <div className="watch-bar">
        <button type="button" aria-label="The chapter before" disabled={position <= 0} onClick={() => step(-1)}>‹</button>
        <select aria-label="Chapter" value={chapter} onChange={(event) => show(Number(event.target.value), null)}>
          {chapters.map((one) => {
            const now = live.chapters[String(one.chapter + 1)];
            return <option key={one.chapter} value={one.chapter}>{one.chapter + 1}. {one.title}{now && ` (${now})`}</option>;
          })}
        </select>
        <button type="button" aria-label="The next chapter" disabled={position >= chapters.length - 1} onClick={() => step(1)}>›</button>
        {rows && <span className="quiet">{ready.length} of {rows.length} lines ready</span>}
        <span className="spacer" />
        {first && <button type="button" onClick={() => listen(first)}>Listen so far</button>}
        <button type="button" className={following ? "chosen" : "primary"} aria-pressed={following}
                onClick={() => setFollowing(!following)}>{following ? "Following" : "Follow the render"}</button>
      </div>
      <div className="watch-page" ref={pane} tabIndex={0} aria-label="The book as it renders"
           onWheel={lookAway} onTouchMove={lookAway}
           onPointerDown={(event: PointerEvent) => { if (event.target === event.currentTarget) lookAway(); }}
           onKeyDown={(event: KeyboardEvent) => { if (SCROLL_KEYS.has(event.key)) lookAway(); }}>
        <Chapter key={chapter} surface={surface} row={row} palette={text.palette} view={EVERYTHING} query=""
                 target={target} onTargetShown={() => setTarget(null)} onHover={nothing} onPick={listen}
                 pinned={null} onPinnedRow={nothing} liveTakes={takes} liveState={state ?? null}
                 making={here} failed={live.failed} playing={heard ?? null} watching />
      </div>
      <p className="quiet">Lines still to be made are dim. Press a line that is ready to hear everything rendered from there on.
        {" "}<a href={viewHref(book.slug, "read", String(chapter + 1))}>Edit this chapter in Read</a></p>
    </div>
  );
}

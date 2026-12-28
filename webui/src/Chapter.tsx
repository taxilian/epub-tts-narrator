// One chapter of the reading view: its paragraphs, each passage a coloured span.
import { memo, useEffect, useMemo, useRef } from "react";
import { useQuery } from "@tanstack/react-query";
import { api, type ViewOptions } from "./api";
import type { ChapterRow, LiveTake, PassageRow, WorkingPassage } from "./api.gen";
import { highlighted, labelledPassages, passageStyle } from "./colours";
import { FlowButtons } from "./flows";
import { isReady, STAGE_WORDS } from "./live";
import { Problem } from "./Problem";

interface ChapterProps {
  surface: string;
  row: ChapterRow;
  palette: readonly string[];
  view: ViewOptions;
  query: string;
  target: string | null;
  onTargetShown: () => void;
  onHover: (row: PassageRow | null, element: HTMLElement | null, chapter: number) => void;
  onPick: (row: PassageRow, element: HTMLElement, chapter: number) => void;
  /** Without it the chapter offers no actions. */
  onFlow?: (flow: string, chapter: number) => void;
  pinned: string | null;
  onPinnedRow: (row: PassageRow) => void;
  /** Takes a web render accepted for this chapter's passages, and the chapter's state in that render. */
  liveTakes: Readonly<Record<string, LiveTake>>;
  liveState: string | null;
  /** The passages that render makes now, and those that failed in it. */
  making: Readonly<Record<string, WorkingPassage>>;
  failed?: Readonly<Record<string, number>> | undefined;
  /** Hear what this chapter has so far; offered while it is not put together yet. */
  onListen?: ((chapter: number) => void) | undefined;
  /** The passage being heard. */
  playing?: string | null;
  /** Watched as it renders: what has no take yet is dim. */
  watching?: boolean;
}

/** Passages grouped into the book's paragraphs, in order. */
function paragraphs(rows: readonly PassageRow[]): PassageRow[][] {
  const grouped: PassageRow[][] = [];
  for (const row of rows) {
    const last = grouped[grouped.length - 1];
    if (!last || row.paragraph_start) grouped.push([row]);
    else last.push(row);
  }
  return grouped;
}

export const Chapter = memo(function Chapter(props: ChapterProps) {
  const { surface, row, palette, view, query, target, onTargetShown, onHover, onPick, onFlow, pinned, onPinnedRow,
          liveTakes, liveState, making, failed, onListen, playing, watching } = props;
  const page = useQuery({
    queryKey: ["chapter", surface, row.chapter, view, query],
    queryFn: () => api.chapter(surface, row.chapter, view, query),
  });
  const container = useRef<HTMLElement>(null);
  const rows = page.data?.rows;
  const labelled = useMemo(() => labelledPassages(rows ?? []), [rows]);
  const grouped = useMemo(() => paragraphs(rows ?? []), [rows]);

  // A pinned passage's card shows the passage as it now reads (after an edit, a save, a render).
  useEffect(() => {
    const now = pinned ? rows?.find((passage) => passage.segment_id === pinned) : undefined;
    if (now) onPinnedRow(now);
  }, [rows, pinned, onPinnedRow]);

  useEffect(() => {
    if (!target || !rows?.some((passage) => passage.segment_id === target)) return;
    const element = container.current?.querySelector(`[data-segment="${CSS.escape(target)}"]`);
    if (element instanceof HTMLElement) {
      element.scrollIntoView({ block: "center" });
      element.classList.add("flash");
      window.setTimeout(() => element.classList.remove("flash"), 1500);
      onTargetShown();
    }
  }, [target, rows, onTargetShown]);

  return (
    <article className="chapter" data-chapter={row.chapter} ref={container} aria-label={row.title}>
      <h2 className="chapter-title">
        <span className="number">{row.chapter + 1}</span> {row.title}
        {page.data && page.data.state !== "rendered" && !liveState && <span className="badge">{page.data.state}</span>}
        {liveState && <span className={`badge live-${liveState}`}>{liveState}</span>}
        {onListen && <button type="button" className="small" onClick={() => onListen(row.chapter)}>Listen so far</button>}
        {page.data && onFlow && (
          <details className="chapter-menu">
            <summary aria-label="What can be done with this chapter" title="This chapter">⋯</summary>
            <FlowButtons flows={page.data.flows} onStart={(flow) => onFlow(flow, row.chapter)} />
          </details>
        )}
      </h2>
      {page.isError && <Problem error={page.error} />}
      {!page.data && !page.isError && <p className="quiet">Reading…</p>}
      {grouped.map((paragraph) => (
        <p className="paragraph" key={paragraph[0]?.segment_id}>
          {paragraph.map((passage) => (
            <Passage key={passage.segment_id} row={passage} palette={palette} chapter={row.chapter}
                     labelled={labelled.has(passage.segment_id)} onHover={onHover} onPick={onPick}
                     taken={passage.segment_id in liveTakes} stage={making[passage.segment_id]?.stage ?? null}
                     failed={failed !== undefined && passage.segment_id in failed} playing={passage.segment_id === playing}
                     dim={watching === true && !isReady(passage, liveTakes, liveState ?? undefined)} />
          ))}
        </p>
      ))}
    </article>
  );
});

interface PassageProps {
  row: PassageRow;
  palette: readonly string[];
  chapter: number;
  labelled: boolean;
  onHover: (row: PassageRow | null, element: HTMLElement | null, chapter: number) => void;
  onPick: (row: PassageRow, element: HTMLElement, chapter: number) => void;
  taken: boolean;
  stage: string | null;
  failed: boolean;
  playing: boolean;
  dim: boolean;
}

function Passage({ row, palette, chapter, labelled, onHover, onPick, taken, stage, failed, playing, dim }: PassageProps) {
  const style = passageStyle(row, palette);
  const classes = ["passage", `kind-${row.kind}`];
  if (row.ignored) classes.push("ignored");
  if (row.pending) classes.push("pending");
  if (style.unassigned) classes.push("unassigned");
  if (stage) classes.push("live-making", `stage-${stage}`);
  else if (failed) classes.push("live-failed");
  else if (taken) classes.push("live-taken");
  else if (dim) classes.push("live-dim");
  if (playing) classes.push("live-heard");
  for (const flag of row.flags) classes.push(`flag-${flag}`);
  return (
    <>
      {labelled && <span className="speaker-label" style={{ color: style.color }}>{row.speaker}</span>}
      <span
        className={classes.join(" ")}
        data-segment={row.segment_id}
        tabIndex={0}
        title={stage ? STAGE_WORDS[stage] : undefined}
        style={{
          color: style.color,
          fontStyle: style.fontStyle,
          fontWeight: style.fontWeight,
          backgroundColor: style.tint ? `${style.tint}22` : undefined,
        }}
        onMouseEnter={(event) => onHover(row, event.currentTarget, chapter)}
        onMouseLeave={() => onHover(null, null, chapter)}
        onFocus={(event) => onHover(row, event.currentTarget, chapter)}
        onBlur={() => onHover(null, null, chapter)}
        onClick={(event) => onPick(row, event.currentTarget, chapter)}
        onKeyDown={(event) => {
          if (event.key === "Enter") onPick(row, event.currentTarget, chapter);
        }}
      >
        {highlighted(row.text, row.matches).map(([text, match], index) =>
          match ? <mark key={index}>{text}</mark> : <span key={index}>{text}</span>,
        )}
      </span>{" "}
    </>
  );
}

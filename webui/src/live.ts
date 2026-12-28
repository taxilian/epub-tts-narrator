// A web render as it goes, for the pages that show the book's text (Render's Book tab, Read): which passages are being
// made, which have their take, and which failed. Each answer brings only the takes that are new.
import { useCallback } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { api } from "./api";
import type { BookLive, LiveRender, LiveTake, PassageRow, WorkingPassage } from "./api.gen";
import { usePlayer, type Track } from "./player";

export const NO_TAKES: Readonly<Record<string, LiveTake>> = {};
export const NONE_MAKING: Readonly<Record<string, WorkingPassage>> = {};

export const STAGE_WORDS: Record<string, string> = { speaking: "speaking", checking: "checking", next: "up next" };

/** What is known of a render after an answer that brings only its new takes. */
export function mergeLive(before: LiveRender | null, next: LiveRender | null): LiveRender | null {
  if (!before || !next || before.job_id !== next.job_id) return next;
  return Object.keys(next.takes).length === 0 ? { ...next, takes: before.takes }
    : { ...next, takes: { ...before.takes, ...next.takes } };
}

/** The web render of a book while it runs or waits for a person; null without one, undefined until known. */
export function useLive(bookId: string): LiveRender | null | undefined {
  const client = useQueryClient();
  const key = ["live", bookId];
  return useQuery({
    queryKey: key,
    queryFn: async (): Promise<BookLive> => {
      const before = client.getQueryData<BookLive>(key)?.live ?? null;
      const { live } = await api.bookLive(bookId, before && { job: before.job_id, after: before.seq });
      return { live: mergeLive(before, live) };
    },
    refetchInterval: 5_000,
  }).data?.live;
}

/** The takes, or the passages being made, of each chapter as the page numbers it: from 0, the render's from 1. */
export function takesByChapter(live: LiveRender | null): Map<number, Record<string, LiveTake>> {
  const found = new Map<number, Record<string, LiveTake>>();
  for (const [segment, take] of Object.entries(live?.takes ?? {})) {
    if (take.chapter === null) continue;
    const shown = found.get(take.chapter - 1) ?? {};
    shown[segment] = take;
    found.set(take.chapter - 1, shown);
  }
  return found;
}

export function makingByChapter(live: LiveRender | null): Map<number, Record<string, WorkingPassage>> {
  const found = new Map<number, Record<string, WorkingPassage>>();
  for (const item of live?.working ?? []) {
    if (item.chapter === null) continue;
    const shown = found.get(item.chapter - 1) ?? {};
    for (const segment of item.segment_ids) shown[segment] = item;
    found.set(item.chapter - 1, shown);
  }
  return found;
}

const UNDER_WAY = new Set(["rendering", "assembling", "retrying"]);

/** Whether chapters are being rendered now, rather than waiting for a person or finished. */
export function isRendering(live: LiveRender): boolean {
  return live.working.length > 0 || Object.values(live.chapters).some((state) => UNDER_WAY.has(state));
}

/** The chapter to show while following: the one followed until it is through, then the earliest being made. `known`
 *  are the book's chapters; the spoken opening and ending are rendered too but are not in its text. */
export function followedChapter(live: LiveRender, before: number | null, known: ReadonlySet<number>): number | null {
  if (before !== null && UNDER_WAY.has(live.chapters[String(before + 1)] ?? "")) return before;
  const earliest = (numbers: number[]) => numbers.filter((one) => known.has(one)).sort((a, b) => a - b)[0];
  return earliest(live.working.flatMap((item) => item.chapter === null ? [] : [item.chapter - 1]))
    ?? before
    ?? earliest(Object.entries(live.chapters).flatMap(([number, state]) => UNDER_WAY.has(state) ? [Number(number) - 1] : []))
    ?? null;
}

/** Whether a passage has the take the book will have. Until its chapter is through only this render's takes count: an
 *  earlier one is about to be replaced. */
export function isReady(row: PassageRow, takes: Readonly<Record<string, LiveTake>>, state: string | undefined): boolean {
  return row.segment_id in takes || (isThrough(state) && row.render.state.startsWith("accepted"));
}

/** The takes there are from a row on. Lines not made yet are passed over: voices render at their own pace, and one line
 *  that failed must not keep the rest from being heard. A take can speak several passages. */
export function tracksFrom(rows: readonly PassageRow[], from: number, takes: Readonly<Record<string, LiveTake>>): Track[] {
  const tracks: Track[] = [];
  for (const row of rows.slice(Math.max(0, from))) {
    const audio = row.ignored ? null : takes[row.segment_id]?.audio;
    if (audio && tracks[tracks.length - 1]?.audio !== audio) tracks.push({ audio, label: row.speaker, segmentId: row.segment_id });
  }
  return tracks;
}

/** Plays what a chapter has so far from a passage on (null: from its start), and goes on with the takes made meanwhile.
 *  False when there is nothing to hear yet. */
export function useListenSoFar(bookId: string) {
  const client = useQueryClient();
  const { play } = usePlayer();
  return useCallback((rows: readonly PassageRow[], chapter: number, segment: string | null): boolean => {
    const from = (row: number): boolean => {
      const takes = takesByChapter(client.getQueryData<BookLive>(["live", bookId])?.live ?? null).get(chapter) ?? NO_TAKES;
      const tracks = tracksFrom(rows, row, takes);
      const last = tracks[tracks.length - 1]?.audio;
      if (last === undefined) return false;
      const after = rows.reduce((found, one, index) => takes[one.segment_id]?.audio === last ? index + 1 : found, 0);
      play(tracks, (how) => { if (how === "ended") from(after); });
      return true;
    };
    return from(segment === null ? 0 : rows.findIndex((one) => one.segment_id === segment));
  }, [client, play, bookId]);
}

function isThrough(state: string | undefined): boolean {
  return state === undefined || state === "done" || state === "saved";
}

/** Whether a chapter is heard from the render's own takes: it is not put together yet. */
export function isUnfinished(live: LiveRender | null, chapter: number): boolean {
  return !isThrough(live?.chapters[String(chapter + 1)]);
}

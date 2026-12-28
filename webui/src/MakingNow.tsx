// The passages a web render makes now, wherever in the book they are: what happens to each, who speaks, its words.
// Pressing one shows it in the text.
import { useState } from "react";
import { useQueries } from "@tanstack/react-query";
import { api, type ViewOptions } from "./api";
import type { LiveRender, PassageRow, WorkingPassage } from "./api.gen";
import { STAGE_WORDS } from "./live";

const EVERYTHING: ViewOptions = { showIgnored: true, voice: null };

export function MakingNow({ surface, live, known, limit, onShow }: {
  surface: string; live: LiveRender; known: ReadonlySet<number>; limit?: number;
  onShow: (chapter: number, segment: string) => void;
}) {
  const needed = [...new Set(live.working.flatMap((item) => item.chapter === null ? [] : [item.chapter - 1]))]
    .filter((one) => known.has(one));
  const pages = useQueries({
    queries: needed.map((one) => ({ queryKey: ["chapter", surface, one, EVERYTHING, ""],
                                    queryFn: () => api.chapter(surface, one, EVERYTHING, "") })),
  });
  const wordsOf = (item: WorkingPassage): PassageRow | undefined => item.chapter === null ? undefined
    : pages[needed.indexOf(item.chapter - 1)]?.data?.rows.find((one) => item.segment_ids.includes(one.segment_id));
  // Spoken before checked, so the one line a small bar has room for is one being spoken.
  const busy = live.working.filter((item) => item.stage !== "next")
    .sort((a, b) => Number(b.stage === "speaking") - Number(a.stage === "speaking"));
  const shown = busy.slice(0, limit);
  const waiting = live.working.length - busy.length;
  // As tall as it has been, so the text under it stays put while passages come and go.
  const [most, setMost] = useState(1);
  if (shown.length > most) setMost(shown.length);
  return (
    <section className="making" aria-label="Being made now" style={{ minHeight: `${most * 1.8 + (limit === undefined ? 1.5 : 0)}rem` }}>
      {shown.map((item) => {
        const said = wordsOf(item);
        const chapter = item.chapter;
        const inBook = chapter !== null && known.has(chapter - 1);
        return (
          <button key={`${chapter}:${item.segment_ids.join()}`} type="button" disabled={!said}
                  onClick={() => { if (said && chapter !== null) onShow(chapter - 1, said.segment_id); }}>
            <span className={`badge stage-${item.stage}`}>{STAGE_WORDS[item.stage] ?? item.stage}</span>
            <span className="words">{said ? <><strong>{said.speaker}</strong> {said.text}</>
              : inBook ? "…" : "The spoken opening or ending"}</span>
            <span className="quiet">{inBook && `chapter ${chapter}`}{item.rejected > 0 && ` · try ${item.rejected + 1}`}
              {item.node && <span className="node"> · {item.node}</span>}</span>
          </button>
        );
      })}
      {busy.length === 0 && <p className="quiet">{live.working.length > 0 ? "Waiting for a speech node…" : live.words}</p>}
      {limit === undefined && busy.length > 0 && waiting > 0 && (
        <p className="quiet">{waiting} more wait{waiting === 1 ? "s" : ""} for a node.</p>
      )}
    </section>
  );
}

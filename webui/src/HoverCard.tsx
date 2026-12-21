// The card shown while hovering (or after clicking) a passage: its basic facts, all from the server.
import type { PassageRow } from "./api.gen";
import { slotColour } from "./colours";

export interface Hovered {
  row: PassageRow;
  rect: DOMRect;
}

const FLAG_WORDS: Record<string, string> = {
  review: "flagged for review",
  unassigned: "no speaker yet",
  failed: "failed to render",
  corrected: "words corrected for reading aloud",
};

const RENDER_WORDS: Record<PassageRow["render"]["state"], string> = {
  none: "not rendered",
  rendering: "rendering now",
  accepted: "take in use",
  accepted_unfinished: "take accepted, chapter not assembled yet",
  out_of_date: "take out of date",
  rejected: "take rejected",
  failed: "failed",
};

interface HoverCardProps {
  hovered: Hovered;
  pinned: boolean;
  palette: readonly string[];
  onClose: () => void;
}

export function HoverCard({ hovered, pinned, palette, onClose }: HoverCardProps) {
  const { row, rect } = hovered;
  const below = rect.bottom + 8;
  const top = below + 220 > window.innerHeight ? Math.max(8, rect.top - 228) : below;
  const left = Math.min(Math.max(8, rect.left), window.innerWidth - 380);
  return (
    <div className={`hover-card${pinned ? " pinned" : ""}`} style={{ top, left }} role="dialog"
         aria-label={`Passage ${row.segment_id}`}>
      <div className="who">
        {row.colour_slots.map((slot, index) => (
          <span key={index} className="swatch" style={{ background: slotColour(palette, slot) ?? "transparent" }} />
        ))}
        <strong>{row.speaker}</strong> <span className="quiet">· {row.kind}</span>
        {pinned && <button type="button" className="close" onClick={onClose} aria-label="Close">×</button>}
      </div>
      {row.direction && <div><span className="quiet">Direction:</span> {row.direction}</div>}
      {row.cues.map((cue, index) => <div key={index}>{cue.label}</div>)}
      {row.book_text !== null && <div><span className="quiet">The book says:</span> {row.book_text}</div>}
      {row.flags.length > 0 && <div className="flags">{row.flags.map((flag) => FLAG_WORDS[flag] ?? flag).join(" · ")}</div>}
      {row.ignored && <div className="flags">left out of the audiobook</div>}
      {row.pending && <div className="flags">unsaved change</div>}
      <div className="quiet">Audio: {RENDER_WORDS[row.render.state]}</div>
      <div className="quiet ids">{row.segment_id} · paragraph {row.block_id}</div>
    </div>
  );
}

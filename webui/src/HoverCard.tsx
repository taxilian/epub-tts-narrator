// The card shown while hovering (or after clicking) a passage: its basic facts, all from the server; pinned, the
// passage's actions (review_flows, as review-ui offers them) and listening from it.
import type { FlowRow, LiveTake, PassageRow } from "./api.gen";
import { slotColour } from "./colours";
import { STAGE_WORDS } from "./live";

export interface Hovered {
  row: PassageRow;
  rect: DOMRect;
  chapter: number;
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
  flows?: readonly FlowRow[] | undefined;
  onFlow?: (flow: string) => void;
  onListen?: () => void;
  /** Hear this passage in another voice (the cast's trial). */
  onTry?: () => void;
  /** The take a web render accepted for it just now, before its chapter is assembled. */
  live?: LiveTake | undefined;
  /** What that render does with it at this moment. */
  stage?: string | undefined;
  onPlayLive?: (take: LiveTake) => void;
}

export function HoverCard({ hovered, pinned, palette, onClose, flows, onFlow, onListen, onTry, live, stage, onPlayLive }: HoverCardProps) {
  const { row, rect } = hovered;
  const below = rect.bottom + 8;
  const height = pinned ? 380 : 220;
  const top = below + height > window.innerHeight ? Math.max(8, rect.top - height - 8) : below;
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
      <div className="quiet">Audio: {stage ? `${STAGE_WORDS[stage] ?? stage} in this render` : live ? "take accepted in this render just now" : RENDER_WORDS[row.render.state]}</div>
      <div className="quiet ids">{row.segment_id} · paragraph {row.block_id}</div>
      {pinned && flows && onFlow && (
        <div className="card-actions">
          {flows.filter((flow) => flow.available && flow.menu).map((flow) => (
            <button key={flow.id} type="button" className="small" title={flow.help} onClick={() => onFlow(flow.id)}>
              {flow.label}{flow.keys && <kbd>{flow.keys.split(",")[0]}</kbd>}
            </button>
          ))}
          {live?.audio && onPlayLive && (
            <button type="button" className="small" onClick={() => onPlayLive(live)}>Play the new take</button>
          )}
          {onListen && (live?.audio || row.render.state !== "none") && (
            <button type="button" className="small" onClick={onListen}>Listen from here <kbd>l</kbd></button>
          )}
          {onTry && <button type="button" className="small" onClick={onTry}
                            title="Select several passages to hear them together">Hear it in another voice</button>}
        </div>
      )}
    </div>
  );
}

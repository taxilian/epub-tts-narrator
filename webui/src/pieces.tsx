// Words with tones (accent_review, cast_editors, run_views): each tone word ("bold warn") is a CSS class.
import type { ToneLine } from "./api.gen";

export function toneClass(tone: string): string | undefined {
  const words = tone.split(/\s+/).filter(Boolean);
  return words.length ? words.map((word) => `tone-${word}`).join(" ") : undefined;
}

export function Pieces({ pieces }: { pieces: readonly ToneLine[] }) {
  return <>{pieces.map((piece, index) => <span key={index} className={toneClass(piece.tone)}>{piece.text}</span>)}</>;
}

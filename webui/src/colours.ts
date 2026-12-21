// How a passage is drawn from what the server decided: its colour slots, its reader and its flags.
// The server owns who gets which slot (review_tui_model.role_slots); this only turns slots into styles.
import type { PassageRow } from "./api.gen";

export interface PassageStyle {
  color: string | undefined;
  fontStyle: "italic" | "normal";
  fontWeight: "bold" | "normal";
  tint: string | undefined;
  unassigned: boolean;
}

export function slotColour(palette: readonly string[], slot: number | null | undefined): string | undefined {
  if (slot === null || slot === undefined || palette.length === 0) return undefined;
  return palette[slot % palette.length];
}

export function passageStyle(row: PassageRow, palette: readonly string[]): PassageStyle {
  const unassigned = row.role_ids.length === 0 && row.kind !== "narration" && row.kind !== "heading";
  const colour = slotColour(palette, row.colour_slots[0]);
  const narration = row.reader !== null;
  return {
    color: unassigned ? undefined : narration && row.reader === "main" ? undefined : colour,
    fontStyle: narration ? "italic" : "normal",
    fontWeight: unassigned ? "bold" : "normal",
    // Another narration reader (a viewpoint narrator, a first-person teller) tints its paragraph.
    tint: narration && row.reader === "other" ? colour : undefined,
    unassigned,
  };
}

/** Where a small speaker label opens the passage: a spoken passage whose speakers differ from the last spoken one. */
export function labelledPassages(rows: readonly PassageRow[]): Set<string> {
  const labelled = new Set<string>();
  let last = "";
  for (const row of rows) {
    if (row.reader !== null || row.kind === "heading") continue;
    const who = row.role_ids.join("&") || "?";
    if (who !== last) labelled.add(row.segment_id);
    last = who;
  }
  return labelled;
}

/** The row's text cut at its search matches: [text, isMatch] pieces. */
export function highlighted(text: string, matches: readonly (readonly number[])[]): [string, boolean][] {
  const pieces: [string, boolean][] = [];
  let position = 0;
  for (const span of matches) {
    const start = span[0] ?? 0;
    const end = span[1] ?? start;
    if (start > position) pieces.push([text.slice(position, start), false]);
    pieces.push([text.slice(start, end), true]);
    position = end;
  }
  if (position < text.length || pieces.length === 0) pieces.push([text.slice(position), false]);
  return pieces;
}

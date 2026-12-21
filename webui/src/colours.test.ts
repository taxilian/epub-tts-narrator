import { describe, expect, it } from "vitest";
import type { PassageRow } from "./api.gen";
import { highlighted, labelledPassages, passageStyle, slotColour } from "./colours";

function row(overrides: Partial<PassageRow>): PassageRow {
  return {
    segment_id: "s1", block_id: "b1", start: 0, end: 5, text: "Hello", book_text: null, kind: "dialogue",
    role_ids: ["mara"], labels: ["Mara"], speaker: "Mara", colour_slots: [0], reader: null, direction: "",
    cues: [], flags: [], ignored: false, pending: false, paragraph_start: true,
    render: { state: "none", attempt: null, duration: null, request_hash: null, basis: null },
    time_range: null, matches: [], ...overrides,
  };
}

const palette = ["#ff0000", "#00ff00"];

describe("passageStyle", () => {
  it("colours a speaker by its slot", () => {
    expect(passageStyle(row({}), palette).color).toBe("#ff0000");
  });
  it("leaves the main narrator uncoloured and italic", () => {
    const style = passageStyle(row({ kind: "narration", reader: "main", colour_slots: [null] }), palette);
    expect(style.color).toBeUndefined();
    expect(style.fontStyle).toBe("italic");
    expect(style.tint).toBeUndefined();
  });
  it("tints another narration reader's text", () => {
    const style = passageStyle(row({ kind: "narration", reader: "other", colour_slots: [1] }), palette);
    expect(style.tint).toBe("#00ff00");
  });
  it("marks spoken text without a speaker", () => {
    const style = passageStyle(row({ role_ids: [], colour_slots: [] }), palette);
    expect(style.unassigned).toBe(true);
    expect(style.color).toBeUndefined();
  });
});

describe("slotColour", () => {
  it("has no colour without a slot", () => {
    expect(slotColour(palette, null)).toBeUndefined();
  });
});

describe("labelledPassages", () => {
  it("labels a spoken passage only when its speaker changes", () => {
    const rows = [
      row({ segment_id: "a" }),
      row({ segment_id: "n", kind: "narration", reader: "main", role_ids: ["narrator"] }),
      row({ segment_id: "b" }),
      row({ segment_id: "c", role_ids: ["tom"] }),
    ];
    expect([...labelledPassages(rows)]).toEqual(["a", "c"]);
  });
});

describe("highlighted", () => {
  it("cuts text at its matches", () => {
    expect(highlighted("say hello now", [[4, 9]])).toEqual([["say ", false], ["hello", true], [" now", false]]);
  });
  it("keeps text without matches whole", () => {
    expect(highlighted("plain", [])).toEqual([["plain", false]]);
  });
});

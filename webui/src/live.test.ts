import { describe, expect, it } from "vitest";
import type { LiveRender, PassageRow } from "./api.gen";
import { followedChapter, isReady, makingByChapter, mergeLive, tracksFrom } from "./live";

function render(over: Partial<LiveRender>): LiveRender {
  return { job_id: "j1", title: "render", state: "running", words: "", run_surface: null, chapters: {}, takes: {}, seq: 0,
           working: [], failed: {}, ...over };
}

function passage(id: string, state: PassageRow["render"]["state"] = "none"): PassageRow {
  return { segment_id: id, block_id: "b1", text: id, book_text: null, kind: "dialogue", role_ids: ["r1"], colour_slots: [1],
           speaker: `speaker of ${id}`, reader: null, direction: "", flags: [], pending: false, ignored: false,
           start: 0, end: 1, labels: [], time_range: null, paragraph_start: true, matches: [], cues: [],
           render: { state, attempt: null, duration: null, request_hash: null, basis: null } };
}

const working = (chapter: number | null, ...segments: string[]) =>
  ({ chapter, segment_ids: segments, stage: "speaking", node: "local", rejected: 0 });

describe("mergeLive", () => {
  const old = render({ takes: { s1: { chapter: 1, audio: "/a" } }, seq: 1 });

  it("adds the new takes to those it had", () => {
    const next = render({ takes: { s2: { chapter: 1, audio: "/b" } }, seq: 2, chapters: { "1": "rendering" } });
    expect(mergeLive(old, next)?.takes).toEqual({ s1: { chapter: 1, audio: "/a" }, s2: { chapter: 1, audio: "/b" } });
    expect(mergeLive(old, next)?.chapters).toEqual({ "1": "rendering" });
  });

  it("starts over for another render, and ends with it", () => {
    expect(mergeLive(old, render({ job_id: "j2" }))?.takes).toEqual({});
    expect(mergeLive(old, null)).toBeNull();
  });
});

describe("followedChapter", () => {
  const known = new Set([0, 1, 2]);

  it("stays with its chapter until it is through, then goes to the earliest being made", () => {
    const both = render({ chapters: { "1": "rendering", "2": "rendering" }, working: [working(1, "s1"), working(2, "s9")] });
    expect(followedChapter(both, null, known)).toBe(0);
    expect(followedChapter(both, 1, known)).toBe(1);
    expect(followedChapter({ ...both, chapters: { "1": "rendering", "2": "done" } }, 1, known)).toBe(0);
  });

  it("stays where it is while nothing is being made, and never goes to the spoken opening", () => {
    expect(followedChapter(render({ chapters: { "2": "done" } }), 1, known)).toBe(1);
    expect(followedChapter(render({ chapters: { "5": "rendering" }, working: [working(5, "opening")] }), null, known)).toBeNull();
  });
});

it("counts passages being made under the page's chapter numbers", () => {
  expect([...makingByChapter(render({ working: [working(3, "s1", "s2")] })).entries()].map(([chapter, found]) => [chapter, Object.keys(found)]))
    .toEqual([[2, ["s1", "s2"]]]);
});

it("does not call an earlier take ready while its chapter renders again", () => {
  expect(isReady(passage("s1", "accepted"), {}, "rendering")).toBe(false);
  expect(isReady(passage("s1", "accepted"), {}, "queued")).toBe(false);
  expect(isReady(passage("s1", "accepted"), {}, "done")).toBe(true);
  expect(isReady(passage("s1"), { s1: { chapter: 1, audio: "/a" } }, "rendering")).toBe(true);
});

it("plays every take there is from a passage on, a shared one once", () => {
  const rows = ["s1", "s2", "s3", "s4", "s5"].map((id) => passage(id));
  const takes = { s2: { chapter: 1, audio: "/a" }, s3: { chapter: 1, audio: "/a" }, s5: { chapter: 1, audio: "/c" } };
  expect(tracksFrom(rows, 0, takes).map((track) => track.segmentId)).toEqual(["s2", "s5"]);
  expect(tracksFrom(rows, 3, takes).map((track) => track.audio)).toEqual(["/c"]);
  expect(tracksFrom(rows, 0, {})).toEqual([]);
});

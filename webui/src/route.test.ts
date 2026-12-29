import { describe, expect, it } from "vitest";
import type { JobSummary, LibraryBook } from "./api.gen";
import { activityHref, commandHref, jobHref, oldAddress, parseRoute, SHARED_VOICES, viewHref, withLogin } from "./route";

const book = (slug: string, id: string): LibraryBook => ({
  book_id: id, slug, name: slug, root: "runs", title: slug, authors: [], chapters: 1, state: "published", stage: null, ready: true,
  continues: null, chain: id, render: { status: null, published: false }, in_use: [],
});
const books = [book("malachi-youngdragonlord", "0:malachi-youngdragonlord"), book("worm", "0:series/worm")];
const job = (values: Partial<JobSummary>): JobSummary => ({
  job_id: "J_1", key: "renderer:cast", command: "cast", title: "cast", state: "running", status: null, words: "", started: 0,
  ended: null, books: ["0:series/worm"], questions: 0, view_kind: null, held: false, outside: false, counter: 0, next_job: null, then: null,
  can_run_again: false, ...values,
});

describe("a book's addresses", () => {
  it("are its name and the view", () => {
    expect(viewHref("malachi-youngdragonlord", "cast")).toBe("/malachi-youngdragonlord/cast");
    expect(parseRoute("/malachi-youngdragonlord/cast")).toEqual(
      { page: "view", book: "malachi-youngdragonlord", view: "cast", item: null });
    expect(parseRoute("/worm")).toEqual({ page: "view", book: "worm", view: "read", item: null });
    expect(parseRoute("/worm/accents/old%20hob/")).toEqual({ page: "view", book: "worm", view: "accents", item: "old hob" });
  });
  it("round-trip whatever they name", () => {
    for (const item of ["old hob", "a/b", "ëlla", "50%"]) {
      expect(parseRoute(viewHref("worm", "cast", item))).toEqual({ page: "view", book: "worm", view: "cast", item });
    }
    expect(commandHref("renderer:cast", "worm")).toBe("/worm/commands/renderer:cast");
    expect(parseRoute("/worm/commands/renderer:cast")).toEqual({ page: "commands", book: "worm", command: "renderer:cast" });
    expect(parseRoute("/activity/J_1")).toEqual({ page: "activity", book: null, job: "J_1" });
  });
  it("say when there is no such page", () => {
    expect(parseRoute("/worm/nothing").page).toBe("unknown");
    expect(parseRoute("/worm/cast/mara/more").page).toBe("unknown");
    expect(parseRoute("/%E0%A4%A")).toEqual({ page: "view", book: "%E0%A4%A", view: "read", item: null });
  });
});

describe("where a job is shown", () => {
  it("is its book's view when it is that view's screen", () => {
    expect(jobHref(job({ view_kind: "cast" }), books)).toBe("/worm/cast");
    expect(jobHref(job({}), books)).toBe("/worm/activity/J_1");
    expect(jobHref(job({ view_kind: "cast", books: [SHARED_VOICES] }), books)).toBe("/shared-voices/cast");
    expect(jobHref(job({ books: [] }), books)).toBe(activityHref("J_1"));
    expect(jobHref(job({ books: books.map((item) => item.book_id), view_kind: "render" }), books)).toBe("/activity/J_1");
  });
});

describe("addresses from before", () => {
  it("lead to what they meant", () => {
    expect(oldAddress("#/book/0:series%2Fworm", books, [])).toBe("/worm/read");
    expect(oldAddress("#/jobs/J_1", books, [job({ view_kind: "cast" })])).toBe("/worm/cast");
    expect(oldAddress("#/commands?book=0:series/worm", books, [])).toBe("/worm/commands");
    expect(oldAddress("#/", books, [])).toBe("/books");
  });
  it("lead nowhere when that is gone", () => {
    expect(oldAddress("#/jobs/gone", books, [])).toBeNull();
    expect(oldAddress("#/book/0:gone", books, [])).toBeNull();
  });
});

describe("the login at the shared address", () => {
  it("stays in the address of every page", () => {
    expect(withLogin("/worm/cast", "?login=t-1")).toBe("/worm/cast?login=t-1");
    expect(withLogin("/worm/cast", "")).toBe("/worm/cast");
    expect(withLogin("/worm/cast?login=t-1", "?login=t-1")).toBe("/worm/cast?login=t-1");
  });
});

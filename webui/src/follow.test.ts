import { describe, expect, it } from "vitest";
import { follows, HOLD_MS, movedAway } from "./follow";

const drawn = { scrollHeight: 500, clientHeight: 100 };
const box = (scrollTop: number, clientHeight = 100) => ({ scrollHeight: 500, scrollTop, clientHeight });

describe("a box that follows its newest entry", () => {
  it("stops when the person scrolls back and goes on when they return to the end", () => {
    const away = movedAway(box(120), drawn, null, 1000);
    expect(follows(away, 2000)).toBe(false);
    expect(follows(movedAway(box(395), drawn, away, 3000), 3000)).toBe(true);
  });

  it("goes on by itself once the person has not scrolled for a while", () => {
    const away = movedAway(box(120), drawn, null, 1000);
    expect(follows(away, 1000 + HOLD_MS)).toBe(false);
    expect(follows(away, 1001 + HOLD_MS)).toBe(true);
  });

  it("does not take the page moving a box for the person's scrolling", () => {
    const closed = box(0, 0), narrower = { ...box(395), scrollHeight: 900 };
    for (const moved of [closed, narrower]) {
      expect(movedAway(moved, drawn, null, 1000)).toBeNull();
      expect(movedAway(moved, drawn, 700, 1000)).toBe(700);
    }
  });
});

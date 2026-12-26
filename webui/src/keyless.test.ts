import { describe, expect, it } from "vitest";
import { withoutKeys } from "./keyless";

describe("a dialog's help on a touch screen", () => {
  it("leaves out which keys answer it", () => {
    expect(withoutKeys("Plain words, never cut. Ctrl+S keeps it · Escape cancels")).toBe("Plain words, never cut.");
    expect(withoutKeys("Enter chooses · Escape cancels")).toBe("");
    expect(withoutKeys("s saves · d discards · Enter chooses · Escape stays")).toBe("");
    expect(withoutKeys("Same names first · type to filter · Enter chooses · Escape cancels")).toBe("Same names first");
    expect(withoutKeys("Type to filter by accent · Enter chooses · Escape cancels\n* seldom heard."))
      .toBe("Type to filter by accent\n* seldom heard.");
  });
  it("keeps everything else as it is", () => {
    const words = "One word as the book writes it, e.g. Zandramas";
    expect(withoutKeys(words)).toBe(words);
    expect(withoutKeys("Leave it empty for none.")).toBe("Leave it empty for none.");
  });
});

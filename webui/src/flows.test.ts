import { describe, expect, it } from "vitest";
import type { FlowRow } from "./api.gen";
import { matches } from "./FlowDialog";
import { flowForKey, keyName } from "./flows";

function key(init: { key: string; ctrlKey?: boolean; metaKey?: boolean; shiftKey?: boolean }): KeyboardEvent {
  return { ctrlKey: false, metaKey: false, shiftKey: false, ...init } as KeyboardEvent;
}

const flow = (id: string, keys: string, available = true): FlowRow =>
  ({ id, label: id, keys, help: "", available, menu: true, scope: "passage" });

describe("review-ui keys on the page", () => {
  it("names keys as the terminal does", () => {
    expect(keyName(key({ key: "e" }))).toBe("e");
    expect(keyName(key({ key: "I", shiftKey: true }))).toBe("I");
    expect(keyName(key({ key: "s", shiftKey: true }))).toBe("S");
    expect(keyName(key({ key: "F2" }))).toBe("f2");
    expect(keyName(key({ key: "s", ctrlKey: true }))).toBe("ctrl+s");
    expect(keyName(key({ key: "s", metaKey: true }))).toBe("ctrl+s");
  });

  it("starts the action whose keys include the key, never one that is not offered now", () => {
    const flows = [flow("speaker", "e,f2"), flow("save", "S,ctrl+s"), flow("voices", "v", false)];
    expect(flowForKey(flows, key({ key: "F2" }))?.id).toBe("speaker");
    expect(flowForKey(flows, key({ key: "S" }))?.id).toBe("save");
    expect(flowForKey(flows, key({ key: "s" }))).toBeUndefined();
    expect(flowForKey(flows, key({ key: "v" }))).toBeUndefined();
  });
});

describe("filtering a list", () => {
  it("needs every typed word, in any case and order", () => {
    expect(matches("Mara Venn", "venn ma")).toBe(true);
    expect(matches("Mara Venn", "lena")).toBe(false);
    expect(matches("anything", "  ")).toBe(true);
  });
});

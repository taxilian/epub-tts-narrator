import { describe, expect, it, vi } from "vitest";
vi.mock("./recorder.worklet.js?url&no-inline", () => ({ default: "/recorder.worklet.js" }));
const { levelOf, meterOf, processingOf, wavOf } = await import("./recorder");

describe("a recording", () => {
  it("is kept sample for sample, as floats at its own rate", async () => {
    const pieces = [Float32Array.of(0, 0.5, -0.25), Float32Array.of(1.25)];
    const bytes = new DataView(await wavOf(pieces, 44100).arrayBuffer());
    const word = (at: number) => String.fromCharCode(...[0, 1, 2, 3].map((i) => bytes.getUint8(at + i)));
    expect([word(0), word(8), word(12), word(38), word(50)]).toEqual(["RIFF", "WAVE", "fmt ", "fact", "data"]);
    expect(bytes.getUint32(4, true)).toBe(bytes.byteLength - 8);
    expect([bytes.getUint16(20, true), bytes.getUint16(22, true), bytes.getUint32(24, true), bytes.getUint16(34, true)])
      .toEqual([3, 1, 44100, 32]);
    expect(bytes.getUint32(54, true)).toBe(16);
    expect([0, 1, 2, 3].map((i) => bytes.getFloat32(58 + 4 * i, true))).toEqual([0, 0.5, -0.25, 1.25]);
  });

  it("shows its level between -60 dB and full scale", () => {
    expect(levelOf(Float32Array.of(0.5, -0.5))).toEqual({ peak: 0.5, rms: 0.5 });
    expect([meterOf(0), meterOf(0.001), meterOf(1), meterOf(4)]).toEqual([0, 0, 1, 1]);
    expect(meterOf(0.1)).toBeCloseTo(2 / 3);
  });
});

describe("what the browser does to the sound", () => {
  it("is told apart from what it does not say", () => {
    expect(processingOf({ echoCancellation: false, noiseSuppression: false, autoGainControl: false }))
      .toEqual({ on: [], unknown: [] });
    expect(processingOf({ echoCancellation: true })).toEqual({ on: ["echoCancellation"],
                                                              unknown: ["noiseSuppression", "autoGainControl"] });
  });
});

// Runs on the browser's audio thread (AudioWorklet): hands the microphone's samples to the page exactly as they are,
// as 32-bit floats, in pieces small enough for a level meter. Nothing is encoded, so nothing is lost.
/* global AudioWorkletProcessor, registerProcessor */
const PIECE = 2048;

class ClipRecorder extends AudioWorkletProcessor {
  constructor() {
    super();
    this.piece = new Float32Array(PIECE);
    this.used = 0;
    this.stopping = false;
    this.port.onmessage = () => { this.stopping = true; };
  }

  hand() {
    if (this.used) this.port.postMessage(this.piece.slice(0, this.used));
    this.used = 0;
  }

  process(inputs) {
    const channels = inputs[0] ?? [];
    const length = channels[0]?.length ?? 0;
    for (let at = 0; at < length; at += 1) {
      let sum = 0;
      for (const channel of channels) sum += channel[at];
      this.piece[this.used] = sum / channels.length;
      this.used += 1;
      if (this.used === PIECE) this.hand();
    }
    if (!this.stopping) return true;
    this.hand();
    this.port.postMessage("done");
    return false;
  }
}

registerProcessor("clip-recorder", ClipRecorder);

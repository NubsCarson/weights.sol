// Offline 16 kHz mono microphone recorder with live RMS level metering and optional
// Voice Activity Detection (VAD) auto-stop for hands-free Moonshine-Tiny STT.

export function resampleTo16kMono(input: Float32Array, sourceRate: number): Float32Array {
  if (input.length === 0) return new Float32Array(0);
  const targetRate = 16_000;
  if (Math.abs(sourceRate - targetRate) < 1) {
    return Float32Array.from(input);
  }
  const ratio = sourceRate / targetRate;
  const outLength = Math.max(1, Math.floor(input.length / ratio));
  const out = new Float32Array(outLength);
  for (let i = 0; i < outLength; i += 1) {
    const pos = i * ratio;
    const lo = Math.floor(pos);
    const hi = Math.min(input.length - 1, lo + 1);
    const frac = pos - lo;
    out[i] = input[lo] * (1 - frac) + input[hi] * frac;
  }
  return out;
}

export function trimSilencePcm16k(
  pcm: Float32Array,
  threshold = 0.008,
  padSamples = 2_400,
): Float32Array {
  let start = 0;
  let end = pcm.length - 1;
  while (start < pcm.length && Math.abs(pcm[start]) < threshold) {
    start += 1;
  }
  while (end > start && Math.abs(pcm[end]) < threshold) {
    end -= 1;
  }
  if (start >= end) {
    return pcm;
  }
  const paddedStart = Math.max(0, start - padSamples);
  const paddedEnd = Math.min(pcm.length, end + padSamples);
  return pcm.slice(paddedStart, paddedEnd);
}

const WORKLET_PROCESSOR_CODE = `
class PcmCaptureProcessor extends AudioWorkletProcessor {
  process(inputs) {
    const input = inputs[0];
    if (input && input[0] && input[0].length > 0) {
      const copy = new Float32Array(input[0].length);
      copy.set(input[0]);
      this.port.postMessage(copy, [copy.buffer]);
    }
    return true;
  }
}
registerProcessor("weights-pcm-capture", PcmCaptureProcessor);
`;

export interface MicCaptureOptions {
  readonly vadAutoStop?: boolean;
  readonly speechRmsThreshold?: number;
  readonly silenceDurationMs?: number;
  readonly minSpeechMs?: number;
  readonly maxRecordMs?: number;
  readonly liveSnapshotIntervalMs?: number;
  readonly onLevel?: (level: number) => void;
  readonly onSpeechState?: (speaking: boolean) => void;
  readonly onLiveSnapshot?: (pcm16k: Float32Array) => void;
  readonly onAutoStop?: (pcm16k: Float32Array) => void;
}

export class OfflineMicCapture {
  private stream: MediaStream | null = null;
  private audioCtx: AudioContext | null = null;
  private sourceNode: MediaStreamAudioSourceNode | null = null;
  private captureNode: AudioWorkletNode | ScriptProcessorNode | null = null;
  private sinkGain: GainNode | null = null;
  private workletUrl: string | null = null;

  private chunks: Float32Array[] = [];
  private totalSamples = 0;
  private preRollChunks: Float32Array[] = [];
  private preRollSamples = 0;
  private sampleRate = 48_000;
  private stopped = false;

  private noiseFloor = 0.008;
  private noiseSamples = 0;
  private speechStartedAt = 0;
  private lastSpeechAt = 0;
  private lastSnapshotAt = 0;
  private speechDetected = false;
  private startedAt = 0;

  private readonly options: MicCaptureOptions;

  constructor(options: MicCaptureOptions = {}) {
    this.options = options;
  }

  async start(): Promise<void> {
    if (!navigator.mediaDevices?.getUserMedia) {
      throw new Error("Microphone capture is not available in this browser.");
    }
    this.stopped = false;
    this.chunks = [];
    this.totalSamples = 0;
    this.preRollChunks = [];
    this.preRollSamples = 0;
    this.noiseFloor = 0.008;
    this.noiseSamples = 0;
    this.speechDetected = false;
    this.speechStartedAt = 0;
    this.lastSpeechAt = 0;
    this.lastSnapshotAt = 0;
    this.startedAt = performance.now();

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
      },
    });
    if (this.stopped) {
      for (const t of stream.getTracks()) t.stop();
      return;
    }
    this.stream = stream;

    const AudioCtor =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
    const ctx = new AudioCtor();
    if (ctx.state === "suspended") {
      await ctx.resume().catch(() => {});
    }
    this.audioCtx = ctx;
    this.sampleRate = ctx.sampleRate || 48_000;

    const source = ctx.createMediaStreamSource(stream);
    this.sourceNode = source;

    const sinkGain = ctx.createGain();
    sinkGain.gain.value = 0;
    sinkGain.connect(ctx.destination);
    this.sinkGain = sinkGain;

    let wiredWorklet = false;
    if (ctx.audioWorklet && typeof AudioWorkletNode !== "undefined") {
      try {
        const blob = new Blob([WORKLET_PROCESSOR_CODE], { type: "application/javascript" });
        this.workletUrl = URL.createObjectURL(blob);
        await ctx.audioWorklet.addModule(this.workletUrl);
        if (this.stopped) return;
        const workletNode = new AudioWorkletNode(ctx, "weights-pcm-capture");
        workletNode.port.onmessage = (event: MessageEvent<Float32Array>) => {
          if (event.data instanceof Float32Array) {
            this.handlePcmFrame(event.data);
          }
        };
        source.connect(workletNode);
        workletNode.connect(sinkGain);
        this.captureNode = workletNode;
        wiredWorklet = true;
      } catch {
        wiredWorklet = false;
      }
    }

    if (!wiredWorklet && typeof ctx.createScriptProcessor === "function") {
      const proc = ctx.createScriptProcessor(4096, 1, 1);
      proc.onaudioprocess = (event: AudioProcessingEvent) => {
        const channel = event.inputBuffer.getChannelData(0);
        this.handlePcmFrame(Float32Array.from(channel));
      };
      source.connect(proc);
      proc.connect(sinkGain);
      this.captureNode = proc;
    }
  }

  private handlePcmFrame(frame: Float32Array): void {
    if (this.stopped || frame.length === 0) return;

    let sumSq = 0;
    for (let i = 0; i < frame.length; i += 1) {
      sumSq += frame[i] * frame[i];
    }
    const rms = Math.sqrt(sumSq / frame.length);
    const level = Math.min(1, rms * 6.5);
    this.options.onLevel?.(level);

    const now = performance.now();
    const snapshotIntervalMs = this.options.liveSnapshotIntervalMs ?? 450;

    if (!this.options.vadAutoStop) {
      this.chunks.push(frame);
      this.totalSamples += frame.length;
      if (
        this.options.onLiveSnapshot &&
        this.totalSamples >= Math.floor(this.sampleRate * 0.45) &&
        now - this.lastSnapshotAt >= snapshotIntervalMs
      ) {
        this.lastSnapshotAt = now;
        this.options.onLiveSnapshot(this.buildSnapshotPcm16k());
      }
      const maxRecordMs = this.options.maxRecordMs ?? 30_000;
      if (now - this.startedAt >= maxRecordMs) {
        const pcm = this.stopAndGetPcm16k();
        this.options.onAutoStop?.(pcm);
      }
      return;
    }

    // Calibrate adaptive ambient noise floor during the first ~280ms and while idle
    if (!this.speechDetected) {
      if (this.noiseSamples < 10) {
        this.noiseFloor =
          this.noiseSamples === 0 ? rms : this.noiseFloor * 0.7 + rms * 0.3;
        this.noiseSamples += 1;
      } else if (rms < this.noiseFloor * 1.9) {
        this.noiseFloor = this.noiseFloor * 0.94 + rms * 0.06;
      }
    }

    const baseThreshold = this.options.speechRmsThreshold ?? 0.02;
    const speechThreshold = Math.max(baseThreshold, Math.min(0.085, this.noiseFloor * 2.5 + 0.007));
    const minSpeechMs = this.options.minSpeechMs ?? 170;
    const silenceDurationMs = this.options.silenceDurationMs ?? 750;
    const maxSpeechMs = this.options.maxRecordMs ?? 20_000;

    if (!this.speechDetected) {
      const maxPreRollSamples = Math.floor(this.sampleRate * 0.4);
      this.preRollChunks.push(frame);
      this.preRollSamples += frame.length;
      while (this.preRollSamples > maxPreRollSamples && this.preRollChunks.length > 1) {
        const dropped = this.preRollChunks.shift();
        if (dropped) this.preRollSamples -= dropped.length;
      }

      if (rms >= speechThreshold) {
        if (this.speechStartedAt === 0) {
          this.speechStartedAt = now;
        }
        this.lastSpeechAt = now;
        if (now - this.speechStartedAt >= minSpeechMs) {
          this.speechDetected = true;
          this.chunks = [...this.preRollChunks];
          this.totalSamples = this.preRollSamples;
          this.preRollChunks = [];
          this.preRollSamples = 0;
          this.lastSnapshotAt = now;
          this.options.onSpeechState?.(true);
        }
      } else if (this.speechStartedAt > 0 && now - this.lastSpeechAt > 220) {
        this.speechStartedAt = 0;
      }
      return;
    }

    this.chunks.push(frame);
    this.totalSamples += frame.length;

    if (rms >= speechThreshold * 0.72) {
      this.lastSpeechAt = now;
    }

    if (
      this.options.onLiveSnapshot &&
      this.totalSamples >= Math.floor(this.sampleRate * 0.45) &&
      now - this.lastSnapshotAt >= snapshotIntervalMs
    ) {
      this.lastSnapshotAt = now;
      this.options.onLiveSnapshot(this.buildSnapshotPcm16k());
    }

    const elapsedSpeechMs = now - this.speechStartedAt;
    if (now - this.lastSpeechAt >= silenceDurationMs || elapsedSpeechMs >= maxSpeechMs) {
      this.options.onSpeechState?.(false);
      const pcm = this.stopAndGetPcm16k();
      this.options.onAutoStop?.(pcm);
    }
  }

  private buildSnapshotPcm16k(): Float32Array {
    const merged = new Float32Array(this.totalSamples);
    let offset = 0;
    for (const chunk of this.chunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    return trimSilencePcm16k(resampleTo16kMono(merged, this.sampleRate));
  }

  hasRecordedAudio(): boolean {
    return this.totalSamples > Math.floor(this.sampleRate * 0.25);
  }

  stopAndGetPcm16k(): Float32Array {
    const activeChunks = this.chunks.length > 0 ? this.chunks : this.preRollChunks;
    const activeTotal = this.chunks.length > 0 ? this.totalSamples : this.preRollSamples;
    const merged = new Float32Array(activeTotal);
    let offset = 0;
    for (const chunk of activeChunks) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    const rate = this.sampleRate;
    this.cancel();
    if (merged.length === 0) return new Float32Array(0);
    return trimSilencePcm16k(resampleTo16kMono(merged, rate));
  }

  cancel(): void {
    this.stopped = true;
    this.options.onLevel?.(0);
    if (this.captureNode) {
      try {
        this.captureNode.disconnect();
      } catch {
        // ignore
      }
      this.captureNode = null;
    }
    if (this.sourceNode) {
      try {
        this.sourceNode.disconnect();
      } catch {
        // ignore
      }
      this.sourceNode = null;
    }
    if (this.sinkGain) {
      try {
        this.sinkGain.disconnect();
      } catch {
        // ignore
      }
      this.sinkGain = null;
    }
    if (this.stream) {
      for (const track of this.stream.getTracks()) {
        track.stop();
      }
      this.stream = null;
    }
    if (this.audioCtx) {
      void this.audioCtx.close().catch(() => {});
      this.audioCtx = null;
    }
    if (this.workletUrl) {
      URL.revokeObjectURL(this.workletUrl);
      this.workletUrl = null;
    }
    this.chunks = [];
    this.totalSamples = 0;
    this.preRollChunks = [];
    this.preRollSamples = 0;
  }
}

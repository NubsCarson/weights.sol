import type { NeuralVoiceId } from "./voice-neural-worker.ts";

export type { NeuralVoiceId };
export type VoiceEngineMode = "browser" | "neural";

export interface NeuralVoiceProgress {
  readonly stage: "tts" | "stt";
  readonly label: string;
  readonly pct: number;
}

export const NEURAL_VOICES: ReadonlyArray<{
  readonly id: NeuralVoiceId;
  readonly label: string;
  readonly accent: string;
}> = [
  { id: "af_heart", label: "Heart", accent: "US F" },
  { id: "am_michael", label: "Michael", accent: "US M" },
  { id: "bf_emma", label: "Emma", accent: "UK F" },
];

export function cleanTextForVoice(input: string): string {
  return input
    .replace(/```[\s\S]*?```/g, " I put the code in your chat. ")
    .replace(/`([^`]+)`/g, "$1")
    .replace(/\*\*([^*]+)\*\*/g, "$1")
    .replace(/\*([^*]+)\*/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]+\)/g, "$1")
    .replace(/^#{1,6}\s+/gm, "")
    .replace(/^\s*[-*+]\s+/gm, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function splitVoiceSentences(input: string): string[] {
  const cleaned = cleanTextForVoice(input);
  if (!cleaned) return [];
  const raw = cleaned.match(/[^.!?]+[.!?]+|[^.!?]+$/g) ?? [cleaned];
  const merged: string[] = [];
  for (const part of raw) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    if (merged.length > 0 && trimmed.length < 24 && merged[merged.length - 1].length < 110) {
      merged[merged.length - 1] = `${merged[merged.length - 1]} ${trimmed}`;
    } else {
      merged.push(trimmed);
    }
  }
  return merged;
}

const WHISPER_SILENCE_HALLUCINATIONS = new Set([
  "you",
  "you.",
  "thank you",
  "thank you.",
  "thanks.",
  "thanks for watching",
  "thanks for watching.",
  "bye.",
  "bye",
  "okay.",
  "hmm.",
  "uh",
  "um",
  ".",
  "...",
]);

export function isLikelyWhisperHallucination(text: string, peakRms: number): boolean {
  const normalized = text
    .replace(/\[[^\]]*\]/g, "")
    .replace(/\([^)]*\)/g, "")
    .trim()
    .toLowerCase();
  if (!normalized || normalized.length < 2) return true;
  if (peakRms < 0.045 && WHISPER_SILENCE_HALLUCINATIONS.has(normalized)) {
    return true;
  }
  return false;
}

export async function decodeAudioBlobTo16kMono(blob: Blob): Promise<Float32Array> {
  const buffer = await blob.arrayBuffer();
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const decodeCtx = new AudioCtx();
  try {
    const decoded = await decodeCtx.decodeAudioData(buffer.slice(0));
    const targetRate = 16000;
    const frameCount = Math.max(1, Math.ceil(decoded.duration * targetRate));
    const offline = new OfflineAudioContext(1, frameCount, targetRate);
    const source = offline.createBufferSource();
    source.buffer = decoded;
    source.connect(offline.destination);
    source.start(0);
    const rendered = await offline.startRendering();
    return new Float32Array(rendered.getChannelData(0));
  } finally {
    await decodeCtx.close().catch(() => {});
  }
}

export async function playPcmAudio(options: {
  readonly audio: Float32Array;
  readonly sampleRate: number;
  readonly onLevel?: (level: number) => void;
  readonly signal?: AbortSignal;
}): Promise<void> {
  const { audio, sampleRate, onLevel, signal } = options;
  if (signal?.aborted) return;

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx({ sampleRate });
  if (ctx.state === "suspended") {
    await ctx.resume().catch(() => {});
  }

  const audioBuffer = ctx.createBuffer(1, audio.length, sampleRate);
  audioBuffer.getChannelData(0).set(audio);

  const source = ctx.createBufferSource();
  source.buffer = audioBuffer;

  const analyser = ctx.createAnalyser();
  analyser.fftSize = 256;
  source.connect(analyser);
  analyser.connect(ctx.destination);

  const samples = new Float32Array(analyser.fftSize);

  return new Promise<void>((resolve) => {
    let finished = false;
    let rafId = 0;

    const cleanup = () => {
      if (finished) return;
      finished = true;
      if (rafId) cancelAnimationFrame(rafId);
      onLevel?.(0);
      signal?.removeEventListener("abort", onAbort);
      try {
        source.stop();
      } catch {
        // already stopped
      }
      source.disconnect();
      analyser.disconnect();
      void ctx.close().catch(() => {});
      resolve();
    };

    const onAbort = () => cleanup();
    signal?.addEventListener("abort", onAbort, { once: true });

    const tick = () => {
      if (finished) return;
      analyser.getFloatTimeDomainData(samples);
      let sum = 0;
      for (let i = 0; i < samples.length; i += 1) {
        sum += samples[i] * samples[i];
      }
      const rms = Math.sqrt(sum / samples.length);
      onLevel?.(Math.min(1, rms * 4.5));
      rafId = requestAnimationFrame(tick);
    };

    source.onended = cleanup;
    source.start(0);
    rafId = requestAnimationFrame(tick);
  });
}

type PendingResolver = {
  resolve: (value: Record<string, unknown>) => void;
  reject: (reason: Error) => void;
};

export class NeuralVoiceClient {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingResolver>();
  private progressListeners = new Set<(event: NeuralVoiceProgress) => void>();
  private ready = false;
  private backend: "webgpu" | "wasm" = "wasm";

  isReady(): boolean {
    return this.ready;
  }

  getBackend(): "webgpu" | "wasm" {
    return this.backend;
  }

  onProgress(listener: (event: NeuralVoiceProgress) => void): () => void {
    this.progressListeners.add(listener);
    return () => {
      this.progressListeners.delete(listener);
    };
  }

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./voice-neural-worker.ts", import.meta.url), {
        type: "module",
      });
      this.worker.onmessage = (event: MessageEvent<Record<string, unknown>>) => {
        const data = event.data;
        if (data.type === "progress") {
          const progress: NeuralVoiceProgress = {
            stage: data.stage === "stt" ? "stt" : "tts",
            label: String(data.label ?? "Loading voice model..."),
            pct: Number(data.pct ?? 0),
          };
          for (const listener of this.progressListeners) {
            listener(progress);
          }
          return;
        }
        if (data.type === "response") {
          const id = Number(data.id);
          const entry = this.pending.get(id);
          if (!entry) return;
          this.pending.delete(id);
          if (data.ok) {
            entry.resolve(data);
          } else {
            entry.reject(new Error(String(data.error ?? "Neural voice worker failed")));
          }
        }
      };
      this.worker.onerror = (event) => {
        const err = new Error(event.message || "Neural voice worker error");
        for (const [, entry] of this.pending) {
          entry.reject(err);
        }
        this.pending.clear();
      };
    }
    return this.worker;
  }

  private request(
    payload: Record<string, unknown>,
    transfer: Transferable[] = [],
  ): Promise<Record<string, unknown>> {
    const worker = this.ensureWorker();
    const id = this.nextId;
    this.nextId += 1;
    const origin = typeof window !== "undefined" ? window.location.origin : "";
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      worker.postMessage({ ...payload, id, origin }, transfer);
    });
  }

  async warmup(): Promise<"webgpu" | "wasm"> {
    if (this.ready) return this.backend;
    const res = await this.request({ type: "warmup" });
    this.backend = res.backend === "webgpu" ? "webgpu" : "wasm";
    this.ready = true;
    return this.backend;
  }

  async transcribe(audio: Float32Array): Promise<{ text: string; latencyMs: number }> {
    const copy = new Float32Array(audio);
    const res = await this.request({ type: "transcribe", audio: copy }, [copy.buffer]);
    return {
      text: String(res.text ?? ""),
      latencyMs: Number(res.latencyMs ?? 0),
    };
  }

  async speak(
    text: string,
    voice: NeuralVoiceId,
    speed = 1.05,
  ): Promise<{
    audio: Float32Array;
    sampleRate: number;
    latencyMs: number;
    backend: "webgpu" | "wasm";
  }> {
    const res = await this.request({ type: "speak", text, voice, speed });
    const backend = res.backend === "webgpu" ? "webgpu" : "wasm";
    this.backend = backend;
    return {
      audio: res.audio as Float32Array,
      sampleRate: Number(res.sampleRate ?? 24000),
      latencyMs: Number(res.latencyMs ?? 0),
      backend,
    };
  }

  dispose(): void {
    if (this.worker) {
      this.worker.terminate();
      this.worker = null;
    }
    this.pending.clear();
    this.ready = false;
  }
}

let sharedNeuralClient: NeuralVoiceClient | null = null;

export function getSharedNeuralVoiceClient(): NeuralVoiceClient {
  if (!sharedNeuralClient) {
    sharedNeuralClient = new NeuralVoiceClient();
  }
  return sharedNeuralClient;
}

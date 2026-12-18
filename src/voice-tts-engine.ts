// Singleton browser controller for on-chain Neural Voice (Kokoro-82M Q8, KittenTTS Nano 0.8 INT8,
// and Moonshine-Tiny INT8 STT) running off-main-thread in voice-worker.ts with sentence-by-sentence
// streaming Web Audio playback, live waveform level analysis, and 16-bit WAV encoding.

import {
  DEFAULT_GATEWAY,
  FALLBACK_GATEWAY,
  MOONSHINE_STT_MODEL,
  VOICE_TTS_MODELS,
  resolveDefaultThreads,
} from "./config.ts";
import {
  isValidSignature,
  normalizeBaseUrl,
  supportsBinaryMediaGateway,
} from "./forever-magnet.ts";
import { resolveOrtWasmUrls } from "./ort-wasm-urls.ts";
import type { TtsVoicePreset, VoiceAssetSpec, VoiceTtsModelId, VoiceTtsModelSpec } from "./types.ts";
import {
  loadPhonemizer,
  phonemizeAndTokenizeKitten,
  phonemizeForKokoro,
  splitTextIntoSpeechChunks,
  tokenizeKokoroPhonemes,
} from "./voice-phonemize.ts";
import type {
  OrtWasmInitConfig,
  VoiceAssetRequest,
  VoiceWorkerRequest,
  VoiceWorkerResponse,
} from "./voice-worker.ts";

const VOICE_CACHE_NAMESPACE = "weights-sol-voice-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";

export interface VoiceLoadProgress {
  readonly phase: "checking" | "downloading" | "verifying" | "initializing" | "ready";
  readonly loaded: number;
  readonly total: number;
  readonly message: string;
  readonly fromCache: boolean;
}

export interface VoiceRuntimeOptions {
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly preferLocal: boolean;
  readonly strictSha256: boolean;
  readonly onProgress?: (event: VoiceLoadProgress) => void;
}

export interface SynthesizedAudioResult {
  readonly pcm24k: Float32Array;
  readonly sampleRate: number;
  readonly wavBlob: Blob;
  readonly elapsedMs: number;
  readonly phonemizeMs: number;
  readonly audioSec: number;
  readonly rtf: number;
  readonly chunkCount: number;
  readonly modelId: VoiceTtsModelId;
  readonly voiceId: string;
}

export interface TranscriptionResult {
  readonly text: string;
  readonly encodeMs: number;
  readonly decodeMs: number;
  readonly totalMs: number;
  readonly tokenCount: number;
}

export function getTtsModelSpec(modelId: VoiceTtsModelId): VoiceTtsModelSpec {
  return VOICE_TTS_MODELS.find((m) => m.id === modelId) ?? VOICE_TTS_MODELS[0];
}

export function getVoicePreset(modelId: VoiceTtsModelId, voiceId?: string): TtsVoicePreset {
  const spec = getTtsModelSpec(modelId);
  return spec.voices.find((v) => v.id === voiceId) ?? spec.voices[0];
}

export function resolveVoiceAssetUrls(
  asset: Pick<VoiceAssetSpec, "localPath" | "sourceSig">,
  options: {
    readonly primaryGateway?: string;
    readonly fallbackGateway?: string;
    readonly preferLocal?: boolean;
    readonly baseURI?: string;
  } = {},
): readonly string[] {
  const urls: string[] = [];
  const pushUnique = (u: string | null) => {
    if (u && !urls.includes(u)) urls.push(u);
  };
  const base =
    options.baseURI ?? (typeof document !== "undefined" ? document.baseURI : "http://localhost/");
  const localUrl = asset.localPath ? new URL(asset.localPath, base).href : null;
  const sig = asset.sourceSig?.trim() ?? "";
  const hasSig = isValidSignature(sig);
  const primary = normalizeBaseUrl(options.primaryGateway || DEFAULT_GATEWAY);
  const fallback = normalizeBaseUrl(options.fallbackGateway || FALLBACK_GATEWAY);

  if (options.preferLocal) {
    pushUnique(localUrl);
  }
  if (hasSig) {
    pushUnique(`${primary}/media/${encodeURIComponent(sig)}`);
    if (fallback && fallback !== primary && supportsBinaryMediaGateway(fallback)) {
      pushUnique(`${fallback}/media/${encodeURIComponent(sig)}`);
    }
  }
  if (!options.preferLocal) {
    pushUnique(localUrl);
  }
  return urls;
}

function buildAssetRequest(
  asset: VoiceAssetSpec,
  options: Pick<VoiceRuntimeOptions, "primaryGateway" | "fallbackGateway" | "preferLocal">,
): VoiceAssetRequest {
  const shaPrefix = asset.sha256 ? asset.sha256.slice(0, 12) : "nosha";
  return {
    cacheName: `${asset.key}-${shaPrefix}-${asset.filename}`,
    label: asset.label,
    urls: resolveVoiceAssetUrls(asset, {
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      preferLocal: options.preferLocal,
    }),
    expectedBytes: asset.bytes,
    expectedSha256: asset.sha256,
  };
}

function buildOrtConfig(primaryGateway: string): OrtWasmInitConfig {
  const crossOriginIsolated =
    typeof globalThis !== "undefined" && Boolean(globalThis.crossOriginIsolated);
  const numThreads = crossOriginIsolated ? resolveDefaultThreads() : 1;
  const resolved = resolveOrtWasmUrls({
    backend: "wasm",
    gateway: primaryGateway,
  });
  return {
    mjsUrl: resolved.mjsUrl,
    wasmUrl: resolved.wasmUrl,
    isRemoteWasm: resolved.isRemoteWasm,
    cacheName: `ort-${resolved.variant}-${resolved.sig.slice(0, 16)}.wasm`,
    expectedBytes: resolved.expectedBytes,
    expectedSha256: resolved.expectedSha256,
    numThreads,
  };
}

export function encodeWav16Bit(samples: Float32Array, sampleRate = 24_000): Blob {
  const numSamples = samples.length;
  const buffer = new ArrayBuffer(44 + numSamples * 2);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + numSamples * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, numSamples * 2, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(offset, s < 0 ? Math.round(s * 32768) : Math.round(s * 32767), true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

export async function isVoiceAssetCached(asset: VoiceAssetSpec): Promise<boolean> {
  const shaPrefix = asset.sha256 ? asset.sha256.slice(0, 12) : "nosha";
  const cacheName = `${asset.key}-${shaPrefix}-${asset.filename}`;
  if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
    try {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(VOICE_CACHE_NAMESPACE);
      const fh = await dir.getFileHandle(cacheName);
      const file = await fh.getFile();
      if (asset.bytes > 0 ? file.size === asset.bytes : file.size > 0) return true;
    } catch {
      // Cache miss
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(VOICE_CACHE_NAMESPACE);
      const match = await cache.match(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`);
      if (match) return true;
    } catch {
      // Ignore
    }
  }
  return false;
}

export async function clearVoiceCache(): Promise<void> {
  if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
    try {
      const root = await navigator.storage.getDirectory();
      await root.removeEntry(VOICE_CACHE_NAMESPACE, { recursive: true });
    } catch {
      // Ignore
    }
  }
  if (typeof caches !== "undefined") {
    try {
      await caches.delete(VOICE_CACHE_NAMESPACE);
    } catch {
      // Ignore
    }
  }
}

type VoiceWorkerPayload =
  VoiceWorkerRequest extends infer R
    ? R extends VoiceWorkerRequest
      ? Omit<R, "id">
      : never
    : never;

interface PendingCall {
  readonly resolve: (resp: VoiceWorkerResponse) => void;
  readonly reject: (err: Error) => void;
  readonly onProgress?: (event: VoiceLoadProgress) => void;
}

class NeuralVoiceRuntime {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingCall>();
  private loadedTtsModelId: VoiceTtsModelId | null = null;
  private sttLoaded = false;
  private ttsThreads = 1;
  private sttThreads = 1;

  private audioCtx: AudioContext | null = null;
  private activeSources = new Set<AudioBufferSourceNode>();
  private levelRaf = 0;

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL("./voice-worker.ts", import.meta.url), {
      type: "module",
    });
    worker.addEventListener("message", (event: MessageEvent<VoiceWorkerResponse>) => {
      const msg = event.data;
      if (!msg || typeof msg.id !== "number") return;
      const call = this.pending.get(msg.id);
      if (!call) return;
      if (msg.type === "progress") {
        call.onProgress?.({
          phase: msg.phase,
          loaded: msg.loaded,
          total: msg.total,
          message: msg.message,
          fromCache: msg.fromCache,
        });
        return;
      }
      this.pending.delete(msg.id);
      if (msg.type === "error") {
        call.reject(new Error(msg.message));
      } else {
        call.resolve(msg);
      }
    });
    worker.addEventListener("error", (event) => {
      const err = new Error(event.message || "Voice worker crashed.");
      for (const [, call] of this.pending) {
        call.reject(err);
      }
      this.pending.clear();
      this.loadedTtsModelId = null;
      this.sttLoaded = false;
      this.worker = null;
    });
    this.worker = worker;
    return worker;
  }

  private send(
    payload: VoiceWorkerPayload,
    options?: {
      readonly transfer?: Transferable[];
      readonly onProgress?: (event: VoiceLoadProgress) => void;
    },
  ): Promise<VoiceWorkerResponse> {
    const worker = this.ensureWorker();
    const id = this.nextId++;
    const req = { ...payload, id } as VoiceWorkerRequest;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject, onProgress: options?.onProgress });
      if (options?.transfer && options.transfer.length > 0) {
        worker.postMessage(req, options.transfer);
      } else {
        worker.postMessage(req);
      }
    });
  }

  getLoadedTtsModelId(): VoiceTtsModelId | null {
    return this.loadedTtsModelId;
  }

  isSttLoaded(): boolean {
    return this.sttLoaded;
  }

  getTtsThreads(): number {
    return this.ttsThreads;
  }

  getSttThreads(): number {
    return this.sttThreads;
  }

  async ensureTtsLoaded(
    modelId: VoiceTtsModelId,
    options: VoiceRuntimeOptions,
  ): Promise<{ readonly createMs: number; readonly fromCache: boolean; readonly threads: number }> {
    if (this.loadedTtsModelId === modelId) {
      return { createMs: 0, fromCache: true, threads: this.ttsThreads };
    }
    const spec = getTtsModelSpec(modelId);
    const resp = await this.send(
      {
        type: "load_tts",
        modelId,
        modelAsset: buildAssetRequest(spec.modelAsset, options),
        ortConfig: buildOrtConfig(options.primaryGateway),
        strictSha256: options.strictSha256,
      },
      { onProgress: options.onProgress },
    );
    if (resp.type !== "loaded_tts") {
      throw new Error("Unexpected response loading TTS model.");
    }
    this.loadedTtsModelId = resp.modelId;
    this.ttsThreads = resp.threads;
    return {
      createMs: resp.createMs,
      fromCache: resp.fromCache,
      threads: resp.threads,
    };
  }

  async ensureSttLoaded(
    options: VoiceRuntimeOptions,
  ): Promise<{ readonly createMs: number; readonly fromCache: boolean; readonly threads: number }> {
    if (this.sttLoaded) {
      return { createMs: 0, fromCache: true, threads: this.sttThreads };
    }
    const resp = await this.send(
      {
        type: "load_stt",
        encoderAsset: buildAssetRequest(MOONSHINE_STT_MODEL.encoder, options),
        decoderAsset: buildAssetRequest(MOONSHINE_STT_MODEL.decoder, options),
        vocabAsset: buildAssetRequest(MOONSHINE_STT_MODEL.vocab, options),
        ortConfig: buildOrtConfig(options.primaryGateway),
        strictSha256: options.strictSha256,
      },
      { onProgress: options.onProgress },
    );
    if (resp.type !== "loaded_stt") {
      throw new Error("Unexpected response loading STT model.");
    }
    this.sttLoaded = true;
    this.sttThreads = resp.threads;
    return {
      createMs: resp.createMs,
      fromCache: resp.fromCache,
      threads: resp.threads,
    };
  }

  private async synthesizeChunk(
    chunkText: string,
    modelId: VoiceTtsModelId,
    voiceId: string,
    speed: number,
    options: VoiceRuntimeOptions,
  ): Promise<{
    readonly pcm24k: Float32Array;
    readonly sampleRate: number;
    readonly elapsedMs: number;
    readonly phonemizeMs: number;
  }> {
    const preset = getVoicePreset(modelId, voiceId);
    const tPh0 = performance.now();
    let tokenIds: BigInt64Array;
    let styleIndex: number;
    let effectiveSpeed = speed;
    let trimTailSamples = 0;

    if (modelId === "kokoro-82m-q8") {
      const accent = preset.accent.toUpperCase() === "UK" ? "uk" : "us";
      const phonemes = await phonemizeForKokoro(chunkText, accent);
      tokenIds = tokenizeKokoroPhonemes(phonemes);
      styleIndex = Math.max(0, tokenIds.length - 2);
    } else {
      const res = await phonemizeAndTokenizeKitten(chunkText);
      tokenIds = res.tokenIds;
      styleIndex = Math.max(0, chunkText.length);
      effectiveSpeed = speed * (preset.speedPrior ?? 0.8);
      trimTailSamples = 5_000;
    }
    const phonemizeMs = Math.round(performance.now() - tPh0);

    const resp = await this.send(
      {
        type: "synthesize",
        modelId,
        voiceId: preset.id,
        voiceAsset: buildAssetRequest(preset.asset, options),
        tokenIds,
        styleIndex,
        speed: Math.max(0.5, Math.min(2.0, effectiveSpeed)),
        trimTailSamples,
        strictSha256: options.strictSha256,
      },
      { transfer: [tokenIds.buffer] },
    );

    if (resp.type !== "synthesized") {
      throw new Error("Unexpected synthesis worker response.");
    }
    return {
      pcm24k: resp.pcm24k,
      sampleRate: resp.sampleRate,
      elapsedMs: resp.elapsedMs,
      phonemizeMs,
    };
  }

  async synthesizeFull(params: {
    readonly text: string;
    readonly modelId: VoiceTtsModelId;
    readonly voiceId: string;
    readonly speed: number;
    readonly options: VoiceRuntimeOptions;
    readonly signal?: AbortSignal;
    readonly onChunkProgress?: (done: number, total: number) => void;
  }): Promise<SynthesizedAudioResult> {
    const chunks = splitTextIntoSpeechChunks(params.text);
    if (chunks.length === 0) {
      throw new Error("Enter some text to synthesize.");
    }
    await this.ensureTtsLoaded(params.modelId, params.options);
    if (params.signal?.aborted) {
      throw new DOMException("Synthesis canceled", "AbortError");
    }

    const parts: Float32Array[] = [];
    let totalSamples = 0;
    let totalInferMs = 0;
    let totalPhonemizeMs = 0;
    const gapSamples = Math.round(24_000 * 0.14);

    for (let i = 0; i < chunks.length; i += 1) {
      if (params.signal?.aborted) {
        throw new DOMException("Synthesis canceled", "AbortError");
      }
      const res = await this.synthesizeChunk(
        chunks[i],
        params.modelId,
        params.voiceId,
        params.speed,
        params.options,
      );
      parts.push(res.pcm24k);
      totalSamples += res.pcm24k.length;
      if (i + 1 < chunks.length) totalSamples += gapSamples;
      totalInferMs += res.elapsedMs;
      totalPhonemizeMs += res.phonemizeMs;
      params.onChunkProgress?.(i + 1, chunks.length);
    }

    const merged = new Float32Array(totalSamples);
    let offset = 0;
    for (let i = 0; i < parts.length; i += 1) {
      merged.set(parts[i], offset);
      offset += parts[i].length;
      if (i + 1 < parts.length) offset += gapSamples;
    }

    const sampleRate = 24_000;
    const audioSec = merged.length / sampleRate;
    const totalMs = Math.max(1, totalInferMs + totalPhonemizeMs);
    const rtf = audioSec / (totalMs / 1000);
    const wavBlob = encodeWav16Bit(merged, sampleRate);

    return {
      pcm24k: merged,
      sampleRate,
      wavBlob,
      elapsedMs: totalMs,
      phonemizeMs: totalPhonemizeMs,
      audioSec,
      rtf,
      chunkCount: chunks.length,
      modelId: params.modelId,
      voiceId: params.voiceId,
    };
  }

  private ensureAudioContext(): AudioContext {
    if (!this.audioCtx || this.audioCtx.state === "closed") {
      const AudioCtor =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      this.audioCtx = new AudioCtor();
    }
    return this.audioCtx;
  }

  stopPlayback(): void {
    if (this.levelRaf) {
      cancelAnimationFrame(this.levelRaf);
      this.levelRaf = 0;
    }
    for (const src of this.activeSources) {
      try {
        src.onended = null;
        src.stop();
        src.disconnect();
      } catch {
        // ignore
      }
    }
    this.activeSources.clear();
  }

  preloadPhonemizer(): Promise<void> {
    return loadPhonemizer()
      .then(() => {})
      .catch(() => {});
  }

  // Incremental sentence-streaming speaker: push sentences while LLM is still generating!
  createStreamingSpeaker(params: {
    readonly modelId: VoiceTtsModelId;
    readonly voiceId: string;
    readonly speed: number;
    readonly options: VoiceRuntimeOptions;
    readonly signal?: AbortSignal;
    readonly onLevel?: (level: number) => void;
    readonly onFirstAudio?: (firstChunkMs: number) => void;
    readonly onPlaybackStart?: () => void;
  }): {
    pushSentence(sentence: string): void;
    finish(): Promise<void>;
  } {
    this.stopPlayback();
    const startClock = performance.now();
    let audioReady = false;
    let firstAudioEmitted = false;
    let ctx: AudioContext | null = null;
    let analyser: AnalyserNode | null = null;
    let playing = false;
    let nextScheduledAt = 0;
    let lastEndPromise: Promise<void> = Promise.resolve();
    let chain: Promise<void> = Promise.resolve();

    const cleanupAudio = () => {
      playing = false;
      if (this.levelRaf) {
        cancelAnimationFrame(this.levelRaf);
        this.levelRaf = 0;
      }
      params.onLevel?.(0);
      if (analyser) {
        try {
          analyser.disconnect();
        } catch {
          // ignore
        }
        analyser = null;
      }
    };

    const stopOnAbort = () => {
      this.stopPlayback();
      cleanupAudio();
    };
    params.signal?.addEventListener("abort", stopOnAbort, { once: true });

    const ensureAudioGraph = async () => {
      if (audioReady) return;
      await this.ensureTtsLoaded(params.modelId, params.options);
      if (params.signal?.aborted) return;
      ctx = this.ensureAudioContext();
      if (ctx.state === "suspended") {
        await ctx.resume().catch(() => {});
      }
      analyser = ctx.createAnalyser();
      analyser.fftSize = 256;
      analyser.connect(ctx.destination);
      const freqBuf = new Uint8Array(analyser.frequencyBinCount);
      playing = true;
      nextScheduledAt = ctx.currentTime + 0.02;

      const tickLevel = () => {
        if (!playing || !analyser || params.signal?.aborted) {
          params.onLevel?.(0);
          return;
        }
        analyser.getByteTimeDomainData(freqBuf);
        let sum = 0;
        for (let i = 0; i < freqBuf.length; i += 1) {
          const d = (freqBuf[i] - 128) / 128;
          sum += d * d;
        }
        const rms = Math.sqrt(sum / freqBuf.length);
        params.onLevel?.(Math.min(1, rms * 3.8));
        this.levelRaf = requestAnimationFrame(tickLevel);
      };
      this.levelRaf = requestAnimationFrame(tickLevel);
      audioReady = true;
    };

    return {
      pushSentence: (rawSentence: string) => {
        const subChunks = splitTextIntoSpeechChunks(rawSentence, 170);
        for (const piece of subChunks) {
          chain = chain.then(async () => {
            if (params.signal?.aborted) return;
            await ensureAudioGraph();
            if (params.signal?.aborted || !ctx || !analyser) return;
            const res = await this.synthesizeChunk(
              piece,
              params.modelId,
              params.voiceId,
              params.speed,
              params.options,
            );
            if (params.signal?.aborted || !ctx || !analyser) return;
            if (!firstAudioEmitted) {
              firstAudioEmitted = true;
              params.onPlaybackStart?.();
              params.onFirstAudio?.(Math.round(performance.now() - startClock));
            }
            const audioBuf = ctx.createBuffer(1, res.pcm24k.length, res.sampleRate);
            audioBuf.copyToChannel(new Float32Array(res.pcm24k), 0);
            const source = ctx.createBufferSource();
            source.buffer = audioBuf;
            source.connect(analyser);

            const playAt = Math.max(ctx.currentTime + 0.015, nextScheduledAt);
            nextScheduledAt = playAt + audioBuf.duration + 0.06;
            this.activeSources.add(source);

            lastEndPromise = new Promise<void>((resolve) => {
              source.onended = () => {
                this.activeSources.delete(source);
                resolve();
              };
            });
            source.start(playAt);
          });
        }
      },
      finish: async () => {
        try {
          await chain;
          if (!params.signal?.aborted) {
            await lastEndPromise;
          }
        } finally {
          params.signal?.removeEventListener("abort", stopOnAbort);
          cleanupAudio();
        }
      },
    };
  }

  // Stream sentence-by-sentence: synthesize sentence 1 -> play immediately while sentence 2
  // synthesizes in the background worker so first speech arrives in <1s with zero gaps!
  async speakStreaming(params: {
    readonly text: string;
    readonly modelId: VoiceTtsModelId;
    readonly voiceId: string;
    readonly speed: number;
    readonly options: VoiceRuntimeOptions;
    readonly signal?: AbortSignal;
    readonly onLevel?: (level: number) => void;
    readonly onFirstAudio?: (firstChunkMs: number) => void;
  }): Promise<void> {
    const chunks = splitTextIntoSpeechChunks(params.text, 180);
    if (chunks.length === 0) return;

    this.stopPlayback();
    await this.ensureTtsLoaded(params.modelId, params.options);
    if (params.signal?.aborted) return;

    const ctx = this.ensureAudioContext();
    if (ctx.state === "suspended") {
      await ctx.resume().catch(() => {});
    }

    const analyser = ctx.createAnalyser();
    analyser.fftSize = 256;
    analyser.connect(ctx.destination);
    const freqBuf = new Uint8Array(analyser.frequencyBinCount);

    const stopOnAbort = () => {
      this.stopPlayback();
      params.onLevel?.(0);
    };
    params.signal?.addEventListener("abort", stopOnAbort, { once: true });

    let playing = true;
    const tickLevel = () => {
      if (!playing || params.signal?.aborted) {
        params.onLevel?.(0);
        return;
      }
      analyser.getByteTimeDomainData(freqBuf);
      let sum = 0;
      for (let i = 0; i < freqBuf.length; i += 1) {
        const d = (freqBuf[i] - 128) / 128;
        sum += d * d;
      }
      const rms = Math.sqrt(sum / freqBuf.length);
      params.onLevel?.(Math.min(1, rms * 3.8));
      this.levelRaf = requestAnimationFrame(tickLevel);
    };
    this.levelRaf = requestAnimationFrame(tickLevel);

    try {
      const startClock = performance.now();
      let nextScheduledAt = ctx.currentTime + 0.03;
      let lastEndPromise: Promise<void> = Promise.resolve();

      for (let i = 0; i < chunks.length; i += 1) {
        if (params.signal?.aborted) break;
        const chunkRes = await this.synthesizeChunk(
          chunks[i],
          params.modelId,
          params.voiceId,
          params.speed,
          params.options,
        );
        if (params.signal?.aborted) break;
        if (i === 0) {
          params.onFirstAudio?.(Math.round(performance.now() - startClock));
        }

        const audioBuf = ctx.createBuffer(1, chunkRes.pcm24k.length, chunkRes.sampleRate);
        audioBuf.copyToChannel(new Float32Array(chunkRes.pcm24k), 0);
        const source = ctx.createBufferSource();
        source.buffer = audioBuf;
        source.connect(analyser);

        const playAt = Math.max(ctx.currentTime + 0.02, nextScheduledAt);
        nextScheduledAt = playAt + audioBuf.duration + 0.08;
        this.activeSources.add(source);

        lastEndPromise = new Promise<void>((resolve) => {
          source.onended = () => {
            this.activeSources.delete(source);
            resolve();
          };
        });
        source.start(playAt);
      }

      if (!params.signal?.aborted) {
        await lastEndPromise;
      }
    } finally {
      playing = false;
      if (this.levelRaf) {
        cancelAnimationFrame(this.levelRaf);
        this.levelRaf = 0;
      }
      params.onLevel?.(0);
      params.signal?.removeEventListener("abort", stopOnAbort);
      try {
        analyser.disconnect();
      } catch {
        // ignore
      }
    }
  }

  async transcribePcm16k(
    pcm16k: Float32Array,
    options: VoiceRuntimeOptions,
  ): Promise<TranscriptionResult> {
    await this.ensureSttLoaded(options);
    const copy = Float32Array.from(pcm16k);
    const resp = await this.send(
      {
        type: "transcribe",
        pcm16k: copy,
        numLayers: MOONSHINE_STT_MODEL.numLayers,
        numHeads: MOONSHINE_STT_MODEL.numHeads,
        headDim: MOONSHINE_STT_MODEL.headDim,
        bosTokenId: MOONSHINE_STT_MODEL.bosTokenId,
        eosTokenId: MOONSHINE_STT_MODEL.eosTokenId,
      },
      { transfer: [copy.buffer] },
    );
    if (resp.type !== "transcribed") {
      throw new Error("Unexpected transcription worker response.");
    }
    return {
      text: resp.text,
      encodeMs: resp.encodeMs,
      decodeMs: resp.decodeMs,
      totalMs: resp.totalMs,
      tokenCount: resp.tokenCount,
    };
  }

  async unloadTts(): Promise<void> {
    if (!this.worker || !this.loadedTtsModelId) return;
    await this.send({ type: "unload_tts" }).catch(() => {});
    this.loadedTtsModelId = null;
  }

  async unloadStt(): Promise<void> {
    if (!this.worker || !this.sttLoaded) return;
    await this.send({ type: "unload_stt" }).catch(() => {});
    this.sttLoaded = false;
  }

  async unloadAll(): Promise<void> {
    this.stopPlayback();
    if (!this.worker) return;
    await this.unloadTts();
    await this.unloadStt();
    this.worker.terminate();
    this.worker = null;
    this.pending.clear();
  }
}

export const neuralVoiceRuntime = new NeuralVoiceRuntime();

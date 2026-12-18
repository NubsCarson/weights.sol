// High-level browser controller for 5-second offline voice cloning using Kyutai Pocket-TTS 100M INT8
// (english_2026-04) running off-main-thread in pocket-tts-worker.ts on onnxruntime-web WASM CPU EP.
// Handles Web Audio blob decoding/resampling to 24 kHz mono, IndexedDB persistence of compact
// ~256 KB cloned voice embeddings, gapless streaming Web Audio playback, and 16-bit WAV encoding.

import { DEFAULT_GATEWAY, FALLBACK_GATEWAY, resolveDefaultThreads } from "./config.ts";
import {
  isValidSignature,
  normalizeBaseUrl,
  supportsBinaryMediaGateway,
} from "./forever-magnet.ts";
import { resolveOrtWasmUrls } from "./ort-wasm-urls.ts";
import type { VoiceAssetSpec } from "./types.ts";
import type {
  PocketAssetRequest,
  PocketOrtWasmConfig,
  PocketProgressPhase,
  PocketSynthAssetBundle,
  PocketWorkerRequest,
  PocketWorkerResponse,
} from "./pocket-tts-worker.ts";

export const POCKET_TTS_SAMPLE_RATE = 24_000;
export const POCKET_TTS_FRAME_RATE = 12.5;
export const POCKET_TTS_SAMPLES_PER_FRAME = 1_920;
export const POCKET_TTS_CONDITIONING_DIM = 1_024;
export const POCKET_TTS_MAX_REF_SEC = 5.0;
export const POCKET_TTS_MAX_REF_SAMPLES = 120_000;

const POCKET_CACHE_NAMESPACE = "weights-sol-pocket-tts-v1";
const CLONED_VOICES_DB_NAME = "weights-sol-cloned-voices-v1";
const CLONED_VOICES_STORE = "voices";
const CLONED_VOICES_DB_VERSION = 1;

export type PocketTtsAssetKey =
  | "meta"
  | "mimiEncoder"
  | "textConditioner"
  | "flowLmMain"
  | "flowLmFlow"
  | "mimiDecoder";

export interface PocketTtsModelSpec {
  readonly id: "pocket-tts-100m-int8";
  readonly displayName: string;
  readonly shortName: string;
  readonly tagline: string;
  readonly sampleRate: number;
  readonly frameRate: number;
  readonly conditioningDim: number;
  readonly maxReferenceSec: number;
  readonly totalBytes: number;
  readonly meta: VoiceAssetSpec;
  readonly mimiEncoder: VoiceAssetSpec;
  readonly textConditioner: VoiceAssetSpec;
  readonly flowLmMain: VoiceAssetSpec;
  readonly flowLmFlow: VoiceAssetSpec;
  readonly mimiDecoder: VoiceAssetSpec;
}

export const POCKET_TTS_MODEL_DEFAULT_SPEC: PocketTtsModelSpec = {
  id: "pocket-tts-100m-int8",
  displayName: "Pocket-TTS 100M (Voice Clone)",
  shortName: "Pocket-TTS",
  tagline: "5s offline voice cloning · ~2.0x realtime on WASM",
  sampleRate: POCKET_TTS_SAMPLE_RATE,
  frameRate: POCKET_TTS_FRAME_RATE,
  conditioningDim: POCKET_TTS_CONDITIONING_DIM,
  maxReferenceSec: POCKET_TTS_MAX_REF_SEC,
  totalBytes: 146_280_086,
  meta: {
    key: "pocket_tts_meta",
    filename: "pocket-tts-meta.json",
    label: "Pocket-TTS tokenizer & state metadata",
    bytes: 124_440,
    sha256: "d2aa00a4cdfcabc1a3304b2a4c9dae00747edf77dca953f4288b71dd492d1729",
    localPath: "./local-models/pocket-tts/pocket-tts-meta.json",
    sourceSig: "",
  },
  mimiEncoder: {
    key: "pocket_tts_mimi_encoder",
    filename: "mimi_encoder_int8.onnx",
    label: "Mimi voice encoder (INT8)",
    bytes: 20_779_616,
    sha256: "abb46f1ad0b83c3840fe38c3652ab0eda7d1d97a63f1953bbbff5d04d8f4c855",
    localPath: "./local-models/pocket-tts/mimi_encoder_int8.onnx",
    sourceSig: "",
  },
  textConditioner: {
    key: "pocket_tts_text_conditioner",
    filename: "text_conditioner.onnx",
    label: "Pocket-TTS text conditioner",
    bytes: 16_388_344,
    sha256: "4ecee995fb69f85c7a7493d11f7b5ee15d9950facc7ab3f5c9c49ef1e03847bb",
    localPath: "./local-models/pocket-tts/text_conditioner.onnx",
    sourceSig: "",
  },
  flowLmMain: {
    key: "pocket_tts_flow_lm_main",
    filename: "flow_lm_main_int8.onnx",
    label: "Pocket-TTS Flow-LM main (INT8)",
    bytes: 76_341_079,
    sha256: "f9bd8106b79a0192c1c43399ab938fb24900a95c1c599870d75a884e99000116",
    localPath: "./local-models/pocket-tts/flow_lm_main_int8.onnx",
    sourceSig: "",
  },
  flowLmFlow: {
    key: "pocket_tts_flow_lm_flow",
    filename: "flow_lm_flow_int8.onnx",
    label: "Pocket-TTS Flow-LM flow head (INT8)",
    bytes: 9_962_530,
    sha256: "3dd781ee5abee9e195320bf0106bebd6372a852b3b36352524ee78b40554635d",
    localPath: "./local-models/pocket-tts/flow_lm_flow_int8.onnx",
    sourceSig: "",
  },
  mimiDecoder: {
    key: "pocket_tts_mimi_decoder",
    filename: "mimi_decoder_int8.onnx",
    label: "Mimi streaming audio decoder (INT8)",
    bytes: 22_684_077,
    sha256: "3630450a3297a101792a6ac66619ebc70ab916b265e6220c2afaef8b1673f925",
    localPath: "./local-models/pocket-tts/mimi_decoder_int8.onnx",
    sourceSig: "",
  },
};

export interface ClonedVoiceRecord {
  readonly id: string;
  readonly name: string;
  readonly embedding: Float32Array;
  readonly frames: number;
  readonly dim: number;
  readonly durationSec: number;
  readonly createdAt: number;
}

export interface PocketProgressEvent {
  readonly phase: PocketProgressPhase;
  readonly loaded: number;
  readonly total: number;
  readonly message: string;
  readonly fromCache: boolean;
}

export interface PocketRuntimeOptions {
  readonly primaryGateway?: string;
  readonly fallbackGateway?: string;
  readonly preferLocal?: boolean;
  readonly strictSha256?: boolean;
  readonly modelSpec?: PocketTtsModelSpec;
  readonly onProgress?: (event: PocketProgressEvent) => void;
}

export interface PocketCloneOptions extends PocketRuntimeOptions {
  readonly sampleRate?: number;
  readonly persist?: boolean;
  readonly signal?: AbortSignal;
}

export interface PocketCloneResult {
  readonly voice: ClonedVoiceRecord;
  readonly encodeMs: number;
  readonly frames: number;
  readonly rawFrames: number;
  readonly durationSec: number;
}

export interface PocketSpeakOptions extends PocketRuntimeOptions {
  readonly lsdSteps?: number;
  readonly temperature?: number;
  readonly seed?: number;
  readonly firstChunkFrames?: number;
  readonly decodeChunkFrames?: number;
  readonly playAudio?: boolean;
  readonly voiceRecord?: ClonedVoiceRecord;
  readonly signal?: AbortSignal;
  readonly onLevel?: (level: number) => void;
  readonly onFirstAudio?: (firstAudioMs: number) => void;
  readonly onPlaybackStart?: () => void;
  readonly onAudioChunk?: (pcm24k: Float32Array, chunkIndex: number) => void;
}

export interface PocketSpeakResult {
  readonly pcm24k: Float32Array;
  readonly sampleRate: number;
  readonly wavBlob: Blob;
  readonly durationSec: number;
  readonly elapsedMs: number;
  readonly firstAudioMs: number;
  readonly rtf: number;
  readonly totalFrames: number;
  readonly sentenceCount: number;
  readonly voiceId: string;
  readonly voiceName: string;
}

export interface PocketStreamingSpeaker {
  pushSentence(sentence: string): void;
  finish(): Promise<PocketSpeakResult | null>;
}

export function isPocketTtsAvailable(
  spec: PocketTtsModelSpec = POCKET_TTS_MODEL_DEFAULT_SPEC,
  isLocalPreview = false,
): boolean {
  if (isLocalPreview) return true;
  const assets = [
    spec.meta,
    spec.mimiEncoder,
    spec.textConditioner,
    spec.flowLmMain,
    spec.flowLmFlow,
    spec.mimiDecoder,
  ];
  return assets.every((asset) => isValidSignature(asset.sourceSig?.trim() ?? ""));
}

export function resolvePocketAssetUrls(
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
  options: PocketRuntimeOptions,
): PocketAssetRequest {
  const shaPrefix = asset.sha256 ? asset.sha256.slice(0, 12) : "nosha";
  return {
    cacheName: `${asset.key}-${shaPrefix}-${asset.filename}`,
    label: asset.label,
    urls: resolvePocketAssetUrls(asset, {
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      preferLocal: options.preferLocal,
    }),
    expectedBytes: asset.bytes,
    expectedSha256: asset.sha256,
  };
}

function buildSynthAssetBundle(
  spec: PocketTtsModelSpec,
  options: PocketRuntimeOptions,
): PocketSynthAssetBundle {
  return {
    metaAsset: buildAssetRequest(spec.meta, options),
    textConditionerAsset: buildAssetRequest(spec.textConditioner, options),
    flowLmMainAsset: buildAssetRequest(spec.flowLmMain, options),
    flowLmFlowAsset: buildAssetRequest(spec.flowLmFlow, options),
    mimiDecoderAsset: buildAssetRequest(spec.mimiDecoder, options),
  };
}

function buildOrtConfig(primaryGateway?: string): PocketOrtWasmConfig {
  const crossOriginIsolated =
    typeof globalThis !== "undefined" && Boolean(globalThis.crossOriginIsolated);
  const numThreads = crossOriginIsolated ? resolveDefaultThreads() : 1;
  const resolved = resolveOrtWasmUrls({
    backend: "wasm",
    gateway: primaryGateway || DEFAULT_GATEWAY,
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

export function resamplePcmMono(
  input: Float32Array,
  sourceRate: number,
  targetRate = POCKET_TTS_SAMPLE_RATE,
): Float32Array {
  if (input.length === 0) return new Float32Array(0);
  if (!Number.isFinite(sourceRate) || sourceRate <= 0 || Math.abs(sourceRate - targetRate) < 1) {
    return Float32Array.from(input);
  }
  const ratio = sourceRate / targetRate;
  const outLength = Math.max(1, Math.round(input.length / ratio));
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

export function prepareReferencePcm24k(
  pcm: Float32Array,
  options?: {
    readonly maxSamples?: number;
    readonly silenceThreshold?: number;
    readonly padSamples?: number;
  },
): Float32Array {
  const maxSamples = options?.maxSamples ?? POCKET_TTS_MAX_REF_SAMPLES;
  const threshold = options?.silenceThreshold ?? 0.008;
  const padSamples = options?.padSamples ?? 2_400; // 100ms @ 24 kHz

  const clean = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i += 1) {
    const v = pcm[i];
    clean[i] = Number.isFinite(v) ? Math.max(-1, Math.min(1, v)) : 0;
  }

  let start = 0;
  let end = clean.length - 1;
  while (start < clean.length && Math.abs(clean[start]) < threshold) {
    start += 1;
  }
  while (end > start && Math.abs(clean[end]) < threshold) {
    end -= 1;
  }

  let sliced: Float32Array;
  if (start < end) {
    const paddedStart = Math.max(0, start - padSamples);
    const paddedEnd = Math.min(clean.length, end + 1 + padSamples);
    sliced =
      paddedEnd - paddedStart >= 7_200
        ? clean.slice(paddedStart, paddedEnd)
        : clean;
  } else {
    sliced = clean;
  }

  if (sliced.length > maxSamples) {
    sliced = sliced.slice(0, maxSamples);
  }

  let peak = 0;
  for (let i = 0; i < sliced.length; i += 1) {
    const a = Math.abs(sliced[i]);
    if (a > peak) peak = a;
  }

  let gain = 1.0;
  if (peak > 0.98) {
    gain = 0.95 / peak;
  } else if (peak > 0.005 && peak < 0.25) {
    gain = Math.min(4.0, 0.7 / peak);
  }

  if (gain !== 1.0) {
    const out = new Float32Array(sliced.length);
    for (let i = 0; i < sliced.length; i += 1) {
      out[i] = Math.max(-1, Math.min(1, sliced[i] * gain));
    }
    return out;
  }
  return sliced;
}

export function encodeWav16BitMono(
  pcm: Float32Array,
  sampleRate = POCKET_TTS_SAMPLE_RATE,
): Blob {
  const numSamples = pcm.length;
  const dataBytes = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (offset: number, str: string) => {
    for (let i = 0; i < str.length; i += 1) {
      view.setUint8(offset + i, str.charCodeAt(i));
    }
  };

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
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
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const raw = pcm[i];
    const s = Number.isFinite(raw) ? Math.max(-1, Math.min(1, raw)) : 0;
    view.setInt16(offset, s < 0 ? Math.round(s * 32_768) : Math.round(s * 32_767), true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

function tryDecodeRiffWavMono(
  arrayBuffer: ArrayBuffer,
): { readonly pcm: Float32Array; readonly sampleRate: number } | null {
  if (arrayBuffer.byteLength < 44) return null;
  const view = new DataView(arrayBuffer);
  const readAscii = (offset: number, len: number): string => {
    let out = "";
    for (let i = 0; i < len; i += 1) {
      out += String.fromCharCode(view.getUint8(offset + i));
    }
    return out;
  };
  if (readAscii(0, 4) !== "RIFF" || readAscii(8, 4) !== "WAVE") return null;

  let offset = 12;
  let audioFormat = 1;
  let numChannels = 1;
  let sampleRate = POCKET_TTS_SAMPLE_RATE;
  let bitsPerSample = 16;
  let dataOffset = -1;
  let dataSize = 0;

  while (offset + 8 <= arrayBuffer.byteLength) {
    const id = readAscii(offset, 4);
    const size = view.getUint32(offset + 4, true);
    if (id === "fmt " && offset + 24 <= arrayBuffer.byteLength) {
      audioFormat = view.getUint16(offset + 8, true);
      numChannels = Math.max(1, view.getUint16(offset + 10, true));
      sampleRate = view.getUint32(offset + 12, true);
      bitsPerSample = view.getUint16(offset + 22, true);
    } else if (id === "data") {
      dataOffset = offset + 8;
      dataSize = Math.min(size, arrayBuffer.byteLength - dataOffset);
      break;
    }
    offset += 8 + size + (size & 1);
  }

  if (dataOffset < 0 || dataSize <= 0) return null;
  const bytesPerSample = Math.floor(bitsPerSample / 8);
  if (bytesPerSample !== 2 && bytesPerSample !== 4) return null;
  const frameBytes = bytesPerSample * numChannels;
  const totalFrames = Math.floor(dataSize / frameBytes);
  const mono = new Float32Array(totalFrames);

  for (let i = 0; i < totalFrames; i += 1) {
    let sum = 0;
    for (let c = 0; c < numChannels; c += 1) {
      const pos = dataOffset + (i * numChannels + c) * bytesPerSample;
      if (audioFormat === 3 && bitsPerSample === 32) {
        sum += view.getFloat32(pos, true);
      } else if (bitsPerSample === 16) {
        sum += view.getInt16(pos, true) / 32_768;
      } else {
        return null;
      }
    }
    mono[i] = sum / numChannels;
  }

  return { pcm: mono, sampleRate };
}

export async function decodeAudioBlobTo24kMono(
  blob: Blob,
): Promise<{ readonly pcm: Float32Array; readonly durationSec: number }> {
  const arrayBuffer = await blob.arrayBuffer();
  if (arrayBuffer.byteLength === 0) {
    throw new Error("Audio clip is empty.");
  }

  const AudioCtor =
    typeof window !== "undefined"
      ? window.AudioContext ||
        (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext
      : undefined;
  const OfflineCtor =
    typeof window !== "undefined"
      ? window.OfflineAudioContext ||
        (window as unknown as { webkitOfflineAudioContext?: typeof OfflineAudioContext })
          .webkitOfflineAudioContext
      : undefined;

  let raw24k: Float32Array;

  if (AudioCtor) {
    const decodeCtx = new AudioCtor();
    try {
      const decoded = await decodeCtx.decodeAudioData(arrayBuffer.slice(0));
      // Render at most 15 seconds to keep mobile memory low while allowing leading silence trim.
      const maxRenderSec = Math.min(decoded.duration, 15.0);
      const targetFrames = Math.max(1, Math.ceil(maxRenderSec * POCKET_TTS_SAMPLE_RATE));

      if (OfflineCtor) {
        const offline = new OfflineCtor(1, targetFrames, POCKET_TTS_SAMPLE_RATE);
        const src = offline.createBufferSource();
        src.buffer = decoded;
        src.connect(offline.destination);
        src.start(0, 0, maxRenderSec);
        const rendered = await offline.startRendering();
        raw24k = Float32Array.from(rendered.getChannelData(0));
      } else {
        const channels = Math.max(1, decoded.numberOfChannels);
        const maxSrcSamples = Math.min(
          decoded.length,
          Math.ceil(maxRenderSec * decoded.sampleRate),
        );
        const mono = new Float32Array(maxSrcSamples);
        for (let c = 0; c < channels; c += 1) {
          const chData = decoded.getChannelData(c);
          for (let i = 0; i < maxSrcSamples; i += 1) {
            mono[i] += chData[i] / channels;
          }
        }
        raw24k = resamplePcmMono(mono, decoded.sampleRate, POCKET_TTS_SAMPLE_RATE);
      }
    } finally {
      await decodeCtx.close().catch(() => {});
    }
  } else {
    const wav = tryDecodeRiffWavMono(arrayBuffer);
    if (!wav) {
      throw new Error("Web Audio API is unavailable to decode this audio format.");
    }
    raw24k = resamplePcmMono(wav.pcm, wav.sampleRate, POCKET_TTS_SAMPLE_RATE);
  }

  const pcm = prepareReferencePcm24k(raw24k);
  return {
    pcm,
    durationSec: Number((pcm.length / POCKET_TTS_SAMPLE_RATE).toFixed(3)),
  };
}

// IndexedDB storage for cloned voice embeddings (~256 KB per voice), with in-memory fallback.
interface StoredClonedVoiceRow {
  readonly id: string;
  readonly name: string;
  readonly embeddingBuffer: ArrayBuffer;
  readonly frames: number;
  readonly dim: number;
  readonly durationSec: number;
  readonly createdAt: number;
}

const memoryVoiceFallback = new Map<string, ClonedVoiceRecord>();

function hasIndexedDb(): boolean {
  return typeof indexedDB !== "undefined";
}

function openVoicesDb(): Promise<IDBDatabase> {
  return new Promise((resolve, reject) => {
    const req = indexedDB.open(CLONED_VOICES_DB_NAME, CLONED_VOICES_DB_VERSION);
    req.onupgradeneeded = () => {
      const db = req.result;
      if (!db.objectStoreNames.contains(CLONED_VOICES_STORE)) {
        db.createObjectStore(CLONED_VOICES_STORE, { keyPath: "id" });
      }
    };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error ?? new Error("Failed to open cloned voices IndexedDB."));
  });
}

function rowToRecord(row: StoredClonedVoiceRow): ClonedVoiceRecord {
  const embedding = new Float32Array(row.embeddingBuffer.slice(0));
  return {
    id: row.id,
    name: row.name,
    embedding,
    frames: row.frames,
    dim: row.dim || POCKET_TTS_CONDITIONING_DIM,
    durationSec: row.durationSec,
    createdAt: row.createdAt,
  };
}

function makeVoiceId(): string {
  const rand =
    typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function"
      ? Array.from(crypto.getRandomValues(new Uint8Array(4)))
          .map((b) => b.toString(16).padStart(2, "0"))
          .join("")
      : Math.floor(Math.random() * 0xffffffff)
          .toString(16)
          .padStart(8, "0");
  return `cv_${Date.now().toString(36)}_${rand}`;
}

function sanitizeVoiceName(rawName: string): string {
  const trimmed = rawName.replace(/\s+/g, " ").trim();
  return (trimmed || "My Voice").slice(0, 48);
}

export async function saveClonedVoice(
  name: string,
  embedding: Float32Array,
  frames: number,
  durationSec: number,
): Promise<ClonedVoiceRecord> {
  const owned = Float32Array.from(embedding);
  const dim = frames > 0 ? Math.round(owned.length / frames) : POCKET_TTS_CONDITIONING_DIM;
  if (frames < 1 || owned.length !== frames * dim) {
    throw new Error(`Invalid voice embedding dimensions (${owned.length} floats for ${frames} frames).`);
  }

  const record: ClonedVoiceRecord = {
    id: makeVoiceId(),
    name: sanitizeVoiceName(name),
    embedding: owned,
    frames,
    dim,
    durationSec: Number(Math.max(0, durationSec).toFixed(3)),
    createdAt: Date.now(),
  };

  if (!hasIndexedDb()) {
    memoryVoiceFallback.set(record.id, record);
    return record;
  }

  try {
    const db = await openVoicesDb();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(CLONED_VOICES_STORE, "readwrite");
        const store = tx.objectStore(CLONED_VOICES_STORE);
        const row: StoredClonedVoiceRow = {
          id: record.id,
          name: record.name,
          embeddingBuffer: owned.buffer.slice(0),
          frames: record.frames,
          dim: record.dim,
          durationSec: record.durationSec,
          createdAt: record.createdAt,
        };
        store.put(row);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error("Failed to save cloned voice."));
        tx.onabort = () => reject(tx.error ?? new Error("Cloned voice save aborted."));
      });
    } finally {
      db.close();
    }
  } catch {
    memoryVoiceFallback.set(record.id, record);
  }

  return record;
}

export async function listClonedVoices(): Promise<ClonedVoiceRecord[]> {
  if (!hasIndexedDb()) {
    return Array.from(memoryVoiceFallback.values()).sort((a, b) => b.createdAt - a.createdAt);
  }

  try {
    const db = await openVoicesDb();
    try {
      const rows = await new Promise<StoredClonedVoiceRow[]>((resolve, reject) => {
        const tx = db.transaction(CLONED_VOICES_STORE, "readonly");
        const store = tx.objectStore(CLONED_VOICES_STORE);
        const req = store.getAll();
        req.onsuccess = () => resolve((req.result as StoredClonedVoiceRow[]) ?? []);
        req.onerror = () => reject(req.error ?? new Error("Failed to list cloned voices."));
      });
      return rows.map(rowToRecord).sort((a, b) => b.createdAt - a.createdAt);
    } finally {
      db.close();
    }
  } catch {
    return Array.from(memoryVoiceFallback.values()).sort((a, b) => b.createdAt - a.createdAt);
  }
}

export async function getClonedVoice(id: string): Promise<ClonedVoiceRecord | null> {
  if (!id) return null;
  if (!hasIndexedDb()) {
    return memoryVoiceFallback.get(id) ?? null;
  }

  try {
    const db = await openVoicesDb();
    try {
      const row = await new Promise<StoredClonedVoiceRow | undefined>((resolve, reject) => {
        const tx = db.transaction(CLONED_VOICES_STORE, "readonly");
        const store = tx.objectStore(CLONED_VOICES_STORE);
        const req = store.get(id);
        req.onsuccess = () => resolve(req.result as StoredClonedVoiceRow | undefined);
        req.onerror = () => reject(req.error ?? new Error("Failed to load cloned voice."));
      });
      return row ? rowToRecord(row) : (memoryVoiceFallback.get(id) ?? null);
    } finally {
      db.close();
    }
  } catch {
    return memoryVoiceFallback.get(id) ?? null;
  }
}

export async function renameClonedVoice(
  id: string,
  name: string,
): Promise<ClonedVoiceRecord | null> {
  const existing = await getClonedVoice(id);
  if (!existing) return null;
  const updated: ClonedVoiceRecord = {
    ...existing,
    name: sanitizeVoiceName(name),
  };

  if (!hasIndexedDb()) {
    memoryVoiceFallback.set(id, updated);
    return updated;
  }

  try {
    const db = await openVoicesDb();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(CLONED_VOICES_STORE, "readwrite");
        const store = tx.objectStore(CLONED_VOICES_STORE);
        const row: StoredClonedVoiceRow = {
          id: updated.id,
          name: updated.name,
          embeddingBuffer: Float32Array.from(updated.embedding).buffer,
          frames: updated.frames,
          dim: updated.dim,
          durationSec: updated.durationSec,
          createdAt: updated.createdAt,
        };
        store.put(row);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error("Failed to rename cloned voice."));
      });
    } finally {
      db.close();
    }
  } catch {
    memoryVoiceFallback.set(id, updated);
  }
  return updated;
}

export async function deleteClonedVoice(id: string): Promise<void> {
  memoryVoiceFallback.delete(id);
  if (!hasIndexedDb()) return;

  try {
    const db = await openVoicesDb();
    try {
      await new Promise<void>((resolve, reject) => {
        const tx = db.transaction(CLONED_VOICES_STORE, "readwrite");
        const store = tx.objectStore(CLONED_VOICES_STORE);
        store.delete(id);
        tx.oncomplete = () => resolve();
        tx.onerror = () => reject(tx.error ?? new Error("Failed to delete cloned voice."));
      });
    } finally {
      db.close();
    }
  } catch {
    // Ignore IDB errors after clearing memory fallback.
  }
}

export async function clearPocketTtsCache(): Promise<void> {
  if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
    try {
      const root = await navigator.storage.getDirectory();
      await root.removeEntry(POCKET_CACHE_NAMESPACE, { recursive: true });
    } catch {
      // Ignore
    }
  }
  if (typeof caches !== "undefined") {
    try {
      await caches.delete(POCKET_CACHE_NAMESPACE);
    } catch {
      // Ignore
    }
  }
}

type PocketWorkerPayload =
  PocketWorkerRequest extends infer R
    ? R extends PocketWorkerRequest
      ? Omit<R, "id">
      : never
    : never;

interface PendingWorkerCall {
  readonly resolve: (resp: PocketWorkerResponse) => void;
  readonly reject: (err: Error) => void;
  readonly onProgress?: (event: PocketProgressEvent) => void;
  readonly onAudioChunk?: (
    msg: Extract<PocketWorkerResponse, { readonly type: "audio-chunk" }>,
  ) => void;
}

class PocketTtsEngine {
  private worker: Worker | null = null;
  private nextId = 1;
  private pending = new Map<number, PendingWorkerCall>();
  private synthLoaded = false;
  private activeThreads = 1;

  private audioCtx: AudioContext | null = null;
  private activeSources = new Set<AudioBufferSourceNode>();
  private levelRaf = 0;

  private ensureWorker(): Worker {
    if (this.worker) return this.worker;
    const worker = new Worker(new URL("./pocket-tts-worker.ts", import.meta.url), {
      type: "module",
    });
    worker.addEventListener("message", (event: MessageEvent<PocketWorkerResponse>) => {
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
      if (msg.type === "audio-chunk") {
        call.onAudioChunk?.(msg);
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
      const err = new Error(event.message || "Pocket-TTS worker crashed.");
      for (const [, call] of this.pending) {
        call.reject(err);
      }
      this.pending.clear();
      this.synthLoaded = false;
      this.worker = null;
    });

    this.worker = worker;
    return worker;
  }

  private send(
    payload: PocketWorkerPayload,
    options?: {
      readonly transfer?: Transferable[];
      readonly signal?: AbortSignal;
      readonly onProgress?: (event: PocketProgressEvent) => void;
      readonly onAudioChunk?: (
        msg: Extract<PocketWorkerResponse, { readonly type: "audio-chunk" }>,
      ) => void;
    },
  ): Promise<PocketWorkerResponse> {
    if (options?.signal?.aborted) {
      return Promise.reject(new DOMException("Operation aborted", "AbortError"));
    }

    const worker = this.ensureWorker();
    const id = this.nextId++;
    const req = { ...payload, id } as PocketWorkerRequest;

    return new Promise((resolve, reject) => {
      const cleanupAbort = () => {
        options?.signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = () => {
        worker.postMessage({
          id: this.nextId++,
          type: "abort",
          targetId: id,
        } satisfies PocketWorkerRequest);
      };

      options?.signal?.addEventListener("abort", onAbort, { once: true });
      this.pending.set(id, {
        resolve: (resp) => {
          cleanupAbort();
          resolve(resp);
        },
        reject: (err) => {
          cleanupAbort();
          reject(err);
        },
        onProgress: options?.onProgress,
        onAudioChunk: options?.onAudioChunk,
      });

      if (options?.transfer && options.transfer.length > 0) {
        worker.postMessage(req, options.transfer);
      } else {
        worker.postMessage(req);
      }
    });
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

  isLoaded(): boolean {
    return this.synthLoaded;
  }

  getThreads(): number {
    return this.activeThreads;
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
        // Ignore already stopped sources.
      }
    }
    this.activeSources.clear();
  }

  async ensureSynthLoaded(
    options: PocketRuntimeOptions = {},
    signal?: AbortSignal,
  ): Promise<{ readonly createMs: number; readonly fromCache: boolean; readonly threads: number }> {
    if (this.synthLoaded) {
      return { createMs: 0, fromCache: true, threads: this.activeThreads };
    }
    const spec = options.modelSpec ?? POCKET_TTS_MODEL_DEFAULT_SPEC;
    const resp = await this.send(
      {
        type: "load-synth",
        assets: buildSynthAssetBundle(spec, options),
        ortConfig: buildOrtConfig(options.primaryGateway),
        strictSha256: options.strictSha256 ?? true,
      },
      { onProgress: options.onProgress, signal },
    );
    if (resp.type !== "loaded-synth") {
      throw new Error("Unexpected response loading Pocket-TTS.");
    }
    this.synthLoaded = true;
    this.activeThreads = resp.threads;
    return {
      createMs: resp.createMs,
      fromCache: resp.fromCache,
      threads: resp.threads,
    };
  }

  async cloneVoiceFromPcm(
    pcm24k: Float32Array,
    name: string,
    options: PocketCloneOptions = {},
  ): Promise<PocketCloneResult> {
    const spec = options.modelSpec ?? POCKET_TTS_MODEL_DEFAULT_SPEC;
    const resampled =
      options.sampleRate && Math.abs(options.sampleRate - POCKET_TTS_SAMPLE_RATE) >= 1
        ? resamplePcmMono(pcm24k, options.sampleRate, POCKET_TTS_SAMPLE_RATE)
        : pcm24k;
    const prepared = prepareReferencePcm24k(resampled);
    if (prepared.length < 2_400) {
      throw new Error("Reference audio is too short. Record or upload at least 1 second of speech.");
    }

    const transferPcm = Float32Array.from(prepared);
    const resp = await this.send(
      {
        type: "encode-voice",
        pcm24k: transferPcm,
        metaAsset: buildAssetRequest(spec.meta, options),
        encoderAsset: buildAssetRequest(spec.mimiEncoder, options),
        ortConfig: buildOrtConfig(options.primaryGateway),
        strictSha256: options.strictSha256 ?? true,
      },
      {
        transfer: [transferPcm.buffer],
        onProgress: options.onProgress,
        signal: options.signal,
      },
    );

    if (resp.type !== "encoded-voice") {
      throw new Error("Unexpected response encoding voice clip.");
    }

    const voice: ClonedVoiceRecord =
      options.persist === false
        ? {
            id: makeVoiceId(),
            name: sanitizeVoiceName(name),
            embedding: resp.embedding,
            frames: resp.frames,
            dim: resp.dim,
            durationSec: resp.durationSec,
            createdAt: Date.now(),
          }
        : await saveClonedVoice(name, resp.embedding, resp.frames, resp.durationSec);

    return {
      voice,
      encodeMs: resp.elapsedMs,
      frames: resp.frames,
      rawFrames: resp.rawFrames,
      durationSec: resp.durationSec,
    };
  }

  async cloneVoiceFromBlob(
    blob: Blob,
    name: string,
    options: PocketCloneOptions = {},
  ): Promise<PocketCloneResult> {
    const decoded = await decodeAudioBlobTo24kMono(blob);
    return this.cloneVoiceFromPcm(decoded.pcm, name, {
      ...options,
      sampleRate: POCKET_TTS_SAMPLE_RATE,
    });
  }

  async speakStream(
    text: string,
    voiceId: string,
    options: PocketSpeakOptions = {},
  ): Promise<PocketSpeakResult> {
    const cleanText = text.trim();
    if (!cleanText) {
      throw new Error("Enter some text to speak.");
    }

    const voice = options.voiceRecord ?? (await getClonedVoice(voiceId));
    if (!voice) {
      throw new Error("Cloned voice not found. Record or upload a 5-second voice clip first.");
    }

    const spec = options.modelSpec ?? POCKET_TTS_MODEL_DEFAULT_SPEC;
    const playAudio = options.playAudio !== false && typeof window !== "undefined";

    if (playAudio) {
      this.stopPlayback();
    }

    await this.ensureSynthLoaded(options, options.signal);
    if (options.signal?.aborted) {
      throw new DOMException("Synthesis aborted", "AbortError");
    }

    let ctx: AudioContext | null = null;
    let analyser: AnalyserNode | null = null;
    let playing = false;
    let nextScheduledAt = 0;
    let lastEndPromise: Promise<void> = Promise.resolve();

    const cleanupAudio = () => {
      playing = false;
      if (this.levelRaf) {
        cancelAnimationFrame(this.levelRaf);
        this.levelRaf = 0;
      }
      options.onLevel?.(0);
      if (analyser) {
        try {
          analyser.disconnect();
        } catch {
          // Ignore
        }
        analyser = null;
      }
    };

    const onAbort = () => {
      if (playAudio) {
        this.stopPlayback();
        cleanupAudio();
      }
    };
    options.signal?.addEventListener("abort", onAbort, { once: true });

    if (playAudio) {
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
        if (!playing || !analyser || options.signal?.aborted) {
          options.onLevel?.(0);
          return;
        }
        analyser.getByteTimeDomainData(freqBuf);
        let sum = 0;
        for (let i = 0; i < freqBuf.length; i += 1) {
          const d = (freqBuf[i] - 128) / 128;
          sum += d * d;
        }
        const rms = Math.sqrt(sum / freqBuf.length);
        options.onLevel?.(Math.min(1, rms * 3.8));
        this.levelRaf = requestAnimationFrame(tickLevel);
      };
      this.levelRaf = requestAnimationFrame(tickLevel);
    }

    const startClock = performance.now();
    let firstAudioMs = 0;
    const embCopy = Float32Array.from(voice.embedding);

    try {
      const resp = await this.send(
        {
          type: "synthesize",
          text: cleanText,
          voiceEmbedding: embCopy,
          frames: voice.frames,
          lsdSteps: options.lsdSteps ?? 1,
          temperature: options.temperature ?? 0.3,
          seed: options.seed ?? 42,
          firstChunkFrames: options.firstChunkFrames ?? 2,
          decodeChunkFrames: options.decodeChunkFrames ?? 12,
          assets: buildSynthAssetBundle(spec, options),
          ortConfig: buildOrtConfig(options.primaryGateway),
          strictSha256: options.strictSha256 ?? true,
        },
        {
          transfer: [embCopy.buffer],
          signal: options.signal,
          onProgress: options.onProgress,
          onAudioChunk: (chunkMsg) => {
            if (options.signal?.aborted) return;
            if (chunkMsg.isFirst) {
              firstAudioMs = Math.max(1, Math.round(performance.now() - startClock));
              options.onPlaybackStart?.();
              options.onFirstAudio?.(firstAudioMs);
            }
            options.onAudioChunk?.(chunkMsg.pcm24k, chunkMsg.chunkIndex);

            if (playAudio && ctx && analyser && chunkMsg.pcm24k.length > 0) {
              const audioBuf = ctx.createBuffer(1, chunkMsg.pcm24k.length, chunkMsg.sampleRate);
              audioBuf.copyToChannel(new Float32Array(chunkMsg.pcm24k), 0);
              const source = ctx.createBufferSource();
              source.buffer = audioBuf;
              source.connect(analyser);

              const playAt = Math.max(ctx.currentTime + 0.015, nextScheduledAt);
              nextScheduledAt = playAt + audioBuf.duration;
              this.activeSources.add(source);

              lastEndPromise = new Promise<void>((resolve) => {
                source.onended = () => {
                  this.activeSources.delete(source);
                  resolve();
                };
              });
              source.start(playAt);
            }
          },
        },
      );

      if (resp.type !== "synthesized") {
        throw new Error("Unexpected synthesis response from Pocket-TTS worker.");
      }

      if (playAudio && !options.signal?.aborted) {
        await lastEndPromise;
      }

      const wavBlob = encodeWav16BitMono(resp.pcm24k, resp.sampleRate);
      const durationSec = resp.pcm24k.length / resp.sampleRate;
      const rtf = durationSec > 0 ? resp.elapsedMs / 1000 / durationSec : 0;

      return {
        pcm24k: resp.pcm24k,
        sampleRate: resp.sampleRate,
        wavBlob,
        durationSec,
        elapsedMs: resp.elapsedMs,
        firstAudioMs: firstAudioMs || resp.firstAudioMs,
        rtf,
        totalFrames: resp.totalFrames,
        sentenceCount: resp.sentenceCount,
        voiceId: voice.id,
        voiceName: voice.name,
      };
    } finally {
      options.signal?.removeEventListener("abort", onAbort);
      cleanupAudio();
    }
  }

  // Incremental sentence-streaming speaker for hands-free Voice Mode (Moonshine -> LLM -> Pocket-TTS).
  createStreamingSpeaker(
    voiceId: string,
    options: PocketSpeakOptions = {},
  ): PocketStreamingSpeaker {
    const playAudio = options.playAudio !== false && typeof window !== "undefined";
    if (playAudio) {
      this.stopPlayback();
    }

    const startClock = performance.now();
    let audioReady = false;
    let firstAudioEmitted = false;
    let firstAudioMs = 0;
    let resolvedVoice: ClonedVoiceRecord | null = options.voiceRecord ?? null;
    let ctx: AudioContext | null = null;
    let analyser: AnalyserNode | null = null;
    let playing = false;
    let nextScheduledAt = 0;
    let lastEndPromise: Promise<void> = Promise.resolve();
    let chain: Promise<void> = Promise.resolve();

    const collectedParts: Float32Array[] = [];
    let totalFrames = 0;
    let sentenceCount = 0;
    let totalInferMs = 0;

    const cleanupAudio = () => {
      playing = false;
      if (this.levelRaf) {
        cancelAnimationFrame(this.levelRaf);
        this.levelRaf = 0;
      }
      options.onLevel?.(0);
      if (analyser) {
        try {
          analyser.disconnect();
        } catch {
          // Ignore
        }
        analyser = null;
      }
    };

    const onAbort = () => {
      if (playAudio) {
        this.stopPlayback();
        cleanupAudio();
      }
    };
    options.signal?.addEventListener("abort", onAbort, { once: true });

    const ensureReady = async () => {
      if (audioReady) return;
      if (!resolvedVoice) {
        resolvedVoice = await getClonedVoice(voiceId);
      }
      if (!resolvedVoice) {
        throw new Error("Cloned voice not found. Record or upload a voice clip first.");
      }
      await this.ensureSynthLoaded(options, options.signal);
      if (options.signal?.aborted) return;

      if (playAudio) {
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
          if (!playing || !analyser || options.signal?.aborted) {
            options.onLevel?.(0);
            return;
          }
          analyser.getByteTimeDomainData(freqBuf);
          let sum = 0;
          for (let i = 0; i < freqBuf.length; i += 1) {
            const d = (freqBuf[i] - 128) / 128;
            sum += d * d;
          }
          const rms = Math.sqrt(sum / freqBuf.length);
          options.onLevel?.(Math.min(1, rms * 3.8));
          this.levelRaf = requestAnimationFrame(tickLevel);
        };
        this.levelRaf = requestAnimationFrame(tickLevel);
      }
      audioReady = true;
    };

    const spec = options.modelSpec ?? POCKET_TTS_MODEL_DEFAULT_SPEC;
    let sentenceSeedOffset = 0;

    return {
      pushSentence: (rawSentence: string) => {
        const piece = rawSentence.trim();
        if (!piece) return;
        const seedForSentence = (options.seed ?? 42) + sentenceSeedOffset;
        sentenceSeedOffset += 1;

        chain = chain.then(async () => {
          if (options.signal?.aborted) return;
          await ensureReady();
          if (options.signal?.aborted || !resolvedVoice) return;

          const embCopy = Float32Array.from(resolvedVoice.embedding);
          const resp = await this.send(
            {
              type: "synthesize",
              text: piece,
              voiceEmbedding: embCopy,
              frames: resolvedVoice.frames,
              lsdSteps: options.lsdSteps ?? 1,
              temperature: options.temperature ?? 0.3,
              seed: seedForSentence,
              firstChunkFrames: options.firstChunkFrames ?? 2,
              decodeChunkFrames: options.decodeChunkFrames ?? 12,
              assets: buildSynthAssetBundle(spec, options),
              ortConfig: buildOrtConfig(options.primaryGateway),
              strictSha256: options.strictSha256 ?? true,
            },
            {
              transfer: [embCopy.buffer],
              signal: options.signal,
              onProgress: options.onProgress,
              onAudioChunk: (chunkMsg) => {
                if (options.signal?.aborted) return;
                if (!firstAudioEmitted) {
                  firstAudioEmitted = true;
                  firstAudioMs = Math.max(1, Math.round(performance.now() - startClock));
                  options.onPlaybackStart?.();
                  options.onFirstAudio?.(firstAudioMs);
                }
                options.onAudioChunk?.(chunkMsg.pcm24k, chunkMsg.chunkIndex);

                if (playAudio && ctx && analyser && chunkMsg.pcm24k.length > 0) {
                  const audioBuf = ctx.createBuffer(1, chunkMsg.pcm24k.length, chunkMsg.sampleRate);
                  audioBuf.copyToChannel(new Float32Array(chunkMsg.pcm24k), 0);
                  const source = ctx.createBufferSource();
                  source.buffer = audioBuf;
                  source.connect(analyser);

                  const playAt = Math.max(ctx.currentTime + 0.015, nextScheduledAt);
                  nextScheduledAt = playAt + audioBuf.duration;
                  this.activeSources.add(source);

                  lastEndPromise = new Promise<void>((resolve) => {
                    source.onended = () => {
                      this.activeSources.delete(source);
                      resolve();
                    };
                  });
                  source.start(playAt);
                }
              },
            },
          );

          if (resp.type === "synthesized") {
            collectedParts.push(resp.pcm24k);
            totalFrames += resp.totalFrames;
            sentenceCount += resp.sentenceCount;
            totalInferMs += resp.elapsedMs;
            // Small natural pause between separate streamed sentences.
            if (playAudio && ctx) {
              nextScheduledAt += 0.05;
            }
          }
        });
      },

      finish: async (): Promise<PocketSpeakResult | null> => {
        try {
          await chain;
          if (playAudio && !options.signal?.aborted) {
            await lastEndPromise;
          }
          if (collectedParts.length === 0 || !resolvedVoice) {
            return null;
          }
          let totalSamples = 0;
          for (const part of collectedParts) totalSamples += part.length;
          const merged = new Float32Array(totalSamples);
          let pos = 0;
          for (const part of collectedParts) {
            merged.set(part, pos);
            pos += part.length;
          }
          const durationSec = merged.length / POCKET_TTS_SAMPLE_RATE;
          const elapsedMs = Math.max(1, totalInferMs);
          const rtf = durationSec > 0 ? elapsedMs / 1000 / durationSec : 0;
          return {
            pcm24k: merged,
            sampleRate: POCKET_TTS_SAMPLE_RATE,
            wavBlob: encodeWav16BitMono(merged, POCKET_TTS_SAMPLE_RATE),
            durationSec,
            elapsedMs,
            firstAudioMs: firstAudioMs || elapsedMs,
            rtf,
            totalFrames,
            sentenceCount,
            voiceId: resolvedVoice.id,
            voiceName: resolvedVoice.name,
          };
        } finally {
          options.signal?.removeEventListener("abort", onAbort);
          cleanupAudio();
        }
      },
    };
  }

  async unload(): Promise<void> {
    this.stopPlayback();
    this.synthLoaded = false;
    if (!this.worker) return;
    try {
      await this.send({ type: "unload" });
    } catch {
      // Ignore worker unload failures.
    }
    try {
      this.worker.terminate();
    } catch {
      // Ignore
    }
    this.worker = null;
    this.pending.clear();
  }
}

export const pocketTtsEngine = new PocketTtsEngine();

export function cloneVoiceFromPcm(
  pcm24k: Float32Array,
  name: string,
  options: PocketCloneOptions = {},
): Promise<PocketCloneResult> {
  return pocketTtsEngine.cloneVoiceFromPcm(pcm24k, name, options);
}

export function cloneVoiceFromBlob(
  blob: Blob,
  name: string,
  options: PocketCloneOptions = {},
): Promise<PocketCloneResult> {
  return pocketTtsEngine.cloneVoiceFromBlob(blob, name, options);
}

export function speakStream(
  text: string,
  voiceId: string,
  options: PocketSpeakOptions = {},
): Promise<PocketSpeakResult> {
  return pocketTtsEngine.speakStream(text, voiceId, options);
}

export function createPocketStreamingSpeaker(
  voiceId: string,
  options: PocketSpeakOptions = {},
): PocketStreamingSpeaker {
  return pocketTtsEngine.createStreamingSpeaker(voiceId, options);
}

export function stopPocketPlayback(): void {
  pocketTtsEngine.stopPlayback();
}

export function unloadPocketTts(): Promise<void> {
  return pocketTtsEngine.unload();
}

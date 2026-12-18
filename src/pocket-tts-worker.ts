// Dedicated Web Worker running Kyutai Pocket-TTS 100M INT8 (english_2026-04) offline voice cloning
// on onnxruntime-web/wasm (ort-wasm-simd-threaded.wasm) with OPFS/CacheStorage caching,
// SHA-256 verification, ephemeral mimi_encoder_int8 lifecycle, and streaming Mimi audio decoding.

import { pickCandidateError } from "./candidate-error.ts";

export interface PocketAssetRequest {
  readonly cacheName: string;
  readonly label: string;
  readonly urls: readonly string[];
  readonly expectedBytes: number;
  readonly expectedSha256: string;
}

export interface PocketOrtWasmConfig {
  readonly mjsUrl: string;
  readonly wasmUrl: string;
  readonly isRemoteWasm: boolean;
  readonly cacheName: string;
  readonly expectedBytes: number;
  readonly expectedSha256: string;
  readonly numThreads: number;
}

export interface PocketStateManifestEntry {
  readonly index: number;
  readonly input_name: string;
  readonly output_name: string;
  readonly dtype: "float32" | "bool" | "int64";
  readonly shape: readonly number[];
  readonly fill: "nan" | "ones" | "zeros" | "empty" | "true";
  readonly path: string;
}

export interface PocketTtsMeta {
  readonly schemaVersion: number;
  readonly bundleName: string;
  readonly sampleRate: number;
  readonly frameRate: number;
  readonly samplesPerFrame: number;
  readonly latentDim: number;
  readonly conditioningDim: number;
  readonly maxTokenPerChunk: number;
  readonly insertBosBeforeVoice: boolean;
  readonly vocab: readonly string[];
  readonly scores: readonly number[];
  readonly bosBeforeVoice: string | readonly number[];
  readonly flowLmInitManifest: readonly PocketStateManifestEntry[];
  readonly decoderInitManifest: readonly PocketStateManifestEntry[];
}

export interface PocketSynthAssetBundle {
  readonly metaAsset: PocketAssetRequest;
  readonly textConditionerAsset: PocketAssetRequest;
  readonly flowLmMainAsset: PocketAssetRequest;
  readonly flowLmFlowAsset: PocketAssetRequest;
  readonly mimiDecoderAsset: PocketAssetRequest;
}

export type PocketProgressPhase =
  | "checking"
  | "downloading"
  | "verifying"
  | "initializing"
  | "encoding"
  | "synthesizing"
  | "ready";

export type PocketWorkerRequest =
  | {
      readonly id: number;
      readonly type: "encode-voice";
      readonly pcm24k: Float32Array;
      readonly metaAsset: PocketAssetRequest;
      readonly encoderAsset: PocketAssetRequest;
      readonly ortConfig: PocketOrtWasmConfig;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "load-synth";
      readonly assets: PocketSynthAssetBundle;
      readonly ortConfig: PocketOrtWasmConfig;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "synthesize";
      readonly text: string;
      readonly voiceEmbedding: Float32Array;
      readonly frames: number;
      readonly lsdSteps?: number;
      readonly temperature?: number;
      readonly seed?: number;
      readonly firstChunkFrames?: number;
      readonly decodeChunkFrames?: number;
      readonly assets?: PocketSynthAssetBundle;
      readonly ortConfig?: PocketOrtWasmConfig;
      readonly strictSha256?: boolean;
    }
  | {
      readonly id: number;
      readonly type: "abort";
      readonly targetId?: number;
    }
  | {
      readonly id: number;
      readonly type: "unload";
    };

export type PocketWorkerResponse =
  | {
      readonly id: number;
      readonly type: "progress";
      readonly phase: PocketProgressPhase;
      readonly loaded: number;
      readonly total: number;
      readonly message: string;
      readonly fromCache: boolean;
    }
  | {
      readonly id: number;
      readonly type: "encoded-voice";
      readonly embedding: Float32Array;
      readonly shape: readonly [1, number, number];
      readonly frames: number;
      readonly rawFrames: number;
      readonly dim: number;
      readonly durationSec: number;
      readonly elapsedMs: number;
    }
  | {
      readonly id: number;
      readonly type: "loaded-synth";
      readonly createMs: number;
      readonly fromCache: boolean;
      readonly threads: number;
    }
  | {
      readonly id: number;
      readonly type: "audio-chunk";
      readonly pcm24k: Float32Array;
      readonly sampleRate: number;
      readonly chunkIndex: number;
      readonly frameCount: number;
      readonly isFirst: boolean;
    }
  | {
      readonly id: number;
      readonly type: "synthesized";
      readonly pcm24k: Float32Array;
      readonly sampleRate: number;
      readonly audioSec: number;
      readonly elapsedMs: number;
      readonly firstAudioMs: number;
      readonly totalFrames: number;
      readonly sentenceCount: number;
    }
  | {
      readonly id: number;
      readonly type: "unloaded";
    }
  | {
      readonly id: number;
      readonly type: "error";
      readonly message: string;
    };

const POCKET_CACHE_NAMESPACE = "weights-sol-pocket-tts-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";
const METASPACE = "\u2581";
const WORKER_SAMPLE_RATE = 24_000;
const WORKER_MAX_REF_SAMPLES = 120_000; // 5.0s @ 24 kHz

// Pure-JS SentencePiece Unigram Viterbi tokenizer matching sentencepiece + english_2026-04 tokenizer.model.
export class PocketSentencePieceTokenizer {
  private readonly token2id = new Map<string, number>();
  private readonly token2score = new Map<string, number>();
  private readonly id2token: string[] = [];
  private readonly byFirstChar = new Map<string, string[]>();
  private readonly byteTokens: readonly string[];
  private readonly utf8Encoder = new TextEncoder();
  private readonly utf8Decoder = new TextDecoder("utf-8", { fatal: false });

  constructor(
    vocab: readonly string[] | Readonly<Record<string, number>>,
    scores: readonly number[] | Readonly<Record<string, number>>,
  ) {
    if (Array.isArray(vocab) && Array.isArray(scores)) {
      if (vocab.length !== scores.length) {
        throw new Error(`Tokenizer vocab/scores length mismatch (${vocab.length} vs ${scores.length}).`);
      }
      for (let id = 0; id < vocab.length; id += 1) {
        const tok = vocab[id];
        const score = scores[id];
        this.registerPiece(tok, id, score);
      }
    } else if (!Array.isArray(vocab) && !Array.isArray(scores)) {
      const vocabRec = vocab as Readonly<Record<string, number>>;
      const scoresRec = scores as Readonly<Record<string, number>>;
      for (const [tok, id] of Object.entries(vocabRec)) {
        const score = scoresRec[tok] ?? 0;
        this.registerPiece(tok, id, score);
      }
    } else {
      throw new Error("Tokenizer vocab and scores must both be arrays or both be records.");
    }

    this.byteTokens = Array.from(
      { length: 256 },
      (_, b) => `<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`,
    );
  }

  private registerPiece(tok: string, id: number, score: number): void {
    this.token2id.set(tok, id);
    this.token2score.set(tok, score);
    this.id2token[id] = tok;

    // Exclude special/control tokens (<unk>, <s>, </s>, <pad>) and <0xNN> byte fallback tokens
    // from direct substring DP matching so literal "<pad>" or "<0x41>" in text encodes properly.
    const isSpecialOrByte =
      tok === "<unk>" ||
      tok === "<s>" ||
      tok === "</s>" ||
      tok === "<pad>" ||
      /^<0x[0-9A-F]{2}>$/.test(tok);

    if (tok.length > 0 && !isSpecialOrByte) {
      const ch = tok[0];
      let arr = this.byFirstChar.get(ch);
      if (!arr) {
        arr = [];
        this.byFirstChar.set(ch, arr);
      }
      arr.push(tok);
    }
  }

  get vocabSize(): number {
    return this.id2token.length;
  }

  idToPiece(id: number): string {
    return this.id2token[id] ?? "";
  }

  pieceToId(piece: string): number {
    return this.token2id.get(piece) ?? 0;
  }

  encode(rawText: string): number[] {
    if (!rawText) return [];
    let text = rawText.replace(/ /g, METASPACE);
    if (!text.startsWith(METASPACE)) {
      text = METASPACE + text;
    }

    const n = text.length;
    const dp = new Float64Array(n + 1).fill(-1e30);
    const backTok: Array<string | Uint8Array | null> = new Array(n + 1).fill(null);
    const backNext = new Int32Array(n + 1).fill(-1);
    dp[n] = 0;

    for (let i = n - 1; i >= 0; i -= 1) {
      const cands = this.byFirstChar.get(text[i]);
      if (cands) {
        for (let k = 0; k < cands.length; k += 1) {
          const tok = cands[k];
          if (text.startsWith(tok, i)) {
            const j = i + tok.length;
            const score = (this.token2score.get(tok) ?? -100) + dp[j];
            if (score > dp[i]) {
              dp[i] = score;
              backTok[i] = tok;
              backNext[i] = j;
            }
          }
        }
      }

      if (backTok[i] === null) {
        // UTF-8 byte fallback for unseen Unicode code points (including astral-plane surrogate pairs).
        const cp = text.codePointAt(i) ?? 0xfffd;
        const ch = String.fromCodePoint(cp);
        const bytes = this.utf8Encoder.encode(ch);
        let score = dp[i + ch.length];
        for (let bIdx = 0; bIdx < bytes.length; bIdx += 1) {
          const bt = this.byteTokens[bytes[bIdx]];
          score += this.token2score.get(bt) ?? -100;
        }
        dp[i] = score;
        backTok[i] = bytes;
        backNext[i] = i + ch.length;
      }
    }

    const ids: number[] = [];
    for (let i = 0; i < n; ) {
      const tok = backTok[i];
      if (typeof tok === "string") {
        ids.push(this.token2id.get(tok) ?? 0);
      } else if (tok) {
        for (let bIdx = 0; bIdx < tok.length; bIdx += 1) {
          ids.push(this.token2id.get(this.byteTokens[tok[bIdx]]) ?? 0);
        }
      }
      const next = backNext[i];
      if (next <= i) break;
      i = next;
    }
    return ids;
  }

  decode(ids: readonly number[]): string {
    const parts: string[] = [];
    const pendingBytes: number[] = [];

    const flushBytes = () => {
      if (pendingBytes.length === 0) return;
      parts.push(this.utf8Decoder.decode(new Uint8Array(pendingBytes)));
      pendingBytes.length = 0;
    };

    for (let i = 0; i < ids.length; i += 1) {
      const piece = this.id2token[ids[i]] ?? "";
      if (piece.length === 6 && piece.startsWith("<0x") && piece.endsWith(">")) {
        const byteVal = Number.parseInt(piece.slice(3, 5), 16);
        if (Number.isInteger(byteVal) && byteVal >= 0 && byteVal <= 255) {
          pendingBytes.push(byteVal);
          continue;
        }
      }
      flushBytes();
      if (piece === "<unk>" || piece === "<s>" || piece === "</s>" || piece === "<pad>") {
        continue;
      }
      parts.push(piece.replace(/\u2581/g, " "));
    }
    flushBytes();
    return parts.join("").replace(/^ /, "");
  }
}

export function preparePocketTextPrompt(rawText: string): {
  readonly text: string;
  readonly framesAfterEos: number;
} {
  let text = rawText
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/[\r\n]+/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  if (!text) {
    throw new Error("Text cannot be empty.");
  }

  const wordCount = text.split(" ").filter(Boolean).length;
  const framesAfterEosGuess = wordCount <= 4 ? 3 : 1;

  text = text[0].toUpperCase() + text.slice(1);
  if (/[A-Za-z0-9]$/.test(text)) {
    text += ".";
  }
  return { text, framesAfterEos: framesAfterEosGuess + 2 };
}

function findBoundaryIndices(tokens: readonly number[], boundaryTokens: ReadonlySet<number>): number[] {
  const indices: number[] = [0];
  let previousWasBoundary = false;
  for (let i = 0; i < tokens.length; i += 1) {
    if (boundaryTokens.has(tokens[i])) {
      previousWasBoundary = true;
    } else {
      if (previousWasBoundary) {
        indices.push(i);
      }
      previousWasBoundary = false;
    }
  }
  indices.push(tokens.length);
  return indices;
}

function segmentsFromBoundaries(
  tokens: readonly number[],
  boundaries: readonly number[],
  tokenizer: PocketSentencePieceTokenizer,
): Array<{ readonly count: number; readonly text: string }> {
  const out: Array<{ readonly count: number; readonly text: string }> = [];
  for (let i = 0; i < boundaries.length - 1; i += 1) {
    const start = boundaries[i];
    const end = boundaries[i + 1];
    if (end <= start) continue;
    const text = tokenizer.decode(tokens.slice(start, end)).trim();
    if (text.length > 0) {
      out.push({ count: end - start, text });
    }
  }
  return out;
}

function hardSplitLongSegment(
  segmentText: string,
  tokenizer: PocketSentencePieceTokenizer,
  maxTokens: number,
): string[] {
  const words = segmentText.split(/\s+/).filter(Boolean);
  if (words.length <= 1) {
    // Single giant token/word: split directly by token count.
    const toks = tokenizer.encode(segmentText);
    const pieces: string[] = [];
    for (let i = 0; i < toks.length; i += maxTokens) {
      const piece = tokenizer.decode(toks.slice(i, i + maxTokens)).trim();
      if (piece) pieces.push(piece);
    }
    return pieces;
  }

  const chunks: string[] = [];
  let current = "";
  for (const word of words) {
    const candidate = current ? `${current} ${word}` : word;
    if (tokenizer.encode(candidate).length <= maxTokens) {
      current = candidate;
    } else {
      if (current) {
        chunks.push(current);
      }
      if (tokenizer.encode(word).length <= maxTokens) {
        current = word;
      } else {
        const toks = tokenizer.encode(word);
        for (let i = 0; i < toks.length; i += maxTokens) {
          const piece = tokenizer.decode(toks.slice(i, i + maxTokens)).trim();
          if (piece) chunks.push(piece);
        }
        current = "";
      }
    }
  }
  if (current) {
    chunks.push(current);
  }
  return chunks;
}

// Splits arbitrarily long text into sentence/clause chunks guaranteed to stay <= maxTokens (default 50).
export function splitPocketTextIntoChunks(
  rawText: string,
  tokenizer: PocketSentencePieceTokenizer,
  maxTokens = 50,
): string[] {
  const limit = Math.max(8, Math.floor(maxTokens));
  const { text: prepared } = preparePocketTextPrompt(rawText);
  const fullTokens = tokenizer.encode(prepared);
  if (fullTokens.length <= limit) {
    return [prepared];
  }

  const eosTokens = new Set(tokenizer.encode(".!...?").slice(1));
  const fallbackTokens = new Set(tokenizer.encode(",;:").slice(1));

  const sentenceBoundaries = findBoundaryIndices(fullTokens, eosTokens);
  const sentenceSegments = segmentsFromBoundaries(fullTokens, sentenceBoundaries, tokenizer);

  const refined: Array<{ readonly count: number; readonly text: string }> = [];
  for (const seg of sentenceSegments) {
    const segTokens = tokenizer.encode(seg.text);
    if (segTokens.length <= limit) {
      refined.push({ count: segTokens.length, text: seg.text });
      continue;
    }

    const subBoundaries = findBoundaryIndices(segTokens, fallbackTokens);
    const subSegments = segmentsFromBoundaries(segTokens, subBoundaries, tokenizer);
    const candidates = subSegments.length > 1 ? subSegments : [{ count: segTokens.length, text: seg.text }];

    for (const sub of candidates) {
      const subTokLen = tokenizer.encode(sub.text).length;
      if (subTokLen <= limit) {
        refined.push({ count: subTokLen, text: sub.text });
      } else {
        for (const piece of hardSplitLongSegment(sub.text, tokenizer, limit)) {
          refined.push({ count: tokenizer.encode(piece).length, text: piece });
        }
      }
    }
  }

  const chunks: string[] = [];
  let current = "";
  for (const seg of refined) {
    if (!current) {
      current = seg.text;
      continue;
    }
    const merged = `${current} ${seg.text}`;
    if (tokenizer.encode(merged).length <= limit) {
      current = merged;
    } else {
      chunks.push(current.trim());
      current = seg.text;
    }
  }
  if (current.trim()) {
    chunks.push(current.trim());
  }
  return chunks;
}

export function decodeBosBase64ToFloat32(
  bosData: string | readonly number[],
  expectedDim = 1024,
): Float32Array {
  if (Array.isArray(bosData)) {
    if (bosData.length !== expectedDim) {
      throw new Error(`Invalid bosBeforeVoice length: ${bosData.length} (expected ${expectedDim}).`);
    }
    return Float32Array.from(bosData);
  }
  const binary = atob(bosData as string);
  if (binary.length !== expectedDim * 4) {
    throw new Error(
      `Invalid bosBeforeVoice byte length: ${binary.length} (expected ${expectedDim * 4}).`,
    );
  }
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i += 1) {
    bytes[i] = binary.charCodeAt(i);
  }
  return new Float32Array(bytes.buffer);
}

export function prepareReferencePcm24k(
  pcm: Float32Array,
  options?: {
    readonly maxSamples?: number;
    readonly silenceThreshold?: number;
    readonly padSamples?: number;
  },
): Float32Array {
  const maxSamples = options?.maxSamples ?? WORKER_MAX_REF_SAMPLES;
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
    // Only apply silence trim if at least 0.3s remains; otherwise keep original buffer.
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

// Seeded Mulberry32 + Box-Muller Gaussian sampler matching clone_voice_wasm.mjs.
function createNormalRng(seedVal: number): (stddev: number) => number {
  let state = seedVal >>> 0;
  const rand = (): number => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  let spare: number | null = null;
  return (stddev: number): number => {
    if (spare !== null) {
      const val = spare;
      spare = null;
      return val * stddev;
    }
    let u = 0;
    let v = 0;
    while (u <= 1e-12) u = rand();
    v = rand();
    const mag = Math.sqrt(-2.0 * Math.log(u));
    spare = mag * Math.sin(2.0 * Math.PI * v);
    return mag * Math.cos(2.0 * Math.PI * v) * stddev;
  };
}

type OrtWasmModule = typeof import("onnxruntime-web/wasm");
type OrtSession = import("onnxruntime-web/wasm").InferenceSession;
type OrtTensor = import("onnxruntime-web/wasm").Tensor;

interface SavedStateTensor {
  readonly dtype: "float32" | "bool" | "int64";
  readonly shape: readonly number[];
  readonly data: Float32Array | Uint8Array | BigInt64Array;
}

let ortMod: OrtWasmModule | null = null;
let ortConfiguredKey: string | null = null;
let ortWasmBlobUrl: string | null = null;
let activeThreads = 1;

let cachedMeta: PocketTtsMeta | null = null;
let cachedTokenizer: PocketSentencePieceTokenizer | null = null;
let cachedBosBeforeVoice: Float32Array | null = null;

let textCondSession: OrtSession | null = null;
let flowLmMainSession: OrtSession | null = null;
let flowLmFlowSession: OrtSession | null = null;
let mimiDecoderSession: OrtSession | null = null;

let activeSynthReqId: number | null = null;
const abortedReqIds = new Set<number>();

function post(msg: PocketWorkerResponse, transfer?: Transferable[]): void {
  const workerSelf = self as unknown as {
    postMessage(message: unknown, transfer?: Transferable[]): void;
  };
  if (transfer && transfer.length > 0) {
    workerSelf.postMessage(msg, transfer);
  } else {
    workerSelf.postMessage(msg);
  }
}

function disposeSafe(tensor: OrtTensor | null | undefined): void {
  if (!tensor) return;
  try {
    tensor.dispose();
  } catch {
    // Ignore already-disposed tensors.
  }
}

async function computeSha256Hex(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  const view = new Uint8Array(digest);
  let hex = "";
  for (let i = 0; i < view.length; i += 1) {
    hex += view[i].toString(16).padStart(2, "0");
  }
  return hex;
}

async function openPocketOpfsDir(): Promise<FileSystemDirectoryHandle | null> {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(POCKET_CACHE_NAMESPACE, { create: true });
  } catch {
    return null;
  }
}

async function readCachedBytes(
  cacheName: string,
  expectedBytes: number,
): Promise<Uint8Array<ArrayBuffer> | null> {
  const opfsDir = await openPocketOpfsDir();
  if (opfsDir) {
    try {
      const fh = await opfsDir.getFileHandle(cacheName);
      const file = await fh.getFile();
      if (expectedBytes > 0 ? file.size === expectedBytes : file.size > 0) {
        return new Uint8Array(await file.arrayBuffer());
      }
      await opfsDir.removeEntry(cacheName).catch(() => {});
    } catch {
      // Cache miss
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(POCKET_CACHE_NAMESPACE);
      const match = await cache.match(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`);
      if (match) {
        const bytes = new Uint8Array(await match.arrayBuffer());
        if (expectedBytes > 0 ? bytes.byteLength === expectedBytes : bytes.byteLength > 0) {
          return bytes;
        }
        await cache.delete(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`).catch(() => {});
      }
    } catch {
      // Ignore Cache API errors
    }
  }
  return null;
}

async function writeCachedBytes(cacheName: string, bytes: Uint8Array<ArrayBuffer>): Promise<void> {
  const opfsDir = await openPocketOpfsDir();
  if (opfsDir) {
    try {
      const fh = await opfsDir.getFileHandle(cacheName, { create: true });
      const writable = await fh.createWritable();
      try {
        await writable.write(bytes);
        await writable.close();
        return;
      } catch {
        await writable.abort().catch(() => {});
        await opfsDir.removeEntry(cacheName).catch(() => {});
      }
    } catch {
      // Fall through to Cache API
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(POCKET_CACHE_NAMESPACE);
      await cache.put(
        `${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`,
        new Response(bytes, {
          headers: {
            "Content-Type": "application/octet-stream",
            "Content-Length": String(bytes.byteLength),
          },
        }),
      );
    } catch {
      // Ignore quota errors
    }
  }
}

async function fetchStreamBytes(
  urls: readonly string[],
  expectedBytes: number,
  onChunk: (loaded: number, total: number) => void,
): Promise<Uint8Array<ArrayBuffer>> {
  let lastError: unknown = null;
  for (const url of urls) {
    try {
      const res = await fetch(url, { mode: "cors", credentials: "omit" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} fetching ${url}`);
      }
      const headerLen = Number(res.headers.get("content-length") || 0);
      const total = headerLen > 0 ? headerLen : expectedBytes;

      if (!res.body) {
        const buf = new Uint8Array(await res.arrayBuffer());
        onChunk(buf.byteLength, Math.max(total, buf.byteLength));
        return buf;
      }

      const reader = res.body.getReader();
      const chunks: Uint8Array[] = [];
      let received = 0;
      let lastReport = 0;
      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        if (value && value.byteLength > 0) {
          chunks.push(value);
          received += value.byteLength;
          const now = performance.now();
          if (now - lastReport >= 60 || received >= total) {
            lastReport = now;
            onChunk(received, Math.max(total, received));
          }
        }
      }
      const out = new Uint8Array(new ArrayBuffer(received));
      let offset = 0;
      for (const chunk of chunks) {
        out.set(chunk, offset);
        offset += chunk.byteLength;
      }
      onChunk(received, Math.max(total, received));
      return out;
    } catch (err) {
      lastError = pickCandidateError(lastError, err);
    }
  }
  throw lastError instanceof Error ? lastError : new Error("Failed to download Pocket-TTS asset.");
}

async function fetchOrLoadAsset(
  reqId: number,
  asset: PocketAssetRequest,
  strictSha256: boolean,
  offsetBytes: number,
  grandTotalBytes: number,
  silent = false,
): Promise<{ readonly bytes: Uint8Array<ArrayBuffer>; readonly fromCache: boolean }> {
  const cached = await readCachedBytes(asset.cacheName, asset.expectedBytes);
  if (cached) {
    if (strictSha256 && asset.expectedSha256) {
      if (!silent) {
        post({
          id: reqId,
          type: "progress",
          phase: "verifying",
          loaded: offsetBytes + cached.byteLength,
          total: grandTotalBytes,
          message: `Verifying cached ${asset.label}...`,
          fromCache: true,
        });
      }
      const actual = await computeSha256Hex(cached);
      if (actual.toLowerCase() === asset.expectedSha256.toLowerCase()) {
        return { bytes: cached, fromCache: true };
      }
    } else {
      if (!silent) {
        post({
          id: reqId,
          type: "progress",
          phase: "downloading",
          loaded: offsetBytes + cached.byteLength,
          total: grandTotalBytes,
          message: `Loaded ${asset.label} from cache`,
          fromCache: true,
        });
      }
      return { bytes: cached, fromCache: true };
    }
  }

  const downloaded = await fetchStreamBytes(asset.urls, asset.expectedBytes, (loaded, fileTotal) => {
    if (!silent) {
      post({
        id: reqId,
        type: "progress",
        phase: "downloading",
        loaded: offsetBytes + loaded,
        total: Math.max(grandTotalBytes, offsetBytes + fileTotal),
        message: `Downloading ${asset.label}...`,
        fromCache: false,
      });
    }
  });

  if (asset.expectedBytes > 0 && downloaded.byteLength !== asset.expectedBytes) {
    throw new Error(
      `${asset.label} size mismatch (${downloaded.byteLength} B vs expected ${asset.expectedBytes} B).`,
    );
  }

  if (strictSha256 && asset.expectedSha256) {
    if (!silent) {
      post({
        id: reqId,
        type: "progress",
        phase: "verifying",
        loaded: offsetBytes + downloaded.byteLength,
        total: grandTotalBytes,
        message: `Verifying SHA-256 for ${asset.label}...`,
        fromCache: false,
      });
    }
    const actual = await computeSha256Hex(downloaded);
    if (actual.toLowerCase() !== asset.expectedSha256.toLowerCase()) {
      throw new Error(`SHA-256 mismatch for ${asset.label}.`);
    }
  }

  await writeCachedBytes(asset.cacheName, downloaded);
  return { bytes: downloaded, fromCache: false };
}

async function ensureOrtWasm(
  reqId: number,
  ortConfig: PocketOrtWasmConfig,
  strictSha256: boolean,
): Promise<OrtWasmModule> {
  const key = `${ortConfig.mjsUrl}|${ortConfig.wasmUrl}|${ortConfig.numThreads}`;
  if (ortMod && ortConfiguredKey === key) {
    return ortMod;
  }

  let wasmUrlForOrt = ortConfig.wasmUrl;
  if (ortConfig.isRemoteWasm) {
    const res = await fetchOrLoadAsset(
      reqId,
      {
        cacheName: ortConfig.cacheName,
        label: "ONNX WebAssembly runtime",
        urls: [ortConfig.wasmUrl],
        expectedBytes: ortConfig.expectedBytes,
        expectedSha256: ortConfig.expectedSha256,
      },
      strictSha256,
      0,
      ortConfig.expectedBytes,
    );
    if (ortWasmBlobUrl) {
      URL.revokeObjectURL(ortWasmBlobUrl);
    }
    ortWasmBlobUrl = URL.createObjectURL(new Blob([res.bytes], { type: "application/wasm" }));
    wasmUrlForOrt = ortWasmBlobUrl;
  }

  const mod = await import("onnxruntime-web/wasm");
  activeThreads = Math.max(1, ortConfig.numThreads);
  mod.env.wasm.numThreads = activeThreads;
  mod.env.wasm.simd = true;
  mod.env.wasm.proxy = false;
  mod.env.logLevel = "error";
  mod.env.wasm.wasmPaths = {
    mjs: ortConfig.mjsUrl,
    wasm: wasmUrlForOrt,
  };
  ortMod = mod;
  ortConfiguredKey = key;
  return mod;
}

async function ensureMetaLoaded(
  reqId: number,
  metaAsset: PocketAssetRequest,
  strictSha256: boolean,
  offsetBytes: number,
  grandTotalBytes: number,
): Promise<{
  readonly meta: PocketTtsMeta;
  readonly tokenizer: PocketSentencePieceTokenizer;
  readonly bosBeforeVoice: Float32Array;
  readonly fromCache: boolean;
}> {
  if (cachedMeta && cachedTokenizer && cachedBosBeforeVoice) {
    return {
      meta: cachedMeta,
      tokenizer: cachedTokenizer,
      bosBeforeVoice: cachedBosBeforeVoice,
      fromCache: true,
    };
  }

  const { bytes, fromCache } = await fetchOrLoadAsset(
    reqId,
    metaAsset,
    strictSha256,
    offsetBytes,
    grandTotalBytes,
  );
  const meta = JSON.parse(new TextDecoder("utf-8").decode(bytes)) as PocketTtsMeta;
  if (!Array.isArray(meta.vocab) || meta.vocab.length !== 4000) {
    throw new Error("Invalid Pocket-TTS metadata: expected 4,000 vocab tokens.");
  }
  if (!Array.isArray(meta.scores) || meta.scores.length !== 4000) {
    throw new Error("Invalid Pocket-TTS metadata: expected 4,000 token scores.");
  }
  if (!Array.isArray(meta.flowLmInitManifest) || meta.flowLmInitManifest.length !== 18) {
    throw new Error("Invalid Pocket-TTS metadata: expected 18 flow_lm state entries.");
  }
  if (!Array.isArray(meta.decoderInitManifest) || meta.decoderInitManifest.length !== 56) {
    throw new Error("Invalid Pocket-TTS metadata: expected 56 mimi_decoder state entries.");
  }

  const bosBeforeVoice = decodeBosBase64ToFloat32(meta.bosBeforeVoice, meta.conditioningDim);
  const tokenizer = new PocketSentencePieceTokenizer(meta.vocab, meta.scores);

  cachedMeta = meta;
  cachedTokenizer = tokenizer;
  cachedBosBeforeVoice = bosBeforeVoice;
  return { meta, tokenizer, bosBeforeVoice, fromCache };
}

function initStateFromManifest(
  ort: OrtWasmModule,
  manifest: readonly PocketStateManifestEntry[],
): Record<string, OrtTensor> {
  const state: Record<string, OrtTensor> = {};
  for (let i = 0; i < manifest.length; i += 1) {
    const entry = manifest[i];
    const numel = entry.shape.reduce((a, b) => a * b, 1);
    if (entry.dtype === "float32") {
      const arr = new Float32Array(numel);
      if (entry.fill === "nan") arr.fill(Number.NaN);
      else if (entry.fill === "ones") arr.fill(1);
      state[entry.input_name] = new ort.Tensor("float32", arr, entry.shape);
    } else if (entry.dtype === "bool") {
      const arr = new Uint8Array(numel);
      if (entry.fill === "ones" || entry.fill === "true") arr.fill(1);
      state[entry.input_name] = new ort.Tensor("bool", arr, entry.shape);
    } else if (entry.dtype === "int64") {
      const arr = new BigInt64Array(numel);
      if (entry.fill === "ones") arr.fill(1n);
      state[entry.input_name] = new ort.Tensor("int64", arr, entry.shape);
    } else {
      throw new Error(`Unsupported manifest dtype: ${String(entry.dtype)}`);
    }
  }
  return state;
}

function snapshotState(
  state: Readonly<Record<string, OrtTensor>>,
  manifest: readonly PocketStateManifestEntry[],
): Record<string, SavedStateTensor> {
  const snap: Record<string, SavedStateTensor> = {};
  for (let i = 0; i < manifest.length; i += 1) {
    const entry = manifest[i];
    const tensor = state[entry.input_name];
    const shape = Array.from(tensor.dims);
    if (entry.dtype === "float32") {
      snap[entry.input_name] = {
        dtype: "float32",
        shape,
        data: Float32Array.from(tensor.data as Float32Array),
      };
    } else if (entry.dtype === "bool") {
      snap[entry.input_name] = {
        dtype: "bool",
        shape,
        data: Uint8Array.from(tensor.data as Uint8Array),
      };
    } else {
      snap[entry.input_name] = {
        dtype: "int64",
        shape,
        data: BigInt64Array.from(tensor.data as BigInt64Array),
      };
    }
  }
  return snap;
}

function restoreStateFromSnapshot(
  ort: OrtWasmModule,
  snap: Readonly<Record<string, SavedStateTensor>>,
): Record<string, OrtTensor> {
  const state: Record<string, OrtTensor> = {};
  for (const [name, item] of Object.entries(snap)) {
    if (item.dtype === "float32") {
      state[name] = new ort.Tensor("float32", Float32Array.from(item.data as Float32Array), item.shape);
    } else if (item.dtype === "bool") {
      state[name] = new ort.Tensor("bool", Uint8Array.from(item.data as Uint8Array), item.shape);
    } else {
      state[name] = new ort.Tensor("int64", BigInt64Array.from(item.data as BigInt64Array), item.shape);
    }
  }
  return state;
}

function disposeState(state: Record<string, OrtTensor>): void {
  for (const key of Object.keys(state)) {
    disposeSafe(state[key]);
    delete state[key];
  }
}

async function unloadSynthSessions(): Promise<void> {
  await Promise.all([
    textCondSession?.release().catch(() => {}),
    flowLmMainSession?.release().catch(() => {}),
    flowLmFlowSession?.release().catch(() => {}),
    mimiDecoderSession?.release().catch(() => {}),
  ]);
  textCondSession = null;
  flowLmMainSession = null;
  flowLmFlowSession = null;
  mimiDecoderSession = null;
}

async function handleEncodeVoice(
  req: Extract<PocketWorkerRequest, { readonly type: "encode-voice" }>,
): Promise<void> {
  const refPcm = prepareReferencePcm24k(req.pcm24k);
  if (refPcm.length < 2_400) {
    throw new Error("Reference audio is too short. Record or upload at least 1 second of clear speech.");
  }

  const totalBytes = req.metaAsset.expectedBytes + req.encoderAsset.expectedBytes;
  post({
    id: req.id,
    type: "progress",
    phase: "checking",
    loaded: 0,
    total: totalBytes,
    message: "Preparing Pocket-TTS voice encoder...",
    fromCache: false,
  });

  const ort = await ensureOrtWasm(req.id, req.ortConfig, req.strictSha256);
  const { meta, bosBeforeVoice } = await ensureMetaLoaded(
    req.id,
    req.metaAsset,
    req.strictSha256,
    0,
    totalBytes,
  );

  const encAssetRes = await fetchOrLoadAsset(
    req.id,
    req.encoderAsset,
    req.strictSha256,
    req.metaAsset.expectedBytes,
    totalBytes,
  );

  post({
    id: req.id,
    type: "progress",
    phase: "encoding",
    loaded: totalBytes,
    total: totalBytes,
    message: "Encoding voice fingerprint offline...",
    fromCache: encAssetRes.fromCache,
  });

  const t0 = performance.now();
  let encoderSess: OrtSession | null = null;
  let audioTensor: OrtTensor | null = null;
  let encOut: Record<string, OrtTensor> | null = null;
  let rawLatents: Float32Array;
  let rawFrames: number;

  try {
    encoderSess = await ort.InferenceSession.create(encAssetRes.bytes, {
      executionProviders: ["wasm"],
      graphOptimizationLevel: "all",
      logSeverityLevel: 3,
    });
    audioTensor = new ort.Tensor("float32", refPcm, [1, 1, refPcm.length]);
    encOut = await encoderSess.run({ audio: audioTensor });
    const latentTensor = encOut.latents ?? Object.values(encOut)[0];
    rawLatents = Float32Array.from(latentTensor.data as Float32Array);
    rawFrames = Number(latentTensor.dims[1] ?? Math.floor(rawLatents.length / meta.conditioningDim));
  } finally {
    disposeSafe(audioTensor);
    if (encOut) {
      for (const t of Object.values(encOut)) disposeSafe(t);
    }
    // Always release mimi_encoder_int8 immediately after encoding to keep mobile RAM low.
    if (encoderSess) {
      await encoderSess.release().catch(() => {});
      encoderSess = null;
    }
  }

  const condDim = meta.conditioningDim;
  const totalFrames = meta.insertBosBeforeVoice ? rawFrames + 1 : rawFrames;
  const embedding = new Float32Array(totalFrames * condDim);
  if (meta.insertBosBeforeVoice) {
    embedding.set(bosBeforeVoice, 0);
    embedding.set(rawLatents, condDim);
  } else {
    embedding.set(rawLatents, 0);
  }

  const elapsedMs = Math.max(1, Math.round(performance.now() - t0));
  const durationSec = Number((refPcm.length / (meta.sampleRate || WORKER_SAMPLE_RATE)).toFixed(3));

  post({
    id: req.id,
    type: "progress",
    phase: "ready",
    loaded: totalBytes,
    total: totalBytes,
    message: "Voice fingerprint encoded",
    fromCache: encAssetRes.fromCache,
  });

  post(
    {
      id: req.id,
      type: "encoded-voice",
      embedding,
      shape: [1, totalFrames, condDim],
      frames: totalFrames,
      rawFrames,
      dim: condDim,
      durationSec,
      elapsedMs,
    },
    [embedding.buffer],
  );
}

async function ensureSynthSessionsLoaded(
  reqId: number,
  assets: PocketSynthAssetBundle,
  ortConfig: PocketOrtWasmConfig,
  strictSha256: boolean,
): Promise<{ readonly createMs: number; readonly fromCache: boolean; readonly threads: number }> {
  if (
    ortMod &&
    cachedMeta &&
    cachedTokenizer &&
    textCondSession &&
    flowLmMainSession &&
    flowLmFlowSession &&
    mimiDecoderSession
  ) {
    return { createMs: 0, fromCache: true, threads: activeThreads };
  }

  const grandTotal =
    assets.metaAsset.expectedBytes +
    assets.textConditionerAsset.expectedBytes +
    assets.flowLmMainAsset.expectedBytes +
    assets.flowLmFlowAsset.expectedBytes +
    assets.mimiDecoderAsset.expectedBytes;

  post({
    id: reqId,
    type: "progress",
    phase: "checking",
    loaded: 0,
    total: grandTotal,
    message: "Checking local cache for Pocket-TTS...",
    fromCache: false,
  });

  const ort = await ensureOrtWasm(reqId, ortConfig, strictSha256);

  let offset = 0;
  let allFromCache = true;

  const metaRes = await ensureMetaLoaded(reqId, assets.metaAsset, strictSha256, offset, grandTotal);
  offset += assets.metaAsset.expectedBytes;
  if (!metaRes.fromCache) allFromCache = false;

  const loadBlob = async (asset: PocketAssetRequest): Promise<Uint8Array<ArrayBuffer>> => {
    const res = await fetchOrLoadAsset(reqId, asset, strictSha256, offset, grandTotal);
    offset += res.bytes.byteLength;
    if (!res.fromCache) allFromCache = false;
    return res.bytes;
  };

  const textCondBytes = await loadBlob(assets.textConditionerAsset);
  const lmMainBytes = await loadBlob(assets.flowLmMainAsset);
  const lmFlowBytes = await loadBlob(assets.flowLmFlowAsset);
  const decoderBytes = await loadBlob(assets.mimiDecoderAsset);

  post({
    id: reqId,
    type: "progress",
    phase: "initializing",
    loaded: grandTotal,
    total: grandTotal,
    message: `Initializing Pocket-TTS (${activeThreads}T WASM)...`,
    fromCache: allFromCache,
  });

  const t0 = performance.now();
  await unloadSynthSessions();

  const sessionOpts = {
    executionProviders: ["wasm"] as const,
    graphOptimizationLevel: "all" as const,
    logSeverityLevel: 3 as const,
  };

  textCondSession = await ort.InferenceSession.create(textCondBytes, sessionOpts);
  flowLmMainSession = await ort.InferenceSession.create(lmMainBytes, sessionOpts);
  flowLmFlowSession = await ort.InferenceSession.create(lmFlowBytes, sessionOpts);
  mimiDecoderSession = await ort.InferenceSession.create(decoderBytes, sessionOpts);

  const createMs = Math.max(1, Math.round(performance.now() - t0));

  post({
    id: reqId,
    type: "progress",
    phase: "ready",
    loaded: grandTotal,
    total: grandTotal,
    message: "Pocket-TTS ready",
    fromCache: allFromCache,
  });

  return { createMs, fromCache: allFromCache, threads: activeThreads };
}

async function handleLoadSynth(
  req: Extract<PocketWorkerRequest, { readonly type: "load-synth" }>,
): Promise<void> {
  const res = await ensureSynthSessionsLoaded(req.id, req.assets, req.ortConfig, req.strictSha256);
  post({
    id: req.id,
    type: "loaded-synth",
    createMs: res.createMs,
    fromCache: res.fromCache,
    threads: res.threads,
  });
}

async function handleSynthesize(
  req: Extract<PocketWorkerRequest, { readonly type: "synthesize" }>,
): Promise<void> {
  if (abortedReqIds.has(req.id)) {
    abortedReqIds.delete(req.id);
    throw new DOMException("Synthesis aborted", "AbortError");
  }

  if (
    (!ortMod ||
      !cachedMeta ||
      !cachedTokenizer ||
      !textCondSession ||
      !flowLmMainSession ||
      !flowLmFlowSession ||
      !mimiDecoderSession) &&
    req.assets &&
    req.ortConfig
  ) {
    await ensureSynthSessionsLoaded(req.id, req.assets, req.ortConfig, req.strictSha256 ?? true);
  }

  if (
    !ortMod ||
    !cachedMeta ||
    !cachedTokenizer ||
    !textCondSession ||
    !flowLmMainSession ||
    !flowLmFlowSession ||
    !mimiDecoderSession
  ) {
    throw new Error("Pocket-TTS synthesis sessions are not loaded.");
  }

  const ort = ortMod;
  const meta = cachedMeta;
  const tokenizer = cachedTokenizer;

  const condDim = meta.conditioningDim;
  const latentDim = meta.latentDim;
  if (req.frames < 1 || req.voiceEmbedding.length !== req.frames * condDim) {
    throw new Error(
      `Invalid voice embedding shape (got ${req.voiceEmbedding.length} floats for ${req.frames}x${condDim}).`,
    );
  }

  const lsdSteps = Math.max(1, Math.min(10, Math.round(req.lsdSteps ?? 1)));
  const temperature = Math.max(0, Math.min(1.5, req.temperature ?? 0.3));
  const seed = req.seed ?? 42;
  const firstChunkFrames = Math.max(1, Math.min(8, Math.round(req.firstChunkFrames ?? 2)));
  const decodeChunkFrames = Math.max(4, Math.min(15, Math.round(req.decodeChunkFrames ?? 12)));

  const sentenceChunks = splitPocketTextIntoChunks(req.text, tokenizer, meta.maxTokenPerChunk);
  if (sentenceChunks.length === 0) {
    throw new Error("Enter some text to synthesize.");
  }

  activeSynthReqId = req.id;
  const startedAt = performance.now();
  let firstAudioMs = 0;
  let emittedChunkIndex = 0;
  let totalGeneratedFrames = 0;
  const allAudioChunks: Float32Array[] = [];

  const dt = 1.0 / lsdSteps;
  const stBuffers: Array<readonly [OrtTensor, OrtTensor]> = [];
  for (let j = 0; j < lsdSteps; j += 1) {
    const s = j / lsdSteps;
    const t = s + dt;
    stBuffers.push([
      new ort.Tensor("float32", Float32Array.from([s]), [1, 1]),
      new ort.Tensor("float32", Float32Array.from([t]), [1, 1]),
    ]);
  }

  const emptySeq = new ort.Tensor("float32", new Float32Array(0), [1, 0, latentDim]);
  const emptyText = new ort.Tensor("float32", new Float32Array(0), [1, 0, condDim]);
  const voiceEmbTensor = new ort.Tensor(
    "float32",
    req.voiceEmbedding,
    [1, req.frames, condDim],
  );
  const normalRng = createNormalRng(seed);
  const noiseStd = temperature > 0 ? Math.sqrt(temperature) : 0;

  let cachedVoiceStateSnap: Record<string, SavedStateTensor> | null = null;

  try {
    post({
      id: req.id,
      type: "progress",
      phase: "synthesizing",
      loaded: 0,
      total: sentenceChunks.length,
      message: "Synthesizing cloned voice...",
      fromCache: true,
    });

    for (let sIdx = 0; sIdx < sentenceChunks.length; sIdx += 1) {
      if (abortedReqIds.has(req.id)) {
        throw new DOMException("Synthesis aborted", "AbortError");
      }

      const { text: preparedChunk, framesAfterEos } = preparePocketTextPrompt(sentenceChunks[sIdx]);
      const tokenIds = tokenizer.encode(preparedChunk);
      if (tokenIds.length === 0) continue;

      let lmState: Record<string, OrtTensor> = {};
      let decState: Record<string, OrtTensor> = {};
      let tokenIdsTensor: OrtTensor | null = null;
      let textEmbTensor: OrtTensor | null = null;

      try {
        // 1) Text conditioning
        const tokenBigInts = new BigInt64Array(tokenIds.length);
        for (let i = 0; i < tokenIds.length; i += 1) {
          tokenBigInts[i] = BigInt(tokenIds[i]);
        }
        tokenIdsTensor = new ort.Tensor("int64", tokenBigInts, [1, tokenIds.length]);
        const tcOut = await textCondSession.run({ token_ids: tokenIdsTensor });
        disposeSafe(tokenIdsTensor);
        tokenIdsTensor = null;
        textEmbTensor = tcOut.embeddings ?? Object.values(tcOut)[0];

        // 2) Flow-LM state init + voice prefill (cached across sentence chunks in multi-sentence calls)
        if (cachedVoiceStateSnap) {
          lmState = restoreStateFromSnapshot(ort, cachedVoiceStateSnap);
        } else {
          lmState = initStateFromManifest(ort, meta.flowLmInitManifest);
          const voiceOut = await flowLmMainSession.run({
            sequence: emptySeq,
            text_embeddings: voiceEmbTensor,
            ...lmState,
          });
          for (let i = 0; i < meta.flowLmInitManifest.length; i += 1) {
            const entry = meta.flowLmInitManifest[i];
            disposeSafe(lmState[entry.input_name]);
            lmState[entry.input_name] = voiceOut[entry.output_name];
          }
          disposeSafe(voiceOut.conditioning);
          disposeSafe(voiceOut.eos_logit);
          if (sentenceChunks.length > 1) {
            cachedVoiceStateSnap = snapshotState(lmState, meta.flowLmInitManifest);
          }
        }

        // 3) Text prefill
        const textOut = await flowLmMainSession.run({
          sequence: emptySeq,
          text_embeddings: textEmbTensor,
          ...lmState,
        });
        for (let i = 0; i < meta.flowLmInitManifest.length; i += 1) {
          const entry = meta.flowLmInitManifest[i];
          disposeSafe(lmState[entry.input_name]);
          lmState[entry.input_name] = textOut[entry.output_name];
        }
        disposeSafe(textOut.conditioning);
        disposeSafe(textOut.eos_logit);
        disposeSafe(textEmbTensor);
        textEmbTensor = null;

        // 4) Stateful Mimi decoder init (all 20 bool */first flags initialized to true!)
        decState = initStateFromManifest(ort, meta.decoderInitManifest);

        const flushDecoderFrames = async (framesBatch: Float32Array[]): Promise<void> => {
          if (framesBatch.length === 0) return;
          const nFrames = framesBatch.length;
          const chunkBuf = new Float32Array(nFrames * latentDim);
          for (let f = 0; f < nFrames; f += 1) {
            chunkBuf.set(framesBatch[f], f * latentDim);
          }
          const latentTensor = new ort.Tensor("float32", chunkBuf, [1, nFrames, latentDim]);
          let decOut: Record<string, OrtTensor>;
          try {
            decOut = await mimiDecoderSession!.run({
              latent: latentTensor,
              ...decState,
            });
          } finally {
            disposeSafe(latentTensor);
          }

          const rawAudio = (decOut.audio_frame ?? Object.values(decOut)[0]).data as Float32Array;
          const cleanPcm = new Float32Array(rawAudio.length);
          for (let i = 0; i < rawAudio.length; i += 1) {
            const v = rawAudio[i];
            cleanPcm[i] = Number.isFinite(v) ? Math.max(-1, Math.min(1, v)) : 0;
          }
          disposeSafe(decOut.audio_frame);

          for (let i = 0; i < meta.decoderInitManifest.length; i += 1) {
            const entry = meta.decoderInitManifest[i];
            disposeSafe(decState[entry.input_name]);
            decState[entry.input_name] = decOut[entry.output_name];
          }

          allAudioChunks.push(cleanPcm);
          const transferCopy = Float32Array.from(cleanPcm);
          const isFirst = emittedChunkIndex === 0;
          if (isFirst) {
            firstAudioMs = Math.max(1, Math.round(performance.now() - startedAt));
          }
          post(
            {
              id: req.id,
              type: "audio-chunk",
              pcm24k: transferCopy,
              sampleRate: meta.sampleRate,
              chunkIndex: emittedChunkIndex,
              frameCount: nFrames,
              isFirst,
            },
            [transferCopy.buffer],
          );
          emittedChunkIndex += 1;
        };

        // 5) Autoregressive Flow-LM + Euler flow matching + streaming Mimi decode
        const frameLimit = Math.min(
          600,
          Math.max(16, Math.ceil((tokenIds.length / 3.0 + 3.0) * meta.frameRate)),
        );
        let curData = new Float32Array(latentDim).fill(Number.NaN); // BOS = NaN[1,1,32]
        let eosStep: number | null = null;
        const pendingFrames: Float32Array[] = [];
        let sentFirstChunkForSentence = false;

        for (let step = 0; step < frameLimit; step += 1) {
          if (abortedReqIds.has(req.id)) {
            throw new DOMException("Synthesis aborted", "AbortError");
          }

          const seqTensor = new ort.Tensor("float32", curData, [1, 1, latentDim]);
          let lmOut: Record<string, OrtTensor>;
          try {
            lmOut = await flowLmMainSession.run({
              sequence: seqTensor,
              text_embeddings: emptyText,
              ...lmState,
            });
          } finally {
            disposeSafe(seqTensor);
          }

          const conditioning = lmOut.conditioning;
          const eosLogit = (lmOut.eos_logit.data as Float32Array)[0];
          disposeSafe(lmOut.eos_logit);
          for (let i = 0; i < meta.flowLmInitManifest.length; i += 1) {
            const entry = meta.flowLmInitManifest[i];
            disposeSafe(lmState[entry.input_name]);
            lmState[entry.input_name] = lmOut[entry.output_name];
          }

          if (eosStep === null && eosLogit > -4.0) {
            eosStep = step;
          }
          if (eosStep !== null && step >= eosStep + framesAfterEos) {
            disposeSafe(conditioning);
            break;
          }

          const x = new Float32Array(latentDim);
          if (noiseStd > 0) {
            for (let d = 0; d < latentDim; d += 1) {
              x[d] = normalRng(noiseStd);
            }
          }

          try {
            for (let j = 0; j < lsdSteps; j += 1) {
              const [sTensor, tTensor] = stBuffers[j];
              const xTensor = new ort.Tensor("float32", x, [1, latentDim]);
              let flowOut: Record<string, OrtTensor>;
              try {
                flowOut = await flowLmFlowSession.run({
                  c: conditioning,
                  s: sTensor,
                  t: tTensor,
                  x: xTensor,
                });
              } finally {
                disposeSafe(xTensor);
              }
              const v = flowOut.flow_dir.data as Float32Array;
              for (let d = 0; d < latentDim; d += 1) {
                x[d] += v[d] * dt;
              }
              disposeSafe(flowOut.flow_dir);
            }
          } finally {
            disposeSafe(conditioning);
          }

          curData = x;
          pendingFrames.push(x);
          totalGeneratedFrames += 1;

          if (!sentFirstChunkForSentence && pendingFrames.length >= firstChunkFrames) {
            sentFirstChunkForSentence = true;
            await flushDecoderFrames(pendingFrames.splice(0, firstChunkFrames));
          } else if (sentFirstChunkForSentence && pendingFrames.length >= decodeChunkFrames) {
            await flushDecoderFrames(pendingFrames.splice(0, decodeChunkFrames));
          }
        }

        if (pendingFrames.length > 0 && !abortedReqIds.has(req.id)) {
          await flushDecoderFrames(pendingFrames.splice(0));
        }

        post({
          id: req.id,
          type: "progress",
          phase: "synthesizing",
          loaded: sIdx + 1,
          total: sentenceChunks.length,
          message: `Synthesized ${sIdx + 1}/${sentenceChunks.length}`,
          fromCache: true,
        });
      } finally {
        disposeSafe(tokenIdsTensor);
        disposeSafe(textEmbTensor);
        disposeState(lmState);
        disposeState(decState);
      }
    }
  } finally {
    cachedVoiceStateSnap = null;
    disposeSafe(emptySeq);
    disposeSafe(emptyText);
    disposeSafe(voiceEmbTensor);
    for (const [sT, tT] of stBuffers) {
      disposeSafe(sT);
      disposeSafe(tT);
    }
    abortedReqIds.delete(req.id);
    if (activeSynthReqId === req.id) {
      activeSynthReqId = null;
    }
  }

  let totalSamples = 0;
  for (let i = 0; i < allAudioChunks.length; i += 1) {
    totalSamples += allAudioChunks[i].length;
  }
  const mergedPcm = new Float32Array(totalSamples);
  let writePos = 0;
  for (let i = 0; i < allAudioChunks.length; i += 1) {
    mergedPcm.set(allAudioChunks[i], writePos);
    writePos += allAudioChunks[i].length;
  }

  if (mergedPcm.length === 0) {
    throw new Error("Pocket-TTS produced empty audio output.");
  }

  const elapsedMs = Math.max(1, Math.round(performance.now() - startedAt));
  const audioSec = Number((mergedPcm.length / meta.sampleRate).toFixed(3));

  post(
    {
      id: req.id,
      type: "synthesized",
      pcm24k: mergedPcm,
      sampleRate: meta.sampleRate,
      audioSec,
      elapsedMs,
      firstAudioMs: firstAudioMs || elapsedMs,
      totalFrames: totalGeneratedFrames,
      sentenceCount: sentenceChunks.length,
    },
    [mergedPcm.buffer],
  );
}

let queue: Promise<void> = Promise.resolve();

const isDedicatedWorkerGlobal =
  typeof self !== "undefined" &&
  typeof (self as unknown as { document?: unknown }).document === "undefined" &&
  typeof self.addEventListener === "function";

if (isDedicatedWorkerGlobal) {
  self.addEventListener("message", (event: MessageEvent<PocketWorkerRequest>) => {
    const req = event.data;
    if (!req || typeof req.id !== "number") return;

    // Handle abort synchronously outside the queue so running synthesis stops immediately.
    if (req.type === "abort") {
      if (typeof req.targetId === "number") {
        abortedReqIds.add(req.targetId);
      } else if (activeSynthReqId !== null) {
        abortedReqIds.add(activeSynthReqId);
      }
      return;
    }

    queue = queue.then(async () => {
      try {
        if (req.type === "encode-voice") {
          await handleEncodeVoice(req);
        } else if (req.type === "load-synth") {
          await handleLoadSynth(req);
        } else if (req.type === "synthesize") {
          await handleSynthesize(req);
        } else if (req.type === "unload") {
          await unloadSynthSessions();
          post({ id: req.id, type: "unloaded" });
        }
      } catch (err) {
        const message = err instanceof Error ? err.message : String(err);
        post({ id: req.id, type: "error", message });
      }
    });
  });
}

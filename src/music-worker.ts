// Dedicated Web Worker running Meta MusicGen-Small (Q4/INT8 ONNX, 452 MiB) via onnxruntime-web
// for 100% offline 32 kHz neural music generation in the browser.

import { pickCandidateError } from "./candidate-error.ts";
import { UnigramTokenizer } from "./unigram-tokenizer.ts";
import type { ImageBackend } from "./types.ts";

export interface MusicAssetRequest {
  readonly cacheName: string;
  readonly label: string;
  readonly urls: readonly string[];
  readonly expectedBytes: number;
  readonly expectedSha256: string;
}

export interface MusicOrtConfig {
  readonly mjsUrl: string;
  readonly wasmUrl: string;
  readonly isRemoteWasm: boolean;
  readonly cacheName: string;
  readonly expectedBytes: number;
  readonly expectedSha256: string;
  readonly numThreads: number;
  readonly preferWebGpu: boolean;
}

export type MusicWorkerRequest =
  | {
      readonly id: number;
      readonly type: "load";
      readonly tokenizerAsset: MusicAssetRequest;
      readonly textEncoderAsset: MusicAssetRequest;
      readonly decoderAsset: MusicAssetRequest;
      readonly encodecAsset: MusicAssetRequest;
      readonly ortConfig: MusicOrtConfig;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "generate";
      readonly prompt: string;
      readonly durationSec: number;
      readonly guidanceScale: number;
      readonly temperature: number;
      readonly topK: number;
      readonly seed: number;
    }
  | {
      readonly id: number;
      readonly type: "abort";
    }
  | {
      readonly id: number;
      readonly type: "unload";
    };

export type MusicWorkerResponse =
  | {
      readonly id: number;
      readonly type: "progress";
      readonly phase: "checking" | "downloading" | "verifying" | "initializing" | "generating" | "decoding" | "ready";
      readonly loaded: number;
      readonly total: number;
      readonly message: string;
      readonly fromCache: boolean;
      readonly backend?: ImageBackend;
    }
  | {
      readonly id: number;
      readonly type: "loaded";
      readonly backend: ImageBackend;
      readonly fromCache: boolean;
      readonly createMs: number;
    }
  | {
      readonly id: number;
      readonly type: "generated";
      readonly pcm32k: Float32Array;
      readonly sampleRate: number;
      readonly durationSec: number;
      readonly elapsedMs: number;
      readonly backend: ImageBackend;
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

const MUSIC_CACHE_NS = "weights-sol-music-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";

const NUM_LAYERS = 24;
const NUM_HEADS = 16;
const HEAD_DIM = 64;
const NUM_CODEBOOKS = 4;
const VOCAB_SIZE = 2048;
const PAD_TOKEN_ID = 2048;
const FRAME_RATE = 50;
const SAMPLE_RATE = 32_000;

type OrtModule = typeof import("onnxruntime-web/webgpu");
type OrtSession = import("onnxruntime-web/webgpu").InferenceSession;
type OrtTensor = import("onnxruntime-web/webgpu").Tensor;

let ortMod: OrtModule | null = null;
let ortConfiguredKey: string | null = null;
let ortWasmBlobUrl: string | null = null;
let tokenizer: UnigramTokenizer | null = null;
let textEncoderSession: OrtSession | null = null;
let decoderSession: OrtSession | null = null;
let encodecSession: OrtSession | null = null;
let activeBackend: ImageBackend = "wasm";
let abortRequested = false;

function post(msg: MusicWorkerResponse, transfer?: Transferable[]): void {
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
  try {
    tensor?.dispose();
  } catch {
    // ignore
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

async function openOpfsDir(): Promise<FileSystemDirectoryHandle | null> {
  if (!navigator.storage?.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(MUSIC_CACHE_NS, { create: true });
  } catch {
    return null;
  }
}

async function readCached(cacheName: string, expectedBytes: number): Promise<Uint8Array<ArrayBuffer> | null> {
  const dir = await openOpfsDir();
  if (dir) {
    try {
      const fh = await dir.getFileHandle(cacheName);
      const file = await fh.getFile();
      if (expectedBytes > 0 ? file.size === expectedBytes : file.size > 0) {
        return new Uint8Array(await file.arrayBuffer());
      }
      await dir.removeEntry(cacheName).catch(() => {});
    } catch {
      // miss
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(MUSIC_CACHE_NS);
      const match = await cache.match(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`);
      if (match) {
        const bytes = new Uint8Array(await match.arrayBuffer());
        if (expectedBytes > 0 ? bytes.byteLength === expectedBytes : bytes.byteLength > 0) {
          return bytes;
        }
      }
    } catch {
      // ignore
    }
  }
  return null;
}

async function writeCached(cacheName: string, bytes: Uint8Array<ArrayBuffer>): Promise<void> {
  const dir = await openOpfsDir();
  if (dir) {
    try {
      const fh = await dir.getFileHandle(cacheName, { create: true });
      const w = await fh.createWritable();
      try {
        await w.write(bytes);
        await w.close();
        return;
      } catch {
        await w.abort().catch(() => {});
        await dir.removeEntry(cacheName).catch(() => {});
      }
    } catch {
      // fallback
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(MUSIC_CACHE_NS);
      await cache.put(
        `${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`,
        new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }),
      );
    } catch {
      // ignore
    }
  }
}

async function fetchAsset(
  reqId: number,
  asset: MusicAssetRequest,
  strictSha256: boolean,
  offsetBytes: number,
  totalBytes: number,
): Promise<{ readonly bytes: Uint8Array<ArrayBuffer>; readonly fromCache: boolean }> {
  const cached = await readCached(asset.cacheName, asset.expectedBytes);
  if (cached) {
    post({
      id: reqId,
      type: "progress",
      phase: "downloading",
      loaded: offsetBytes + cached.byteLength,
      total: totalBytes,
      message: `Loaded ${asset.label} from cache`,
      fromCache: true,
    });
    return { bytes: cached, fromCache: true };
  }

  let lastErr: unknown = null;
  for (const url of asset.urls) {
    try {
      const res = await fetch(url, { mode: "cors", credentials: "omit" });
      if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${asset.label}`);
      const headerLen = Number(res.headers.get("content-length") || 0);
      const expected = headerLen > 0 ? headerLen : asset.expectedBytes;

      let out: Uint8Array<ArrayBuffer>;
      if (!res.body) {
        out = new Uint8Array(await res.arrayBuffer());
      } else {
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
            if (now - lastReport >= 70 || received >= expected) {
              lastReport = now;
              post({
                id: reqId,
                type: "progress",
                phase: "downloading",
                loaded: offsetBytes + received,
                total: totalBytes,
                message: `Downloading ${asset.label}...`,
                fromCache: false,
              });
            }
          }
        }
        out = new Uint8Array(new ArrayBuffer(received));
        let pos = 0;
        for (const chunk of chunks) {
          out.set(chunk, pos);
          pos += chunk.byteLength;
        }
      }

      if (strictSha256 && asset.expectedSha256) {
        post({
          id: reqId,
          type: "progress",
          phase: "verifying",
          loaded: offsetBytes + out.byteLength,
          total: totalBytes,
          message: `Verifying ${asset.label}...`,
          fromCache: false,
        });
        const actual = await computeSha256Hex(out);
        if (actual !== asset.expectedSha256.toLowerCase()) {
          throw new Error(`SHA-256 mismatch for ${asset.label}`);
        }
      }

      await writeCached(asset.cacheName, out);
      return { bytes: out, fromCache: false };
    } catch (err) {
      lastErr = pickCandidateError(lastErr, err);
    }
  }
  throw lastErr instanceof Error ? lastErr : new Error(`Failed to fetch ${asset.label}`);
}

async function ensureOrt(reqId: number, ortConfig: MusicOrtConfig, strictSha256: boolean): Promise<OrtModule> {
  const key = `${ortConfig.mjsUrl}|${ortConfig.wasmUrl}|${ortConfig.numThreads}`;
  if (ortMod && ortConfiguredKey === key) return ortMod;

  const ort = await import("onnxruntime-web/webgpu");
  let wasmUrl = ortConfig.wasmUrl;
  if (ortConfig.isRemoteWasm) {
    const cached = await readCached(ortConfig.cacheName, ortConfig.expectedBytes);
    let wasmBytes: Uint8Array<ArrayBuffer>;
    if (cached) {
      wasmBytes = cached;
    } else {
      const fetched = await fetchAsset(
        reqId,
        {
          cacheName: ortConfig.cacheName,
          label: "ONNX runtime",
          urls: [ortConfig.wasmUrl],
          expectedBytes: ortConfig.expectedBytes,
          expectedSha256: ortConfig.expectedSha256,
        },
        strictSha256,
        0,
        ortConfig.expectedBytes,
      );
      wasmBytes = fetched.bytes;
    }
    if (ortWasmBlobUrl) URL.revokeObjectURL(ortWasmBlobUrl);
    ortWasmBlobUrl = URL.createObjectURL(new Blob([wasmBytes], { type: "application/wasm" }));
    wasmUrl = ortWasmBlobUrl;
  }

  ort.env.wasm.wasmPaths = { mjs: ortConfig.mjsUrl, wasm: wasmUrl };
  ort.env.wasm.numThreads = ortConfig.numThreads;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = "error";

  ortMod = ort;
  ortConfiguredKey = key;
  return ort;
}

async function createSession(
  ort: OrtModule,
  bytes: Uint8Array<ArrayBuffer>,
  preferWebGpu: boolean,
): Promise<{ readonly session: OrtSession; readonly backend: ImageBackend }> {
  if (preferWebGpu) {
    try {
      const session = await ort.InferenceSession.create(bytes, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
        logSeverityLevel: 3,
      });
      return { session, backend: "webgpu" };
    } catch {
      // Fallback to WASM CPU cleanly.
    }
  }
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
    logSeverityLevel: 3,
  });
  return { session, backend: "wasm" };
}

async function unloadAll(): Promise<void> {
  await Promise.all([
    textEncoderSession?.release().catch(() => {}),
    decoderSession?.release().catch(() => {}),
    encodecSession?.release().catch(() => {}),
  ]);
  textEncoderSession = null;
  decoderSession = null;
  encodecSession = null;
  tokenizer = null;
}

async function handleLoad(req: Extract<MusicWorkerRequest, { readonly type: "load" }>): Promise<void> {
  if (tokenizer && textEncoderSession && decoderSession && encodecSession) {
    post({ id: req.id, type: "loaded", backend: activeBackend, fromCache: true, createMs: 0 });
    return;
  }

  const startedAt = performance.now();
  const totalBytes =
    req.tokenizerAsset.expectedBytes +
    req.textEncoderAsset.expectedBytes +
    req.decoderAsset.expectedBytes +
    req.encodecAsset.expectedBytes;

  post({
    id: req.id,
    type: "progress",
    phase: "checking",
    loaded: 0,
    total: totalBytes,
    message: "Preparing MusicGen Small...",
    fromCache: false,
  });

  const ort = await ensureOrt(req.id, req.ortConfig, req.strictSha256);

  let offset = 0;
  let allFromCache = true;
  const loadStep = async (asset: MusicAssetRequest) => {
    const res = await fetchAsset(req.id, asset, req.strictSha256, offset, totalBytes);
    offset += res.bytes.byteLength;
    if (!res.fromCache) allFromCache = false;
    return res.bytes;
  };

  const tokBytes = await loadStep(req.tokenizerAsset);
  tokenizer = new UnigramTokenizer(JSON.parse(new TextDecoder("utf-8").decode(tokBytes)));

  const textBytes = await loadStep(req.textEncoderAsset);
  const decoderBytes = await loadStep(req.decoderAsset);
  const encodecBytes = await loadStep(req.encodecAsset);

  const preferGpu = req.ortConfig.preferWebGpu && typeof navigator !== "undefined" && "gpu" in navigator;

  post({
    id: req.id,
    type: "progress",
    phase: "initializing",
    loaded: totalBytes,
    total: totalBytes,
    message: "Initializing T5 text encoder & EnCodec...",
    fromCache: allFromCache,
  });

  // Text encoder and EnCodec are INT8 graphs (run fast and rock-solid on SIMD WASM).
  textEncoderSession = (await createSession(ort, textBytes, false)).session;
  encodecSession = (await createSession(ort, encodecBytes, false)).session;

  post({
    id: req.id,
    type: "progress",
    phase: "initializing",
    loaded: totalBytes,
    total: totalBytes,
    message: `Initializing MusicGen Q4 decoder (${preferGpu ? "WebGPU" : "WASM"})...`,
    fromCache: allFromCache,
  });

  const decRes = await createSession(ort, decoderBytes, preferGpu);
  decoderSession = decRes.session;
  activeBackend = decRes.backend;

  post({
    id: req.id,
    type: "progress",
    phase: "ready",
    loaded: totalBytes,
    total: totalBytes,
    message: `MusicGen Small ready (${activeBackend === "webgpu" ? "WebGPU" : "WASM"}).`,
    fromCache: allFromCache,
    backend: activeBackend,
  });

  post({
    id: req.id,
    type: "loaded",
    backend: activeBackend,
    fromCache: allFromCache,
    createMs: Math.max(1, Math.round(performance.now() - startedAt)),
  });
}

function makePrng(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function sampleCodebookToken(
  condLogits: Float32Array,
  condOffset: number,
  uncondLogits: Float32Array | null,
  uncondOffset: number,
  guidanceScale: number,
  temperature: number,
  topK: number,
  rand: () => number,
): number {
  const k = Math.max(1, Math.min(topK, VOCAB_SIZE));
  const topIds = new Int32Array(k).fill(0);
  const topVals = new Float32Array(k).fill(-Infinity);

  for (let v = 0; v < VOCAB_SIZE; v += 1) {
    const c = condLogits[condOffset + v];
    const score =
      uncondLogits !== null
        ? uncondLogits[uncondOffset + v] + guidanceScale * (c - uncondLogits[uncondOffset + v])
        : c;
    if (score > topVals[k - 1]) {
      let pos = k - 1;
      while (pos > 0 && score > topVals[pos - 1]) {
        topVals[pos] = topVals[pos - 1];
        topIds[pos] = topIds[pos - 1];
        pos -= 1;
      }
      topVals[pos] = score;
      topIds[pos] = v;
    }
  }

  const invTemp = 1.0 / Math.max(0.05, temperature);
  const maxVal = topVals[0];
  let sum = 0;
  const probs = new Float32Array(k);
  for (let i = 0; i < k; i += 1) {
    const p = Math.exp((topVals[i] - maxVal) * invTemp);
    probs[i] = p;
    sum += p;
  }

  let r = rand() * sum;
  for (let i = 0; i < k; i += 1) {
    r -= probs[i];
    if (r <= 0) return topIds[i];
  }
  return topIds[0];
}

async function handleGenerate(req: Extract<MusicWorkerRequest, { readonly type: "generate" }>): Promise<void> {
  if (!ortMod || !tokenizer || !textEncoderSession || !decoderSession || !encodecSession) {
    throw new Error("MusicGen Small is not loaded.");
  }

  const ort = ortMod;
  abortRequested = false;
  const startedAt = performance.now();
  const rand = makePrng(req.seed);

  const clampedSec = Math.max(2, Math.min(15, Math.round(req.durationSec)));
  const targetFrames = clampedSec * FRAME_RATE;
  const totalSteps = targetFrames + (NUM_CODEBOOKS - 1);
  const useCfg = req.guidanceScale > 1.01;
  const batchSize = useCfg ? 2 : 1;

  // 1. Encode text prompt via T5 text encoder.
  const inputIds = tokenizer.encode(req.prompt);
  const encSeqLen = inputIds.length;
  const attnMask1 = new BigInt64Array(encSeqLen).fill(1n);

  const encIdsTensor = new ort.Tensor("int64", inputIds, [1, encSeqLen]);
  const encMaskTensor = new ort.Tensor("int64", attnMask1, [1, encSeqLen]);
  let encOut: Record<string, OrtTensor> | null = null;
  let condHidden: Float32Array;
  try {
    encOut = await textEncoderSession.run({
      input_ids: encIdsTensor,
      attention_mask: encMaskTensor,
    });
    const raw = (encOut.last_hidden_state ?? Object.values(encOut)[0]).data as Float32Array;
    condHidden = new Float32Array(raw);
  } finally {
    disposeSafe(encIdsTensor);
    disposeSafe(encMaskTensor);
    if (encOut) {
      for (const t of Object.values(encOut)) disposeSafe(t);
    }
  }

  const hiddenDim = Math.floor(condHidden.length / encSeqLen);
  const encHiddenBatch = new Float32Array(batchSize * condHidden.length);
  encHiddenBatch.set(condHidden, 0); // row 1 stays all zeros for unconditional CFG!

  const encMaskBatch = new BigInt64Array(batchSize * encSeqLen);
  encMaskBatch.fill(1n, 0, encSeqLen); // row 1 stays 0n for unconditional CFG!

  const encoderHiddenTensor = new ort.Tensor("float32", encHiddenBatch, [batchSize, encSeqLen, hiddenDim]);
  const encoderMaskTensor = new ort.Tensor("int64", encMaskBatch, [batchSize, encSeqLen]);

  // 2. Initialize KV cache (24 layers: decoder + encoder keys & values).
  const decoderPast: Record<string, OrtTensor> = {};
  const encoderPast: Record<string, OrtTensor> = {};
  for (let l = 0; l < NUM_LAYERS; l += 1) {
    decoderPast[`past_key_values.${l}.decoder.key`] = new ort.Tensor(
      "float32",
      new Float32Array(0),
      [batchSize, NUM_HEADS, 0, HEAD_DIM],
    );
    decoderPast[`past_key_values.${l}.decoder.value`] = new ort.Tensor(
      "float32",
      new Float32Array(0),
      [batchSize, NUM_HEADS, 0, HEAD_DIM],
    );
    encoderPast[`past_key_values.${l}.encoder.key`] = new ort.Tensor(
      "float32",
      new Float32Array(0),
      [batchSize, NUM_HEADS, 0, HEAD_DIM],
    );
    encoderPast[`past_key_values.${l}.encoder.value`] = new ort.Tensor(
      "float32",
      new Float32Array(0),
      [batchSize, NUM_HEADS, 0, HEAD_DIM],
    );
  }

  // Delayed codebook matrix: delayed[k][step]
  const delayed: Int32Array[] = Array.from({ length: NUM_CODEBOOKS }, () =>
    new Int32Array(totalSteps).fill(PAD_TOKEN_ID),
  );
  const curIds = new BigInt64Array(batchSize * NUM_CODEBOOKS).fill(BigInt(PAD_TOKEN_ID));

  let generatedSteps = 0;

  try {
    for (let step = 0; step < totalSteps; step += 1) {
      if (abortRequested) break;

      const stepIdsTensor = new ort.Tensor("int64", curIds.slice(), [batchSize * NUM_CODEBOOKS, 1]);
      const useCacheTensor = new ort.Tensor("bool", [step > 0], [1]);

      const feeds: Record<string, OrtTensor> = {
        input_ids: stepIdsTensor,
        encoder_hidden_states: encoderHiddenTensor,
        encoder_attention_mask: encoderMaskTensor,
        use_cache_branch: useCacheTensor,
        ...decoderPast,
        ...encoderPast,
      };

      let out: Record<string, OrtTensor>;
      try {
        out = await decoderSession.run(feeds);
      } finally {
        disposeSafe(stepIdsTensor);
        disposeSafe(useCacheTensor);
      }

      const logitsTensor = out.logits;
      const logitsData = logitsTensor.data as Float32Array;

      for (let k = 0; k < NUM_CODEBOOKS; k += 1) {
        let token = PAD_TOKEN_ID;
        if (step >= k) {
          token = sampleCodebookToken(
            logitsData,
            k * VOCAB_SIZE,
            useCfg ? logitsData : null,
            (NUM_CODEBOOKS + k) * VOCAB_SIZE,
            req.guidanceScale,
            req.temperature,
            req.topK,
            rand,
          );
        }
        delayed[k][step] = token;
        curIds[k] = BigInt(token);
        if (useCfg) {
          curIds[NUM_CODEBOOKS + k] = BigInt(token);
        }
      }
      disposeSafe(logitsTensor);

      for (let l = 0; l < NUM_LAYERS; l += 1) {
        disposeSafe(decoderPast[`past_key_values.${l}.decoder.key`]);
        disposeSafe(decoderPast[`past_key_values.${l}.decoder.value`]);
        decoderPast[`past_key_values.${l}.decoder.key`] = out[`present.${l}.decoder.key`];
        decoderPast[`past_key_values.${l}.decoder.value`] = out[`present.${l}.decoder.value`];

        if (step === 0) {
          disposeSafe(encoderPast[`past_key_values.${l}.encoder.key`]);
          disposeSafe(encoderPast[`past_key_values.${l}.encoder.value`]);
          encoderPast[`past_key_values.${l}.encoder.key`] = out[`present.${l}.encoder.key`];
          encoderPast[`past_key_values.${l}.encoder.value`] = out[`present.${l}.encoder.value`];
        } else {
          disposeSafe(out[`present.${l}.encoder.key`]);
          disposeSafe(out[`present.${l}.encoder.value`]);
        }
      }

      generatedSteps = step + 1;
      if (step === 0 || step % 5 === 0 || step === totalSteps - 1) {
        post({
          id: req.id,
          type: "progress",
          phase: "generating",
          loaded: generatedSteps,
          total: totalSteps,
          message: `Composing audio tokens (${generatedSteps}/${totalSteps})...`,
          fromCache: true,
          backend: activeBackend,
        });
      }
    }
  } finally {
    disposeSafe(encoderHiddenTensor);
    disposeSafe(encoderMaskTensor);
    for (const t of Object.values(decoderPast)) disposeSafe(t);
    for (const t of Object.values(encoderPast)) disposeSafe(t);
  }

  if (abortRequested) {
    throw new DOMException("Aborted", "AbortError");
  }

  // 3. Remove codebook delay and decode audio via EnCodec 32 kHz.
  const validFrames = Math.max(1, generatedSteps - (NUM_CODEBOOKS - 1));
  const audioCodes = new BigInt64Array(NUM_CODEBOOKS * validFrames);
  for (let k = 0; k < NUM_CODEBOOKS; k += 1) {
    for (let f = 0; f < validFrames; f += 1) {
      const tok = delayed[k][f + k];
      audioCodes[k * validFrames + f] = BigInt(tok >= 0 && tok < VOCAB_SIZE ? tok : 0);
    }
  }

  post({
    id: req.id,
    type: "progress",
    phase: "decoding",
    loaded: totalSteps,
    total: totalSteps,
    message: "Decoding 32 kHz audio waveform...",
    fromCache: true,
    backend: activeBackend,
  });

  const codesTensor = new ort.Tensor("int64", audioCodes, [1, 1, NUM_CODEBOOKS, validFrames]);
  let decodeOut: Record<string, OrtTensor> | null = null;
  let pcm32k: Float32Array;
  try {
    decodeOut = await encodecSession.run({ audio_codes: codesTensor });
    const rawPcm = (decodeOut.audio_values ?? Object.values(decodeOut)[0]).data as Float32Array;
    pcm32k = new Float32Array(rawPcm);
  } finally {
    disposeSafe(codesTensor);
    if (decodeOut) {
      for (const t of Object.values(decodeOut)) disposeSafe(t);
    }
  }

  const elapsedMs = Math.max(1, Math.round(performance.now() - startedAt));
  post(
    {
      id: req.id,
      type: "generated",
      pcm32k,
      sampleRate: SAMPLE_RATE,
      durationSec: pcm32k.length / SAMPLE_RATE,
      elapsedMs,
      backend: activeBackend,
    },
    [pcm32k.buffer],
  );
}

self.addEventListener("message", (event: MessageEvent<MusicWorkerRequest>) => {
  const req = event.data;
  if (req.type === "abort") {
    abortRequested = true;
    return;
  }

  void (async () => {
    try {
      if (req.type === "load") {
        await handleLoad(req);
      } else if (req.type === "generate") {
        await handleGenerate(req);
      } else if (req.type === "unload") {
        await unloadAll();
        post({ id: req.id, type: "unloaded" });
      }
    } catch (error) {
      post({
        id: req.id,
        type: "error",
        message: error instanceof Error ? error.message : String(error),
      });
    }
  })();
});

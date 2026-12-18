// Dedicated Web Worker running Kokoro-82M Q8, KittenTTS Nano 0.8 INT8, and Moonshine-Tiny INT8
// via onnxruntime-web/wasm using weights.sol's on-chain WASM binaries, OPFS/CacheStorage caching,
// HTTP Range/streaming progress, and optional strict SHA-256 verification.

import { pickCandidateError } from "./candidate-error.ts";
import type { VoiceTtsModelId } from "./types.ts";

export interface VoiceAssetRequest {
  readonly cacheName: string;
  readonly label: string;
  readonly urls: readonly string[];
  readonly expectedBytes: number;
  readonly expectedSha256: string;
}

export interface OrtWasmInitConfig {
  readonly mjsUrl: string;
  readonly wasmUrl: string;
  readonly isRemoteWasm: boolean;
  readonly cacheName: string;
  readonly expectedBytes: number;
  readonly expectedSha256: string;
  readonly numThreads: number;
}

export type VoiceWorkerRequest =
  | {
      readonly id: number;
      readonly type: "load_tts";
      readonly modelId: VoiceTtsModelId;
      readonly modelAsset: VoiceAssetRequest;
      readonly ortConfig: OrtWasmInitConfig;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "synthesize";
      readonly modelId: VoiceTtsModelId;
      readonly voiceId: string;
      readonly voiceAsset: VoiceAssetRequest;
      readonly tokenIds: BigInt64Array;
      readonly styleIndex: number;
      readonly speed: number;
      readonly trimTailSamples: number;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "load_stt";
      readonly encoderAsset: VoiceAssetRequest;
      readonly decoderAsset: VoiceAssetRequest;
      readonly vocabAsset: VoiceAssetRequest;
      readonly ortConfig: OrtWasmInitConfig;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "transcribe";
      readonly pcm16k: Float32Array;
      readonly numLayers: number;
      readonly numHeads: number;
      readonly headDim: number;
      readonly bosTokenId: number;
      readonly eosTokenId: number;
    }
  | {
      readonly id: number;
      readonly type: "unload_tts";
    }
  | {
      readonly id: number;
      readonly type: "unload_stt";
    };

export type VoiceWorkerResponse =
  | {
      readonly id: number;
      readonly type: "progress";
      readonly phase: "checking" | "downloading" | "verifying" | "initializing" | "ready";
      readonly loaded: number;
      readonly total: number;
      readonly message: string;
      readonly fromCache: boolean;
    }
  | {
      readonly id: number;
      readonly type: "loaded_tts";
      readonly modelId: VoiceTtsModelId;
      readonly createMs: number;
      readonly fromCache: boolean;
      readonly threads: number;
    }
  | {
      readonly id: number;
      readonly type: "synthesized";
      readonly pcm24k: Float32Array;
      readonly sampleRate: number;
      readonly elapsedMs: number;
      readonly audioSec: number;
    }
  | {
      readonly id: number;
      readonly type: "loaded_stt";
      readonly createMs: number;
      readonly fromCache: boolean;
      readonly threads: number;
    }
  | {
      readonly id: number;
      readonly type: "transcribed";
      readonly text: string;
      readonly encodeMs: number;
      readonly decodeMs: number;
      readonly totalMs: number;
      readonly tokenCount: number;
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

const VOICE_CACHE_NAMESPACE = "weights-sol-voice-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";

type OrtWasmModule = typeof import("onnxruntime-web/wasm");
type OrtSession = import("onnxruntime-web/wasm").InferenceSession;

let ortMod: OrtWasmModule | null = null;
let ortConfiguredKey: string | null = null;
let ortWasmBlobUrl: string | null = null;
let activeThreads = 1;

let ttsModelId: VoiceTtsModelId | null = null;
let ttsSession: OrtSession | null = null;
const voiceEmbeddingCache = new Map<string, Float32Array>();

let sttEncoderSession: OrtSession | null = null;
let sttDecoderSession: OrtSession | null = null;
let sttVocab: readonly string[] | null = null;

function post(msg: VoiceWorkerResponse, transfer?: Transferable[]): void {
  const workerSelf = self as unknown as {
    postMessage(message: unknown, transfer?: Transferable[]): void;
  };
  if (transfer && transfer.length > 0) {
    workerSelf.postMessage(msg, transfer);
  } else {
    workerSelf.postMessage(msg);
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

async function openVoiceOpfsDir(): Promise<FileSystemDirectoryHandle | null> {
  if (!navigator.storage?.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(VOICE_CACHE_NAMESPACE, { create: true });
  } catch {
    return null;
  }
}

async function readCachedBytes(
  cacheName: string,
  expectedBytes: number,
): Promise<Uint8Array<ArrayBuffer> | null> {
  const opfsDir = await openVoiceOpfsDir();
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
      const cache = await caches.open(VOICE_CACHE_NAMESPACE);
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
  const opfsDir = await openVoiceOpfsDir();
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
      const cache = await caches.open(VOICE_CACHE_NAMESPACE);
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
  throw lastError instanceof Error ? lastError : new Error("Failed to download voice asset.");
}

async function fetchOrLoadAsset(
  reqId: number,
  asset: VoiceAssetRequest,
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
  ortConfig: OrtWasmInitConfig,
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
  mod.env.wasm.proxy = false;
  mod.env.wasm.wasmPaths = {
    mjs: ortConfig.mjsUrl,
    wasm: wasmUrlForOrt,
  };
  ortMod = mod;
  ortConfiguredKey = key;
  return mod;
}

async function handleLoadTts(req: Extract<VoiceWorkerRequest, { type: "load_tts" }>): Promise<void> {
  if (ttsSession && ttsModelId === req.modelId) {
    post({
      id: req.id,
      type: "loaded_tts",
      modelId: req.modelId,
      createMs: 0,
      fromCache: true,
      threads: activeThreads,
    });
    return;
  }

  if (ttsSession) {
    await ttsSession.release().catch(() => {});
    ttsSession = null;
    ttsModelId = null;
  }

  post({
    id: req.id,
    type: "progress",
    phase: "checking",
    loaded: 0,
    total: req.modelAsset.expectedBytes,
    message: `Checking local cache for ${req.modelAsset.label}...`,
    fromCache: false,
  });

  const ort = await ensureOrtWasm(req.id, req.ortConfig, req.strictSha256);
  const { bytes, fromCache } = await fetchOrLoadAsset(
    req.id,
    req.modelAsset,
    req.strictSha256,
    0,
    req.modelAsset.expectedBytes,
  );

  post({
    id: req.id,
    type: "progress",
    phase: "initializing",
    loaded: bytes.byteLength,
    total: bytes.byteLength,
    message: `Initializing ${req.modelAsset.label} (${activeThreads}T WASM)...`,
    fromCache,
  });

  const t0 = performance.now();
  const session = await ort.InferenceSession.create(bytes, {
    executionProviders: ["wasm"],
  });
  const createMs = Math.round(performance.now() - t0);
  ttsSession = session;
  ttsModelId = req.modelId;

  post({
    id: req.id,
    type: "progress",
    phase: "ready",
    loaded: bytes.byteLength,
    total: bytes.byteLength,
    message: `${req.modelAsset.label} ready`,
    fromCache,
  });

  post({
    id: req.id,
    type: "loaded_tts",
    modelId: req.modelId,
    createMs,
    fromCache,
    threads: activeThreads,
  });
}

async function handleSynthesize(
  req: Extract<VoiceWorkerRequest, { type: "synthesize" }>,
): Promise<void> {
  if (!ttsSession || !ortMod || ttsModelId !== req.modelId) {
    throw new Error(`TTS model ${req.modelId} is not loaded.`);
  }

  const cacheKey = `${req.modelId}:${req.voiceId}`;
  let styleTable = voiceEmbeddingCache.get(cacheKey);
  if (!styleTable) {
    const { bytes } = await fetchOrLoadAsset(
      req.id,
      req.voiceAsset,
      req.strictSha256,
      0,
      req.voiceAsset.expectedBytes,
      true,
    );
    styleTable = new Float32Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 4));
    voiceEmbeddingCache.set(cacheKey, styleTable);
  }

  const maxRows = Math.max(1, Math.floor(styleTable.length / 256));
  const row = Math.min(Math.max(0, req.styleIndex), maxRows - 1);
  const styleVec = Float32Array.from(styleTable.subarray(row * 256, (row + 1) * 256));

  const feeds = {
    input_ids: new ortMod.Tensor("int64", req.tokenIds, [1, req.tokenIds.length]),
    style: new ortMod.Tensor("float32", styleVec, [1, 256]),
    speed: new ortMod.Tensor("float32", Float32Array.from([req.speed]), [1]),
  };

  const t0 = performance.now();
  const out = await ttsSession.run(feeds);
  const elapsedMs = Math.round(performance.now() - t0);

  const rawOut = out[ttsSession.outputNames[0]];
  const rawAudio = rawOut.data as Float32Array;
  const trim =
    req.trimTailSamples > 0 && rawAudio.length > req.trimTailSamples + 2400
      ? req.trimTailSamples
      : 0;
  const trimmedLen = rawAudio.length - trim;
  const pcm = new Float32Array(trimmedLen);
  let hasFinite = false;
  for (let i = 0; i < trimmedLen; i += 1) {
    const v = rawAudio[i];
    if (Number.isFinite(v)) {
      pcm[i] = Math.max(-1, Math.min(1, v));
      if (v !== 0) hasFinite = true;
    } else {
      pcm[i] = 0;
    }
  }
  if (!hasFinite && trimmedLen > 0) {
    throw new Error("Voice synthesis produced silent or invalid audio output.");
  }

  const sampleRate = 24_000;
  post(
    {
      id: req.id,
      type: "synthesized",
      pcm24k: pcm,
      sampleRate,
      elapsedMs,
      audioSec: Number((pcm.length / sampleRate).toFixed(3)),
    },
    [pcm.buffer],
  );
}

async function handleLoadStt(req: Extract<VoiceWorkerRequest, { type: "load_stt" }>): Promise<void> {
  if (sttEncoderSession && sttDecoderSession && sttVocab) {
    post({
      id: req.id,
      type: "loaded_stt",
      createMs: 0,
      fromCache: true,
      threads: activeThreads,
    });
    return;
  }

  const grandTotal =
    req.encoderAsset.expectedBytes + req.decoderAsset.expectedBytes + req.vocabAsset.expectedBytes;

  post({
    id: req.id,
    type: "progress",
    phase: "checking",
    loaded: 0,
    total: grandTotal,
    message: "Checking local cache for Moonshine-Tiny STT...",
    fromCache: false,
  });

  const ort = await ensureOrtWasm(req.id, req.ortConfig, req.strictSha256);

  const encRes = await fetchOrLoadAsset(
    req.id,
    req.encoderAsset,
    req.strictSha256,
    0,
    grandTotal,
  );
  const decRes = await fetchOrLoadAsset(
    req.id,
    req.decoderAsset,
    req.strictSha256,
    encRes.bytes.byteLength,
    grandTotal,
  );
  const vocRes = await fetchOrLoadAsset(
    req.id,
    req.vocabAsset,
    req.strictSha256,
    encRes.bytes.byteLength + decRes.bytes.byteLength,
    grandTotal,
  );

  const fromCache = encRes.fromCache && decRes.fromCache && vocRes.fromCache;

  post({
    id: req.id,
    type: "progress",
    phase: "initializing",
    loaded: grandTotal,
    total: grandTotal,
    message: `Initializing Moonshine-Tiny STT (${activeThreads}T WASM)...`,
    fromCache,
  });

  const t0 = performance.now();
  const [encSess, decSess] = await Promise.all([
    ort.InferenceSession.create(encRes.bytes, { executionProviders: ["wasm"] }),
    ort.InferenceSession.create(decRes.bytes, { executionProviders: ["wasm"] }),
  ]);
  const vocabArr = JSON.parse(new TextDecoder().decode(vocRes.bytes)) as string[];
  const createMs = Math.round(performance.now() - t0);

  sttEncoderSession = encSess;
  sttDecoderSession = decSess;
  sttVocab = vocabArr;

  post({
    id: req.id,
    type: "progress",
    phase: "ready",
    loaded: grandTotal,
    total: grandTotal,
    message: "Moonshine-Tiny STT ready",
    fromCache,
  });

  post({
    id: req.id,
    type: "loaded_stt",
    createMs,
    fromCache,
    threads: activeThreads,
  });
}

async function handleTranscribe(
  req: Extract<VoiceWorkerRequest, { type: "transcribe" }>,
): Promise<void> {
  if (!sttEncoderSession || !sttDecoderSession || !sttVocab || !ortMod) {
    throw new Error("Moonshine-Tiny STT is not loaded.");
  }

  const pcm = req.pcm16k;
  if (pcm.length < 1_600) {
    post({
      id: req.id,
      type: "transcribed",
      text: "",
      encodeMs: 0,
      decodeMs: 0,
      totalMs: 0,
      tokenCount: 0,
    });
    return;
  }

  const e0 = performance.now();
  const encOut = await sttEncoderSession.run({
    input_values: new ortMod.Tensor("float32", pcm, [1, pcm.length]),
  });
  const hidden = encOut[sttEncoderSession.outputNames[0]];
  const encodeMs = Math.round(performance.now() - e0);

  const past: Record<string, import("onnxruntime-web/wasm").Tensor> = {};
  for (let l = 0; l < req.numLayers; l += 1) {
    past[`past_key_values.${l}.decoder.key`] = new ortMod.Tensor(
      "float32",
      new Float32Array(0),
      [1, req.numHeads, 0, req.headDim],
    );
    past[`past_key_values.${l}.decoder.value`] = new ortMod.Tensor(
      "float32",
      new Float32Array(0),
      [1, req.numHeads, 0, req.headDim],
    );
    past[`past_key_values.${l}.encoder.key`] = new ortMod.Tensor(
      "float32",
      new Float32Array(0),
      [1, req.numHeads, 0, req.headDim],
    );
    past[`past_key_values.${l}.encoder.value`] = new ortMod.Tensor(
      "float32",
      new Float32Array(0),
      [1, req.numHeads, 0, req.headDim],
    );
  }

  const maxTokens = Math.min(192, Math.max(24, Math.ceil((pcm.length / 16_000) * 6.5) + 10));
  let nextTok = req.bosTokenId;
  const tokens: number[] = [];

  const d0 = performance.now();
  for (let step = 0; step < maxTokens; step += 1) {
    const out = await sttDecoderSession.run({
      input_ids: new ortMod.Tensor("int64", BigInt64Array.from([BigInt(nextTok)]), [1, 1]),
      encoder_hidden_states: hidden,
      use_cache_branch: new ortMod.Tensor("bool", [step > 0], [1]),
      ...past,
    });
    const logits = out.logits.data as Float32Array;
    const vocabSize = out.logits.dims[out.logits.dims.length - 1];
    const offset = logits.length - vocabSize;
    let bestId = 0;
    let bestVal = -Infinity;
    for (let v = 0; v < vocabSize; v += 1) {
      const val = logits[offset + v];
      if (val > bestVal) {
        bestVal = val;
        bestId = v;
      }
    }
    if (bestId === req.eosTokenId) break;
    tokens.push(bestId);
    nextTok = bestId;

    for (let l = 0; l < req.numLayers; l += 1) {
      past[`past_key_values.${l}.decoder.key`] = out[`present.${l}.decoder.key`];
      past[`past_key_values.${l}.decoder.value`] = out[`present.${l}.decoder.value`];
      if (step === 0) {
        past[`past_key_values.${l}.encoder.key`] = out[`present.${l}.encoder.key`];
        past[`past_key_values.${l}.encoder.value`] = out[`present.${l}.encoder.value`];
      }
    }
  }
  const decodeMs = Math.round(performance.now() - d0);

  const text = tokens
    .map((id) => sttVocab?.[id] ?? "")
    .join("")
    .replace(/\u2581/g, " ")
    .replace(/\s+/g, " ")
    .trim();

  post({
    id: req.id,
    type: "transcribed",
    text,
    encodeMs,
    decodeMs,
    totalMs: encodeMs + decodeMs,
    tokenCount: tokens.length,
  });
}

let queue: Promise<void> = Promise.resolve();

self.addEventListener("message", (event: MessageEvent<VoiceWorkerRequest>) => {
  const req = event.data;
  if (!req || typeof req.id !== "number") return;

  queue = queue.then(async () => {
    try {
      if (req.type === "load_tts") {
        await handleLoadTts(req);
      } else if (req.type === "synthesize") {
        await handleSynthesize(req);
      } else if (req.type === "load_stt") {
        await handleLoadStt(req);
      } else if (req.type === "transcribe") {
        await handleTranscribe(req);
      } else if (req.type === "unload_tts") {
        if (ttsSession) {
          await ttsSession.release().catch(() => {});
          ttsSession = null;
          ttsModelId = null;
        }
        post({ id: req.id, type: "unloaded" });
      } else if (req.type === "unload_stt") {
        if (sttEncoderSession) {
          await sttEncoderSession.release().catch(() => {});
          sttEncoderSession = null;
        }
        if (sttDecoderSession) {
          await sttDecoderSession.release().catch(() => {});
          sttDecoderSession = null;
        }
        sttVocab = null;
        post({ id: req.id, type: "unloaded" });
      }
    } catch (error) {
      post({
        id: req.id,
        type: "error",
        message: error instanceof Error ? error.message : String(error),
      });
    }
  });
});

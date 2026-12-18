// Dedicated Web Worker running LiquidAI LFM2-VL-450M (Q4 ONNX, 352 MiB) via onnxruntime-web
// with automatic WebGPU -> WASM fallback, OPFS/CacheStorage caching, and streaming generation.

import { ByteLevelBpeTokenizer, patchifyLfm2Rgba } from "./bpe-tokenizer.ts";
import { pickCandidateError } from "./candidate-error.ts";
import type { ImageBackend } from "./types.ts";

export interface VisionAssetRequest {
  readonly cacheName: string;
  readonly externalPath?: string;
  readonly label: string;
  readonly urls: readonly string[];
  readonly expectedBytes: number;
  readonly expectedSha256: string;
}

export interface VisionOrtConfig {
  readonly mjsUrl: string;
  readonly wasmUrl: string;
  readonly isRemoteWasm: boolean;
  readonly cacheName: string;
  readonly expectedBytes: number;
  readonly expectedSha256: string;
  readonly numThreads: number;
  readonly preferWebGpu: boolean;
}

export type VisionWorkerRequest =
  | {
      readonly id: number;
      readonly type: "load";
      readonly tokenizerAsset: VisionAssetRequest;
      readonly visionGraph: VisionAssetRequest;
      readonly visionData: VisionAssetRequest;
      readonly embedGraph: VisionAssetRequest;
      readonly embedData: VisionAssetRequest;
      readonly decoderGraph: VisionAssetRequest;
      readonly decoderData: VisionAssetRequest;
      readonly ortConfig: VisionOrtConfig;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "generate";
      readonly rgba: Uint8ClampedArray;
      readonly width: number;
      readonly height: number;
      readonly prompt: string;
      readonly systemPrompt: string;
      readonly maxNewTokens: number;
      readonly temperature: number;
    }
  | {
      readonly id: number;
      readonly type: "abort";
    }
  | {
      readonly id: number;
      readonly type: "unload";
    };

export type VisionWorkerResponse =
  | {
      readonly id: number;
      readonly type: "progress";
      readonly phase: "checking" | "downloading" | "verifying" | "initializing" | "ready";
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
      readonly type: "token";
      readonly text: string;
      readonly tokenCount: number;
      readonly liveTokPerSec: number;
    }
  | {
      readonly id: number;
      readonly type: "done";
      readonly text: string;
      readonly tokenCount: number;
      readonly tokensPerSecond: number;
      readonly visionMs: number;
      readonly elapsedMs: number;
      readonly aborted: boolean;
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

const VISION_CACHE_NS = "weights-sol-vision-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";

// LFM2-VL-450M layer layout (16 layers: 10 conv + 6 full attention).
const CONV_LAYERS = [0, 1, 3, 4, 6, 7, 9, 11, 13, 15] as const;
const ATTN_LAYERS = [2, 5, 8, 10, 12, 14] as const;
const HIDDEN_SIZE = 1024;
const CONV_KERNEL = 3;
const NUM_KV_HEADS = 8;
const HEAD_DIM = 64;
const IMAGE_TOKEN_ID = 396;
const IMAGE_START_ID = 498;
const IMAGE_END_ID = 499;
const BOS_TOKEN_ID = 1;
const EOS_TOKEN_ID = 7; // <|im_end|>
const ENDOFTEXT_ID = 2;

type OrtModule = typeof import("onnxruntime-web/webgpu");
type OrtSession = import("onnxruntime-web/webgpu").InferenceSession;
type OrtTensor = import("onnxruntime-web/webgpu").Tensor;

let ortMod: OrtModule | null = null;
let ortConfiguredKey: string | null = null;
let ortWasmBlobUrl: string | null = null;
let tokenizer: ByteLevelBpeTokenizer | null = null;
let visionSession: OrtSession | null = null;
let embedSession: OrtSession | null = null;
let decoderSession: OrtSession | null = null;
let activeBackend: ImageBackend = "wasm";
let abortRequested = false;

function post(msg: VisionWorkerResponse): void {
  (self as unknown as { postMessage(message: unknown): void }).postMessage(msg);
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
    return await root.getDirectoryHandle(VISION_CACHE_NS, { create: true });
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
      const cache = await caches.open(VISION_CACHE_NS);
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
      const cache = await caches.open(VISION_CACHE_NS);
      await cache.put(
        `${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`,
        new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }),
      );
    } catch {
      // ignore quota
    }
  }
}

async function fetchAsset(
  reqId: number,
  asset: VisionAssetRequest,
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

async function ensureOrt(reqId: number, ortConfig: VisionOrtConfig, strictSha256: boolean): Promise<OrtModule> {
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

async function createSessionWithFallback(
  ort: OrtModule,
  graphBytes: Uint8Array<ArrayBuffer>,
  externalData: readonly { readonly path: string; readonly data: Uint8Array<ArrayBuffer> }[],
  preferWebGpu: boolean,
): Promise<{ readonly session: OrtSession; readonly backend: ImageBackend }> {
  const baseOpts = {
    externalData: externalData.map((item) => ({ path: item.path, data: item.data })),
    graphOptimizationLevel: "all" as const,
    logSeverityLevel: 3 as const,
  };

  if (preferWebGpu) {
    try {
      const session = await ort.InferenceSession.create(graphBytes, {
        ...baseOpts,
        executionProviders: ["webgpu"],
      });
      return { session, backend: "webgpu" };
    } catch {
      // Fall back cleanly to WASM CPU if WebGPU rejects an op or device is unavailable.
    }
  }

  const session = await ort.InferenceSession.create(graphBytes, {
    ...baseOpts,
    executionProviders: ["wasm"],
  });
  return { session, backend: "wasm" };
}

async function unloadAll(): Promise<void> {
  await Promise.all([
    visionSession?.release().catch(() => {}),
    embedSession?.release().catch(() => {}),
    decoderSession?.release().catch(() => {}),
  ]);
  visionSession = null;
  embedSession = null;
  decoderSession = null;
  tokenizer = null;
}

async function handleLoad(req: Extract<VisionWorkerRequest, { readonly type: "load" }>): Promise<void> {
  if (visionSession && embedSession && decoderSession && tokenizer) {
    post({
      id: req.id,
      type: "loaded",
      backend: activeBackend,
      fromCache: true,
      createMs: 0,
    });
    return;
  }

  const startedAt = performance.now();
  const totalBytes =
    req.tokenizerAsset.expectedBytes +
    req.visionGraph.expectedBytes +
    req.visionData.expectedBytes +
    req.embedGraph.expectedBytes +
    req.embedData.expectedBytes +
    req.decoderGraph.expectedBytes +
    req.decoderData.expectedBytes;

  post({
    id: req.id,
    type: "progress",
    phase: "checking",
    loaded: 0,
    total: totalBytes,
    message: "Preparing LFM2-VL 450M Vision...",
    fromCache: false,
  });

  const ort = await ensureOrt(req.id, req.ortConfig, req.strictSha256);

  let offset = 0;
  let allFromCache = true;
  const loadStep = async (asset: VisionAssetRequest) => {
    const res = await fetchAsset(req.id, asset, req.strictSha256, offset, totalBytes);
    offset += res.bytes.byteLength;
    if (!res.fromCache) allFromCache = false;
    return res.bytes;
  };

  const tokBytes = await loadStep(req.tokenizerAsset);
  tokenizer = new ByteLevelBpeTokenizer(JSON.parse(new TextDecoder("utf-8").decode(tokBytes)));

  const visionGraphBytes = await loadStep(req.visionGraph);
  const visionDataBytes = await loadStep(req.visionData);
  const embedGraphBytes = await loadStep(req.embedGraph);
  const embedDataBytes = await loadStep(req.embedData);
  const decoderGraphBytes = await loadStep(req.decoderGraph);
  const decoderDataBytes = await loadStep(req.decoderData);

  const preferGpu = req.ortConfig.preferWebGpu && typeof navigator !== "undefined" && "gpu" in navigator;

  post({
    id: req.id,
    type: "progress",
    phase: "initializing",
    loaded: totalBytes,
    total: totalBytes,
    message: `Initializing vision encoder (${preferGpu ? "WebGPU" : "WASM"})...`,
    fromCache: allFromCache,
  });

  const visRes = await createSessionWithFallback(
    ort,
    visionGraphBytes,
    [{ path: req.visionData.externalPath || "vision_encoder_q4.onnx_data", data: visionDataBytes }],
    preferGpu,
  );
  visionSession = visRes.session;

  // Cast + Gather FP16 embeddings run cleanly on both WebGPU and WASM.
  const embRes = await createSessionWithFallback(
    ort,
    embedGraphBytes,
    [{ path: req.embedData.externalPath || "embed_tokens_fp16.onnx_data", data: embedDataBytes }],
    false,
  );
  embedSession = embRes.session;

  post({
    id: req.id,
    type: "progress",
    phase: "initializing",
    loaded: totalBytes,
    total: totalBytes,
    message: `Initializing LFM2-VL decoder (${preferGpu ? "WebGPU" : "WASM"})...`,
    fromCache: allFromCache,
  });

  const decRes = await createSessionWithFallback(
    ort,
    decoderGraphBytes,
    [{ path: req.decoderData.externalPath || "decoder_model_merged_q4.onnx_data", data: decoderDataBytes }],
    preferGpu,
  );
  decoderSession = decRes.session;
  activeBackend = decRes.backend === "webgpu" || visRes.backend === "webgpu" ? "webgpu" : "wasm";

  post({
    id: req.id,
    type: "progress",
    phase: "ready",
    loaded: totalBytes,
    total: totalBytes,
    message: `LFM2-VL 450M ready (${activeBackend === "webgpu" ? "WebGPU" : "WASM"}).`,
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

function sampleFromLogits(
  logits: Float32Array,
  offset: number,
  vocabSize: number,
  temperature: number,
  recentTokens: readonly number[],
  repetitionPenalty = 1.08,
): number {
  if (temperature <= 0.05) {
    let bestId = 0;
    let bestVal = -Infinity;
    for (let i = 0; i < vocabSize; i += 1) {
      let val = logits[offset + i];
      if (repetitionPenalty > 1 && recentTokens.includes(i)) {
        val = val > 0 ? val / repetitionPenalty : val * repetitionPenalty;
      }
      if (val > bestVal) {
        bestVal = val;
        bestId = i;
      }
    }
    return bestId;
  }

  // Top-k (k=32) temperature sampling for natural, non-repetitive vision responses.
  const k = 32;
  const topIds = new Int32Array(k).fill(-1);
  const topVals = new Float32Array(k).fill(-Infinity);
  const recentSet = new Set(recentTokens);

  for (let i = 0; i < vocabSize; i += 1) {
    let val = logits[offset + i];
    if (repetitionPenalty > 1 && recentSet.has(i)) {
      val = val > 0 ? val / repetitionPenalty : val * repetitionPenalty;
    }
    if (val > topVals[k - 1]) {
      let pos = k - 1;
      while (pos > 0 && val > topVals[pos - 1]) {
        topVals[pos] = topVals[pos - 1];
        topIds[pos] = topIds[pos - 1];
        pos -= 1;
      }
      topVals[pos] = val;
      topIds[pos] = i;
    }
  }

  const maxLogit = topVals[0];
  let sumExp = 0;
  const probs = new Float32Array(k);
  for (let i = 0; i < k; i += 1) {
    if (topIds[i] < 0) break;
    const p = Math.exp((topVals[i] - maxLogit) / temperature);
    probs[i] = p;
    sumExp += p;
  }

  let r = Math.random() * sumExp;
  for (let i = 0; i < k; i += 1) {
    if (topIds[i] < 0) break;
    r -= probs[i];
    if (r <= 0) return topIds[i];
  }
  return topIds[0] >= 0 ? topIds[0] : EOS_TOKEN_ID;
}

async function handleGenerate(req: Extract<VisionWorkerRequest, { readonly type: "generate" }>): Promise<void> {
  if (!ortMod || !tokenizer || !visionSession || !embedSession || !decoderSession) {
    throw new Error("Vision model is not loaded.");
  }

  const ort = ortMod;
  abortRequested = false;
  const totalStart = performance.now();

  // 1. Patchify image RGBA and run vision encoder -> [numImageTokens, 1024].
  const { pixelValues, pixelAttentionMask, spatialShapes, numPatches, numImageTokens } =
    patchifyLfm2Rgba(req.rgba, req.width, req.height);

  const pvTensor = new ort.Tensor("float32", pixelValues, [1, numPatches, 768]);
  const pmTensor = new ort.Tensor("int64", pixelAttentionMask, [1, numPatches]);
  const ssTensor = new ort.Tensor("int64", spatialShapes, [1, 2]);
  let visionOut: Record<string, OrtTensor> | null = null;
  let imageFeaturesData: Float32Array;
  let featureCount = numImageTokens;
  let visionMs = 0;

  try {
    const visStart = performance.now();
    visionOut = await visionSession.run({
      pixel_values: pvTensor,
      pixel_attention_mask: pmTensor,
      spatial_shapes: ssTensor,
    });
    visionMs = Math.max(1, Math.round(performance.now() - visStart));
    const featTensor = visionOut.image_features ?? Object.values(visionOut)[0];
    imageFeaturesData = new Float32Array(featTensor.data as Float32Array);
    featureCount = Math.floor(imageFeaturesData.length / HIDDEN_SIZE);
  } finally {
    disposeSafe(pvTensor);
    disposeSafe(pmTensor);
    disposeSafe(ssTensor);
    if (visionOut) {
      for (const t of Object.values(visionOut)) disposeSafe(t);
    }
  }

  if (abortRequested) {
    post({
      id: req.id,
      type: "done",
      text: "",
      tokenCount: 0,
      tokensPerSecond: 0,
      visionMs,
      elapsedMs: Math.max(1, Math.round(performance.now() - totalStart)),
      aborted: true,
      backend: activeBackend,
    });
    return;
  }

  // 2. Build LFM2-VL prompt tokens:
  // <|startoftext|><|im_start|>system\n{sys}<|im_end|>\n<|im_start|>user\n<|image_start|><image>*N<|image_end|>{prompt}<|im_end|>\n<|im_start|>assistant\n
  const prefixIds = [
    BOS_TOKEN_ID,
    ...tokenizer.encode(`<|im_start|>system\n${req.systemPrompt}<|im_end|>\n<|im_start|>user\n`),
    IMAGE_START_ID,
  ];
  const suffixIds = [
    IMAGE_END_ID,
    ...tokenizer.encode(`${req.prompt}<|im_end|>\n<|im_start|>assistant\n`),
  ];

  const promptLen = prefixIds.length + featureCount + suffixIds.length;
  const promptInputIds = new BigInt64Array(promptLen);
  let cursor = 0;
  for (const id of prefixIds) promptInputIds[cursor++] = BigInt(id);
  const imageStartOffset = cursor;
  for (let i = 0; i < featureCount; i += 1) promptInputIds[cursor++] = BigInt(IMAGE_TOKEN_ID);
  for (const id of suffixIds) promptInputIds[cursor++] = BigInt(id);

  // 3. Embed prompt tokens and splice image features at <image> slots.
  const embedInput = new ort.Tensor("int64", promptInputIds, [1, promptLen]);
  let embedOut: Record<string, OrtTensor> | null = null;
  let promptEmbeds: Float32Array;
  try {
    embedOut = await embedSession.run({ input_ids: embedInput });
    const raw = (embedOut.inputs_embeds ?? Object.values(embedOut)[0]).data as Float32Array;
    promptEmbeds = new Float32Array(raw);
  } finally {
    disposeSafe(embedInput);
    if (embedOut) {
      for (const t of Object.values(embedOut)) disposeSafe(t);
    }
  }

  promptEmbeds.set(imageFeaturesData, imageStartOffset * HIDDEN_SIZE);

  // 4. Autoregressive LFM2 hybrid conv + attention decode loop.
  const pastState: Record<string, OrtTensor> = {};
  for (const layer of CONV_LAYERS) {
    pastState[`past_conv.${layer}`] = new ort.Tensor(
      "float32",
      new Float32Array(HIDDEN_SIZE * CONV_KERNEL),
      [1, HIDDEN_SIZE, CONV_KERNEL],
    );
  }
  for (const layer of ATTN_LAYERS) {
    pastState[`past_key_values.${layer}.key`] = new ort.Tensor(
      "float32",
      new Float32Array(0),
      [1, NUM_KV_HEADS, 0, HEAD_DIM],
    );
    pastState[`past_key_values.${layer}.value`] = new ort.Tensor(
      "float32",
      new Float32Array(0),
      [1, NUM_KV_HEADS, 0, HEAD_DIM],
    );
  }

  const generatedIds: number[] = [];
  let totalSeqLen = promptLen;
  let stepEmbeds = promptEmbeds;
  let stepSeqLen = promptLen;
  const decodeStart = performance.now();

  try {
    for (let step = 0; step < req.maxNewTokens; step += 1) {
      if (abortRequested) break;

      const attnMask = new BigInt64Array(totalSeqLen);
      attnMask.fill(1n);
      const inputsEmbedsTensor = new ort.Tensor("float32", stepEmbeds, [1, stepSeqLen, HIDDEN_SIZE]);
      const attentionMaskTensor = new ort.Tensor("int64", attnMask, [1, totalSeqLen]);

      const feeds: Record<string, OrtTensor> = {
        inputs_embeds: inputsEmbedsTensor,
        attention_mask: attentionMaskTensor,
        ...pastState,
      };

      let out: Record<string, OrtTensor>;
      try {
        out = await decoderSession.run(feeds);
      } finally {
        disposeSafe(inputsEmbedsTensor);
        disposeSafe(attentionMaskTensor);
      }

      // Extract next token from the last position of logits.
      const logitsTensor = out.logits;
      const logitsData = logitsTensor.data as Float32Array;
      const vocabSize = logitsTensor.dims[logitsTensor.dims.length - 1] || 65536;
      const lastOffset = (stepSeqLen - 1) * vocabSize;
      const nextToken = sampleFromLogits(
        logitsData,
        lastOffset,
        vocabSize,
        req.temperature,
        generatedIds.slice(-32),
      );
      disposeSafe(logitsTensor);

      // Swap conv & KV cache tensors in place.
      for (const layer of CONV_LAYERS) {
        disposeSafe(pastState[`past_conv.${layer}`]);
        pastState[`past_conv.${layer}`] = out[`present_conv.${layer}`];
      }
      for (const layer of ATTN_LAYERS) {
        disposeSafe(pastState[`past_key_values.${layer}.key`]);
        disposeSafe(pastState[`past_key_values.${layer}.value`]);
        pastState[`past_key_values.${layer}.key`] = out[`present.${layer}.key`];
        pastState[`past_key_values.${layer}.value`] = out[`present.${layer}.value`];
      }

      if (nextToken === EOS_TOKEN_ID || nextToken === ENDOFTEXT_ID) {
        break;
      }

      generatedIds.push(nextToken);
      const decodedText = tokenizer.decode(generatedIds, true);
      const decodeSec = Math.max(0.001, (performance.now() - decodeStart) / 1000);
      post({
        id: req.id,
        type: "token",
        text: decodedText,
        tokenCount: generatedIds.length,
        liveTokPerSec: generatedIds.length / decodeSec,
      });

      // Embed next token for step + 1.
      const nextIdTensor = new ort.Tensor("int64", new BigInt64Array([BigInt(nextToken)]), [1, 1]);
      let nextEmbedOut: Record<string, OrtTensor> | null = null;
      try {
        nextEmbedOut = await embedSession.run({ input_ids: nextIdTensor });
        const rawNext = (nextEmbedOut.inputs_embeds ?? Object.values(nextEmbedOut)[0])
          .data as Float32Array;
        stepEmbeds = new Float32Array(rawNext);
      } finally {
        disposeSafe(nextIdTensor);
        if (nextEmbedOut) {
          for (const t of Object.values(nextEmbedOut)) disposeSafe(t);
        }
      }

      stepSeqLen = 1;
      totalSeqLen += 1;
    }
  } finally {
    for (const tensor of Object.values(pastState)) {
      disposeSafe(tensor);
    }
  }

  const finalText = tokenizer.decode(generatedIds, true).trim();
  const elapsedMs = Math.max(1, Math.round(performance.now() - totalStart));
  const decodeSec = Math.max(0.001, (performance.now() - decodeStart) / 1000);

  post({
    id: req.id,
    type: "done",
    text: finalText,
    tokenCount: generatedIds.length,
    tokensPerSecond: generatedIds.length / decodeSec,
    visionMs,
    elapsedMs,
    aborted: abortRequested,
    backend: activeBackend,
  });
}

self.addEventListener("message", (event: MessageEvent<VisionWorkerRequest>) => {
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

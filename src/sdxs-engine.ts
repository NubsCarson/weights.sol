import { ClipTokenizer } from "./clip-tokenizer.ts";
import {
  DEFAULT_GATEWAY,
  FALLBACK_GATEWAY,
  ORT_ASYNCIFY_WASM_BYTES,
  ORT_ASYNCIFY_WASM_SHA256,
  ORT_BASIC_WASM_BYTES,
  ORT_BASIC_WASM_SHA256,
  ORT_BASIC_WASM_SIG,
  ORT_JSPI_WASM_BYTES,
  ORT_JSPI_WASM_SHA256,
  ORT_JSPI_WASM_SIG,
  ORT_WASM_SIG,
  SDXS_IMAGE_MODEL,
  resolveDefaultThreads,
} from "./config.ts";
import {
  isLoopbackHost,
  isValidSignature,
  normalizeBaseUrl,
  pickCandidateError,
  supportsBinaryMediaGateway,
} from "./forever-magnet.ts";
import { computeSha256Hex } from "./gguf-verify.ts";
import type {
  OrtWasmVariant,
  RunStageRequest,
  SdxsWorkerMessage,
  SplitAssetMeta,
  StageAssetRequest,
} from "./sdxs-stage-worker.ts";
import type { ImageBackend, SdxsAssetSpec } from "./types.ts";

export type { OrtWasmVariant };

const SDXS_TIMESTEP = 999.0;
export const SDXS_SIGMA = 14.614646911621094;
export const SDXS_FULL_VAE_SCALING_FACTOR = 0.18215;
const SDXS_INV_SQRT_SIGMA2_P1 = 1.0 / Math.sqrt(SDXS_SIGMA * SDXS_SIGMA + 1.0);
const SDXS_IMAGE_SIZE = 512;
const SDXS_LATENT_CHANNELS = 4;
const SDXS_LATENT_SIZE = 64;
const SDXS_LATENT_COUNT = SDXS_LATENT_CHANNELS * SDXS_LATENT_SIZE * SDXS_LATENT_SIZE;

export type SdxsVaeQuality = "hd" | "fast";

export interface SdxsFullVaeAssetSpec {
  readonly key: string;
  readonly filename: string;
  readonly label: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly localPath: string;
  readonly sourceSig?: string;
}

export const DEFAULT_SDXS_FULL_VAE_ASSET: SdxsFullVaeAssetSpec = {
  key: "fullVaeDecoder",
  filename: "vae_decoder_full.onnx",
  label: "Full AutoencoderKL VAE (INT8)",
  bytes: 49_705_130,
  sha256: "1295d9bb8c10509f7768bc5bfb2e31dbb94790e298b90fe6dbfa2221432178d1",
  localPath: "./local-models/sdxs/vae_decoder_full.onnx",
  sourceSig: "",
};

const ORT_VARIANT_FILES: Readonly<
  Record<
    OrtWasmVariant,
    {
      readonly mjsRelPath: string;
      readonly wasmRelPath: string;
      readonly bytes: number;
      readonly sha256: string;
    }
  >
> = {
  jspi: {
    mjsRelPath: "./wasm/ort/ort-wasm-simd-threaded.jspi.mjs",
    wasmRelPath: "./wasm/ort/ort-wasm-simd-threaded.jspi.wasm",
    bytes: ORT_JSPI_WASM_BYTES,
    sha256: ORT_JSPI_WASM_SHA256,
  },
  basic: {
    mjsRelPath: "./wasm/ort/ort-wasm-simd-threaded.mjs",
    wasmRelPath: "./wasm/ort/ort-wasm-simd-threaded.wasm",
    bytes: ORT_BASIC_WASM_BYTES,
    sha256: ORT_BASIC_WASM_SHA256,
  },
  asyncify: {
    mjsRelPath: "./wasm/ort/ort-wasm-simd-threaded.asyncify.mjs",
    wasmRelPath: "./wasm/ort/ort-wasm-simd-threaded.asyncify.wasm",
    bytes: ORT_ASYNCIFY_WASM_BYTES,
    sha256: ORT_ASYNCIFY_WASM_SHA256,
  },
};

const CACHE_NAMESPACE = "weights-sol-sdxs-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";
const MOBILE_UA_RE = /Android|iPhone|iPad|iPod|Mobile|webOS|IEMobile|Opera Mini/i;
const SPLIT_FORMAT_VERSION = 1;
const WORKER_RANGE_CHUNK_BYTES = 4 * 1024 * 1024;
export const WORKER_TEARDOWN_YIELD_MS = 600;

type OrtWebgpuModule = typeof import("onnxruntime-web/webgpu");
type OrtSession = import("onnxruntime-web/webgpu").InferenceSession;
type OrtTensor = import("onnxruntime-web/webgpu").Tensor;

export interface SdxsLoadOptions {
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly preferLocal: boolean;
  readonly strictSha256: boolean;
  readonly fullVae?: SdxsFullVaeAssetSpec | null;
  readonly vaeQuality?: SdxsVaeQuality;
  readonly signal?: AbortSignal;
  readonly onProgress?: (event: ImageLoadProgress) => void;
}

export interface SdxsGenerateOptions extends SdxsLoadOptions {
  readonly prompt: string;
  readonly seed: number;
}

export interface SdxsGenerateResult {
  readonly blob: Blob;
  readonly prompt: string;
  readonly seed: number;
  readonly backend: ImageBackend;
  readonly elapsedMs: number;
  readonly vaeQuality: SdxsVaeQuality;
  readonly width: number;
  readonly height: number;
}

export interface ImageLoadProgress {
  readonly phase: "checking" | "downloading" | "verifying" | "initializing" | "ready";
  readonly loaded: number;
  readonly total: number;
  readonly message: string;
  readonly fromCache: boolean;
  readonly backend?: ImageBackend;
}

export interface ImageBackendCapability {
  readonly preferred: ImageBackend;
  readonly hasWebGpu: boolean;
  readonly hasShaderF16: boolean;
  readonly crossOriginIsolated: boolean;
  readonly wasmThreads: number;
}

export interface ResolvedOrtWasmUrls {
  readonly variant: OrtWasmVariant;
  readonly mjsUrl: string;
  readonly wasmUrl: string;
  readonly isRemoteWasm: boolean;
  readonly expectedBytes: number;
  readonly expectedSha256: string;
  readonly sig: string;
}

function resolveRelativeUrl(relativePath: string, baseURI?: string): string {
  const base =
    baseURI ?? (typeof document !== "undefined" ? document.baseURI : "http://localhost/");
  return new URL(relativePath, base).href;
}

export function supportsWasmJspi(): boolean {
  return (
    typeof WebAssembly !== "undefined" &&
    typeof (WebAssembly as unknown as { readonly Suspending?: unknown }).Suspending === "function"
  );
}

export function resolveOrtWasmUrls(
  options: {
    readonly backend?: ImageBackend;
    readonly hasJspi?: boolean;
    readonly variant?: OrtWasmVariant;
    readonly gateway?: string;
    readonly hostname?: string;
    readonly baseURI?: string;
    readonly ortWasmSig?: string;
    readonly ortJspiWasmSig?: string;
    readonly ortBasicWasmSig?: string;
  } = {},
): ResolvedOrtWasmUrls {
  const hostname =
    options.hostname ?? (typeof window !== "undefined" ? window.location.hostname : "localhost");
  const loopback = isLoopbackHost(hostname);
  const cleanGateway = normalizeBaseUrl(options.gateway || DEFAULT_GATEWAY);
  const backend = options.backend ?? "webgpu";
  const hasJspi = options.hasJspi ?? supportsWasmJspi();

  const sigByVariant: Readonly<Record<OrtWasmVariant, string>> = {
    jspi: (options.ortJspiWasmSig ?? ORT_JSPI_WASM_SIG).trim(),
    basic: (options.ortBasicWasmSig ?? ORT_BASIC_WASM_SIG).trim(),
    asyncify: (options.ortWasmSig ?? ORT_WASM_SIG).trim(),
  };

  let candidates: readonly OrtWasmVariant[];
  if (options.variant) {
    candidates = [options.variant];
  } else if (backend === "wasm") {
    candidates = hasJspi ? ["basic", "jspi", "asyncify"] : ["basic", "asyncify"];
  } else {
    candidates = hasJspi ? ["jspi", "asyncify"] : ["asyncify"];
  }

  let chosenVariant: OrtWasmVariant = candidates[0];
  let isRemoteWasm = false;

  if (!loopback) {
    const remoteCandidate = candidates.find((candidate) => isValidSignature(sigByVariant[candidate]));
    if (remoteCandidate) {
      chosenVariant = remoteCandidate;
      isRemoteWasm = true;
    }
  }

  const meta = ORT_VARIANT_FILES[chosenVariant];
  const sig = sigByVariant[chosenVariant];

  return {
    variant: chosenVariant,
    // Always keep the small Emscripten glue same-origin so COOP/COEP workers load cleanly.
    mjsUrl: resolveRelativeUrl(meta.mjsRelPath, options.baseURI),
    wasmUrl: isRemoteWasm
      ? `${cleanGateway}/media/${encodeURIComponent(sig)}`
      : resolveRelativeUrl(meta.wasmRelPath, options.baseURI),
    isRemoteWasm,
    expectedBytes: meta.bytes,
    expectedSha256: meta.sha256,
    sig,
  };
}

export function resolveSdxsAssetUrls(
  asset: Pick<SdxsFullVaeAssetSpec, "localPath" | "sourceSig">,
  options: {
    readonly primaryGateway?: string;
    readonly fallbackGateway?: string;
    readonly preferLocal?: boolean;
    readonly baseURI?: string;
  } = {},
): readonly string[] {
  const urls: string[] = [];
  const pushUnique = (candidate: string | null) => {
    if (candidate && !urls.includes(candidate)) {
      urls.push(candidate);
    }
  };

  const localUrl = asset.localPath ? resolveRelativeUrl(asset.localPath, options.baseURI) : null;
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

export function generateSeed(): number {
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    return (buf[0] & 0x7fffffff) || 1;
  }
  return Math.max(1, Math.floor(Math.random() * 0x7fffffff));
}

// Deterministic Mulberry32 PRNG + Box-Muller Gaussian noise matching verified bench outputs.
export function generateGaussianLatents(count: number, seed: number, scale = SDXS_SIGMA): Float32Array {
  let state = seed >>> 0;
  const nextRand = (): number => {
    state |= 0;
    state = (state + 0x6d2b79f5) | 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };

  const out = new Float32Array(count);
  for (let i = 0; i < count; i += 2) {
    let u1 = nextRand();
    while (u1 <= 1e-12) u1 = nextRand();
    const u2 = nextRand();
    const radius = Math.sqrt(-2.0 * Math.log(u1));
    const theta = 2.0 * Math.PI * u2;
    out[i] = radius * Math.cos(theta) * scale;
    if (i + 1 < count) {
      out[i + 1] = radius * Math.sin(theta) * scale;
    }
  }
  return out;
}

export function computeSdxsEulerStep(
  initialNoise: Float32Array,
  predictedEps: ArrayLike<number>,
  sigma = SDXS_SIGMA,
): Float32Array {
  const out = new Float32Array(initialNoise.length);
  for (let i = 0; i < initialNoise.length; i += 1) {
    out[i] = initialNoise[i] - sigma * predictedEps[i];
  }
  return out;
}

export function scaleLatentsForFullVae(
  latents: Float32Array,
  scalingFactor = SDXS_FULL_VAE_SCALING_FACTOR,
): Float32Array {
  const out = new Float32Array(latents.length);
  for (let i = 0; i < latents.length; i += 1) {
    out[i] = latents[i] / scalingFactor;
  }
  return out;
}

export function isSdxsFullVaeAvailable(
  asset: Pick<SdxsFullVaeAssetSpec, "localPath" | "sourceSig"> | null | undefined,
  options: { readonly preferLocal?: boolean } = {},
): boolean {
  if (!asset) return false;
  if (isValidSignature(asset.sourceSig?.trim() ?? "")) {
    return true;
  }
  return Boolean(options.preferLocal && asset.localPath?.trim());
}

export function resolveSdxsVaeQuality(options: {
  readonly requested?: SdxsVaeQuality;
  readonly fullVae?: Pick<SdxsFullVaeAssetSpec, "localPath" | "sourceSig"> | null;
  readonly preferLocal?: boolean;
  readonly backend?: ImageBackend;
  readonly lowMemory?: boolean;
}): SdxsVaeQuality {
  if (!isSdxsFullVaeAvailable(options.fullVae, { preferLocal: options.preferLocal })) {
    return "fast";
  }
  if (options.requested === "fast") {
    return "fast";
  }
  if (options.requested === "hd") {
    return "hd";
  }
  // Auto default: use HD Full VAE on WebGPU (desktop + mobile) and desktop WASM;
  // default to Fast TAESD on low-memory WASM-only phones unless user explicitly picks HD.
  if (options.lowMemory && options.backend === "wasm") {
    return "fast";
  }
  return "hd";
}

export function nchwFloatToRgba(
  nchw: ArrayLike<number>,
  width = SDXS_IMAGE_SIZE,
  height = SDXS_IMAGE_SIZE,
): Uint8ClampedArray<ArrayBuffer> {
  const plane = width * height;
  const rgba = new Uint8ClampedArray(new ArrayBuffer(plane * 4));
  for (let p = 0; p < plane; p += 1) {
    const r = Math.min(1, Math.max(0, nchw[p] * 0.5 + 0.5));
    const g = Math.min(1, Math.max(0, nchw[plane + p] * 0.5 + 0.5));
    const b = Math.min(1, Math.max(0, nchw[2 * plane + p] * 0.5 + 0.5));
    const o = p * 4;
    rgba[o] = Math.round(r * 255);
    rgba[o + 1] = Math.round(g * 255);
    rgba[o + 2] = Math.round(b * 255);
    rgba[o + 3] = 255;
  }
  return rgba;
}

export function shouldUseLowMemoryStaging(env?: {
  readonly userAgent?: string;
  readonly deviceMemory?: number;
  readonly coarsePointer?: boolean;
}): boolean {
  const userAgent =
    env && "userAgent" in env
      ? (env.userAgent ?? "")
      : typeof navigator !== "undefined"
        ? navigator.userAgent
        : "";
  const deviceMemory =
    env && "deviceMemory" in env
      ? env.deviceMemory
      : typeof navigator !== "undefined"
        ? (navigator as Navigator & { readonly deviceMemory?: number }).deviceMemory
        : undefined;
  const coarsePointer =
    env && "coarsePointer" in env
      ? Boolean(env.coarsePointer)
      : typeof window !== "undefined" && typeof window.matchMedia === "function"
        ? window.matchMedia("(pointer: coarse)").matches
        : false;

  if (coarsePointer) return true;
  if (
    typeof deviceMemory === "number" &&
    Number.isFinite(deviceMemory) &&
    deviceMemory > 0 &&
    deviceMemory <= 4
  ) {
    return true;
  }
  return MOBILE_UA_RE.test(userAgent);
}

export async function probeImageBackendCapability(): Promise<ImageBackendCapability> {
  const crossOriginIsolated =
    typeof globalThis !== "undefined" && Boolean(globalThis.crossOriginIsolated);
  const wasmThreads = crossOriginIsolated ? resolveDefaultThreads() : 1;

  const gpu =
    typeof navigator !== "undefined"
      ? (navigator as Navigator & {
          readonly gpu?: {
            requestAdapter(options?: {
              readonly powerPreference?: "high-performance" | "low-power";
            }): Promise<{ readonly features: ReadonlySet<string> } | null>;
          };
        }).gpu
      : undefined;

  if (!gpu) {
    return {
      preferred: "wasm",
      hasWebGpu: false,
      hasShaderF16: false,
      crossOriginIsolated,
      wasmThreads,
    };
  }

  try {
    const adapter =
      (await gpu.requestAdapter({ powerPreference: "high-performance" })) ??
      (await gpu.requestAdapter());
    const hasWebGpu = Boolean(adapter);
    const hasShaderF16 = Boolean(adapter?.features.has("shader-f16"));
    return {
      preferred: hasWebGpu && hasShaderF16 ? "webgpu" : "wasm",
      hasWebGpu,
      hasShaderF16,
      crossOriginIsolated,
      wasmThreads,
    };
  } catch {
    return {
      preferred: "wasm",
      hasWebGpu: false,
      hasShaderF16: false,
      crossOriginIsolated,
      wasmThreads,
    };
  }
}

function getCacheFileName(asset: Pick<SdxsFullVaeAssetSpec, "filename" | "sha256">): string {
  const prefix = asset.sha256 ? asset.sha256.slice(0, 16).toLowerCase() : "asset";
  const safeName = asset.filename.replace(/[^A-Za-z0-9._-]/g, "_");
  return `${prefix}-${safeName}`;
}

function getSplitAssetNames(asset: Pick<SdxsFullVaeAssetSpec, "filename" | "sha256">): {
  readonly jitFilename: string;
  readonly dataFilename: string;
  readonly metaFilename: string;
  readonly legacyRawFilename: string;
} {
  const prefix = asset.sha256 ? asset.sha256.slice(0, 16).toLowerCase() : "asset";
  const baseName = asset.filename.replace(/\.onnx$/i, "").replace(/[^A-Za-z0-9._-]/g, "_");
  return {
    jitFilename: `${prefix}-${baseName}.jit.onnx`,
    dataFilename: `${prefix}-${baseName}.data`,
    metaFilename: `${prefix}-${baseName}.meta.json`,
    legacyRawFilename: getCacheFileName(asset),
  };
}

function getRemoteOrtCacheFileName(ortUrls: ResolvedOrtWasmUrls): string {
  return `ort-${ortUrls.variant}-${ortUrls.sig.slice(0, 16)}.wasm`;
}

function isSplittableLargeAsset(asset: Pick<SdxsFullVaeAssetSpec, "key">): boolean {
  return asset.key === "textEncoder" || asset.key === "unet";
}

function canUseWorkerOpfsStaging(): boolean {
  return (
    typeof Worker === "function" &&
    typeof navigator !== "undefined" &&
    Boolean(navigator.storage?.getDirectory)
  );
}

async function openOpfsCacheDir(): Promise<FileSystemDirectoryHandle | null> {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) {
    return null;
  }
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(CACHE_NAMESPACE, { create: true });
  } catch {
    return null;
  }
}

async function hasCachedSplitAsset(
  opfsDir: FileSystemDirectoryHandle,
  asset: Pick<SdxsAssetSpec, "filename" | "sha256" | "bytes">,
): Promise<boolean> {
  const names = getSplitAssetNames(asset);
  try {
    const metaFile = await (await opfsDir.getFileHandle(names.metaFilename)).getFile();
    const meta = JSON.parse(await metaFile.text()) as Partial<SplitAssetMeta>;
    if (
      meta.formatVersion !== SPLIT_FORMAT_VERSION ||
      meta.sourceBytes !== asset.bytes ||
      meta.sourceSha256?.toLowerCase() !== asset.sha256.toLowerCase() ||
      meta.dataFilename !== names.dataFilename
    ) {
      return false;
    }
    const jitFile = await (await opfsDir.getFileHandle(names.jitFilename)).getFile();
    const dataFile = await (await opfsDir.getFileHandle(names.dataFilename)).getFile();
    return jitFile.size === meta.jitBytes && dataFile.size === meta.dataBytes && jitFile.size > 0;
  } catch {
    return false;
  }
}

async function readCachedAssetBytes(
  cacheName: string,
  expectedBytes: number,
): Promise<Uint8Array<ArrayBuffer> | null> {
  const opfsDir = await openOpfsCacheDir();
  if (opfsDir) {
    try {
      const fileHandle = await opfsDir.getFileHandle(cacheName);
      const file = await fileHandle.getFile();
      const sizeValid = expectedBytes > 0 ? file.size === expectedBytes : file.size > 0;
      if (sizeValid) {
        return new Uint8Array(await file.arrayBuffer());
      }
      await opfsDir.removeEntry(cacheName).catch(() => {});
    } catch {
      // Cache miss or unavailable handle
    }
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAMESPACE);
      const match = await cache.match(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`);
      if (match) {
        const bytes = new Uint8Array(await match.arrayBuffer());
        const sizeValid = expectedBytes > 0 ? bytes.byteLength === expectedBytes : bytes.byteLength > 0;
        if (sizeValid) {
          return bytes;
        }
        await cache.delete(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`).catch(() => {});
      }
    } catch {
      // Cache API unavailable
    }
  }

  return null;
}

async function writeCachedAssetBytes(cacheName: string, bytes: Uint8Array<ArrayBuffer>): Promise<void> {
  const opfsDir = await openOpfsCacheDir();
  if (opfsDir) {
    try {
      const fileHandle = await opfsDir.getFileHandle(cacheName, { create: true });
      const writable = await fileHandle.createWritable();
      try {
        await writable.write(bytes);
        await writable.close();
        return;
      } catch {
        await writable.abort().catch(() => {});
        await opfsDir.removeEntry(cacheName).catch(() => {});
      }
    } catch {
      // Fall through to Cache API or in-memory operation
    }
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAMESPACE);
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
      // Ignore storage quota errors so generation can still proceed in-memory
    }
  }
}

async function hasCachedAssetBytes(cacheName: string, expectedBytes: number): Promise<boolean> {
  const opfsDir = await openOpfsCacheDir();
  if (opfsDir) {
    try {
      const fileHandle = await opfsDir.getFileHandle(cacheName);
      const file = await fileHandle.getFile();
      const sizeValid = expectedBytes > 0 ? file.size === expectedBytes : file.size > 0;
      if (sizeValid) return true;
      await opfsDir.removeEntry(cacheName).catch(() => {});
    } catch {
      // Cache miss or unavailable handle
    }
  }

  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAMESPACE);
      const url = `${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`;
      const match = await cache.match(url);
      if (match) {
        const lenHeader = Number(match.headers?.get("Content-Length") || 0);
        if (expectedBytes <= 0 || lenHeader === expectedBytes) {
          return true;
        }
        const bytes = new Uint8Array(await match.arrayBuffer());
        if (bytes.byteLength === expectedBytes) return true;
        await cache.delete(url).catch(() => {});
      }
    } catch {
      // Cache API unavailable
    }
  }

  return false;
}

export async function checkSdxsCacheStatus(options?: {
  readonly fullVae?: SdxsFullVaeAssetSpec | null;
  readonly vaeQuality?: SdxsVaeQuality;
  readonly preferLocal?: boolean;
}): Promise<boolean> {
  const lowMem = shouldUseLowMemoryStaging();
  const opfsDir = lowMem ? await openOpfsCacheDir() : null;
  const useFullVae =
    Boolean(options?.fullVae) &&
    resolveSdxsVaeQuality({
      requested: options?.vaeQuality,
      fullVae: options?.fullVae,
      preferLocal: options?.preferLocal,
    }) === "hd";
  const assets: readonly SdxsFullVaeAssetSpec[] = useFullVae && options?.fullVae
    ? SDXS_IMAGE_MODEL.assets.map((asset) =>
        asset.key === "vaeDecoder" ? options.fullVae! : asset,
      )
    : SDXS_IMAGE_MODEL.assets;

  for (const asset of assets) {
    if (lowMem && opfsDir && isSplittableLargeAsset(asset)) {
      const hasSplit = await hasCachedSplitAsset(opfsDir, asset);
      if (hasSplit) continue;
    }
    if (!(await hasCachedAssetBytes(getCacheFileName(asset), asset.bytes))) {
      return false;
    }
  }
  return true;
}

async function fetchStreamedBytes(
  url: string,
  expectedBytes: number,
  onChunk: (loaded: number) => void,
  signal?: AbortSignal,
): Promise<Uint8Array<ArrayBuffer>> {
  const response = await fetch(url, { credentials: "omit", signal });
  if (!response.ok) {
    throw new Error(`HTTP ${response.status} downloading ${url}`);
  }

  const headerLength = Number(response.headers.get("content-length") || 0);
  const contentLength = headerLength || expectedBytes || 0;
  if (!response.body) {
    const buffer = await response.arrayBuffer();
    const bytes = new Uint8Array(buffer);
    onChunk(bytes.byteLength);
    return bytes;
  }

  // Preallocate a single buffer when uncompressed Content-Length is known to avoid a 2x peak RAM spike on 317 MB weights.
  const canPreallocate =
    Number.isSafeInteger(headerLength) &&
    headerLength > 0 &&
    !response.headers.get("content-encoding");
  let directBuf: Uint8Array<ArrayBuffer> | null = canPreallocate
    ? new Uint8Array(new ArrayBuffer(headerLength))
    : null;
  const reader = response.body.getReader();
  const chunks: Uint8Array[] = [];
  let loaded = 0;
  let lastEmitAt = 0;

  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        if (directBuf) {
          if (loaded + value.byteLength <= directBuf.byteLength) {
            directBuf.set(value, loaded);
          } else {
            if (loaded > 0) chunks.push(directBuf.slice(0, loaded));
            chunks.push(value);
            directBuf = null;
          }
        } else {
          chunks.push(value);
        }
        loaded += value.byteLength;
        const now = performance.now();
        if (now - lastEmitAt >= 60 || (contentLength > 0 && loaded >= contentLength)) {
          lastEmitAt = now;
          onChunk(loaded);
        }
      }
    }
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error;
  }

  onChunk(loaded);
  if (directBuf) {
    return loaded === directBuf.byteLength ? directBuf : directBuf.slice(0, loaded);
  }
  const merged = new Uint8Array(new ArrayBuffer(loaded));
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return merged;
}

async function rgbaToPngBlob(
  rgba: Uint8ClampedArray<ArrayBuffer>,
  width: number,
  height: number,
): Promise<Blob> {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("Could not acquire 2D canvas context for PNG export.");
  }
  ctx.putImageData(new ImageData(rgba, width, height), 0, 0);

  return new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((blob) => {
      if (blob) {
        resolve(blob);
      } else {
        reject(new Error("Canvas PNG encoding returned empty blob."));
      }
    }, "image/png");
  });
}

function disposeTensorSafe(tensor: { dispose?: () => void } | null | undefined): void {
  try {
    tensor?.dispose?.();
  } catch {
    // Ignore tensor already disposed
  }
}

async function importOrtModuleForVariant(variant: OrtWasmVariant): Promise<OrtWebgpuModule> {
  if (variant === "jspi") {
    return (await import("onnxruntime-web/jspi")) as unknown as OrtWebgpuModule;
  }
  if (variant === "basic") {
    return (await import("onnxruntime-web/wasm")) as unknown as OrtWebgpuModule;
  }
  return await import("onnxruntime-web/webgpu");
}

function createStageWorker(): Worker {
  return new Worker(new URL("./sdxs-stage-worker.ts", import.meta.url), { type: "module" });
}

function waitForWorkerTeardown(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) {
    return Promise.resolve();
  }
  if (signal?.aborted) {
    return Promise.reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
  }
  return new Promise<void>((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };
    const timer = setTimeout(() => {
      if (signal) {
        signal.removeEventListener("abort", onAbort);
      }
      resolve();
    }, ms);
    if (signal) {
      signal.addEventListener("abort", onAbort, { once: true });
    }
  });
}

function runEphemeralStageAssetWorker(
  req: StageAssetRequest,
  options: {
    readonly signal?: AbortSignal;
    readonly onProgress?: (phase: "downloading" | "verifying", loaded: number, total: number) => void;
  },
): Promise<{ readonly fromCache: boolean; readonly bytes: number }> {
  return new Promise((resolve, reject) => {
    if (options.signal?.aborted) {
      reject(options.signal.reason ?? new DOMException("Aborted", "AbortError"));
      return;
    }

    let worker: Worker | null = createStageWorker();
    let settled = false;

    const cleanup = () => {
      if (options.signal) {
        options.signal.removeEventListener("abort", onAbort);
      }
      if (worker) {
        worker.onmessage = null;
        worker.onerror = null;
        worker.onmessageerror = null;
        worker.terminate();
        worker = null;
      }
    };

    const onAbort = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(options.signal?.reason ?? new DOMException("Aborted", "AbortError"));
    };

    if (options.signal) {
      options.signal.addEventListener("abort", onAbort, { once: true });
    }

    worker.onmessage = (event: MessageEvent<SdxsWorkerMessage>) => {
      const msg = event.data;
      if (msg.type === "progress") {
        options.onProgress?.(msg.phase, msg.loaded, msg.total);
        return;
      }
      if (msg.type === "stage-asset-done") {
        if (settled) return;
        settled = true;
        cleanup();
        if (msg.ok) {
          resolve({ fromCache: msg.fromCache, bytes: msg.bytes });
        } else {
          reject(new Error(msg.error));
        }
      }
    };

    worker.onerror = (event: ErrorEvent) => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error(event.message || "SDXS staging worker failed."));
    };

    worker.onmessageerror = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error("SDXS staging worker message serialization failed."));
    };

    worker.postMessage(req);
  });
}

async function runEphemeralInferenceWorker(
  req: RunStageRequest,
  transferables: Transferable[],
  signal?: AbortSignal,
  teardownYieldMs = req.stage === "vae" ? 0 : WORKER_TEARDOWN_YIELD_MS,
): Promise<{ readonly dims: readonly number[]; readonly data: Float32Array }> {
  let result: { readonly dims: readonly number[]; readonly data: Float32Array };
  try {
    result = await new Promise<{ readonly dims: readonly number[]; readonly data: Float32Array }>(
      (resolve, reject) => {
        if (signal?.aborted) {
          reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
          return;
        }

        let worker: Worker | null = createStageWorker();
        let settled = false;

        const cleanup = () => {
          if (signal) {
            signal.removeEventListener("abort", onAbort);
          }
          if (worker) {
            worker.onmessage = null;
            worker.onerror = null;
            worker.onmessageerror = null;
            worker.terminate();
            worker = null;
          }
        };

        const onAbort = () => {
          if (settled) return;
          settled = true;
          cleanup();
          reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
        };

        if (signal) {
          signal.addEventListener("abort", onAbort, { once: true });
        }

        worker.onmessage = (event: MessageEvent<SdxsWorkerMessage>) => {
          const msg = event.data;
          if (msg.type === "run-stage-done") {
            if (settled) return;
            settled = true;
            cleanup();
            if (msg.ok) {
              resolve({ dims: msg.dims, data: new Float32Array(msg.buffer) });
            } else {
              reject(new Error(msg.error));
            }
          }
        };

        worker.onerror = (event: ErrorEvent) => {
          if (settled) return;
          settled = true;
          cleanup();
          reject(new Error(event.message || `SDXS ${req.stage} worker failed.`));
        };

        worker.onmessageerror = () => {
          if (settled) return;
          settled = true;
          cleanup();
          reject(new Error(`SDXS ${req.stage} worker message serialization failed.`));
        };

        worker.postMessage(req, transferables);
      },
    );
  } catch (error) {
    if (!signal?.aborted) {
      await waitForWorkerTeardown(teardownYieldMs, signal).catch(() => {});
    }
    throw error;
  }

  // Yield briefly after worker.terminate() so WebKit finishes asynchronously unmapping the
  // terminated stage's WASM/JS heap before the next ephemeral stage worker allocates.
  await waitForWorkerTeardown(teardownYieldMs, signal);
  return result;
}

export class SdxsImageEngine {
  private ort: OrtWebgpuModule | null = null;
  private ortVariantLoaded: OrtWasmVariant | null = null;
  private ortConfigured = false;
  private tokenizer: ClipTokenizer | null = null;
  private textEncoder: OrtSession | null = null;
  private unet: OrtSession | null = null;
  private vaeDecoder: OrtSession | null = null;
  private fullVaeDecoder: OrtSession | null = null;
  private fullVaeCacheKey: string | null = null;
  private stagedFullVaeCacheKey: string | null = null;
  private stagedTaesdReady = false;
  private activeVaeQuality: SdxsVaeQuality = "fast";
  private activeBackend: ImageBackend | null = null;
  private lowMemoryMode = false;
  private workerStagedMode = false;
  private stagedReady = false;
  private readonly verifiedCacheKeys = new Set<string>();

  public getVaeQuality(): SdxsVaeQuality {
    return this.activeVaeQuality;
  }

  public isLoaded(): boolean {
    if (!this.tokenizer || !this.activeBackend) {
      return false;
    }
    if (this.lowMemoryMode) {
      if (this.workerStagedMode) {
        return this.stagedReady;
      }
      return Boolean(
        (this.vaeDecoder || this.fullVaeDecoder || this.stagedFullVaeCacheKey) && this.stagedReady,
      );
    }
    return Boolean((this.vaeDecoder || this.fullVaeDecoder) && this.textEncoder && this.unet);
  }

  public async unload(): Promise<void> {
    const sessions = [this.textEncoder, this.unet, this.vaeDecoder, this.fullVaeDecoder];
    this.textEncoder = null;
    this.unet = null;
    this.vaeDecoder = null;
    this.fullVaeDecoder = null;
    this.fullVaeCacheKey = null;
    this.stagedFullVaeCacheKey = null;
    this.stagedTaesdReady = false;
    this.activeVaeQuality = "fast";
    this.activeBackend = null;
    this.stagedReady = false;
    this.workerStagedMode = false;
    for (const session of sessions) {
      if (session) {
        await session.release().catch(() => {});
      }
    }
  }

  private createSessionOptions(
    backend: ImageBackend,
  ): import("onnxruntime-web/webgpu").InferenceSession.SessionOptions {
    return {
      executionProviders: [backend],
      graphOptimizationLevel: this.lowMemoryMode ? "basic" : "all",
      logSeverityLevel: 3,
    };
  }

  private async ensureOrt(options: {
    readonly backend: ImageBackend;
    readonly primaryGateway: string;
    readonly fallbackGateway: string;
    readonly wasmThreads: number;
    readonly strictSha256?: boolean;
    readonly signal?: AbortSignal;
    readonly onProgress?: (event: ImageLoadProgress) => void;
  }): Promise<OrtWebgpuModule> {
    const ortUrls = resolveOrtWasmUrls({
      backend: options.backend,
      gateway: options.primaryGateway,
    });

    if (!this.ort || (this.ortVariantLoaded && this.ortVariantLoaded !== ortUrls.variant && !this.ortConfigured)) {
      this.ort = await importOrtModuleForVariant(ortUrls.variant);
      this.ortVariantLoaded = ortUrls.variant;
    }
    const ort = this.ort;
    if (this.ortConfigured) {
      return ort;
    }

    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads = options.wasmThreads;
    ort.env.logLevel = "error";

    if (ortUrls.isRemoteWasm) {
      const wasmCacheKey = getRemoteOrtCacheFileName(ortUrls);
      let wasmBytes = await readCachedAssetBytes(wasmCacheKey, ortUrls.expectedBytes);
      if (wasmBytes && options.strictSha256 && ortUrls.expectedSha256 && !this.verifiedCacheKeys.has(wasmCacheKey)) {
        const actualHash = await computeSha256Hex(wasmBytes.buffer);
        if (actualHash === ortUrls.expectedSha256.toLowerCase()) {
          this.verifiedCacheKeys.add(wasmCacheKey);
        } else {
          wasmBytes = null;
        }
      }
      if (!wasmBytes) {
        const candidates = [ortUrls.wasmUrl];
        if (supportsBinaryMediaGateway(options.fallbackGateway)) {
          const fallbackUrl = resolveOrtWasmUrls({
            variant: ortUrls.variant,
            gateway: options.fallbackGateway,
          }).wasmUrl;
          if (fallbackUrl !== ortUrls.wasmUrl) {
            candidates.push(fallbackUrl);
          }
        }
        let lastError: unknown = null;
        for (const candidate of candidates) {
          try {
            wasmBytes = await fetchStreamedBytes(
              candidate,
              ortUrls.expectedBytes,
              (loaded) => {
                options.onProgress?.({
                  phase: "downloading",
                  loaded,
                  total: ortUrls.expectedBytes,
                  message: "Downloading ONNX WebAssembly runtime...",
                  fromCache: false,
                });
              },
              options.signal,
            );
            if (options.strictSha256 && ortUrls.expectedSha256) {
              const actualHash = await computeSha256Hex(wasmBytes.buffer);
              if (actualHash !== ortUrls.expectedSha256.toLowerCase()) {
                throw new Error(
                  `SHA-256 mismatch for ONNX runtime: expected ${ortUrls.expectedSha256.slice(0, 12)}..., got ${actualHash.slice(0, 12)}...`,
                );
              }
              this.verifiedCacheKeys.add(wasmCacheKey);
            }
            await writeCachedAssetBytes(wasmCacheKey, wasmBytes);
            break;
          } catch (error) {
            if (options.signal?.aborted) throw error;
            lastError = pickCandidateError(lastError, error);
          }
        }
        if (!wasmBytes) {
          throw lastError instanceof Error
            ? lastError
            : new Error("Failed to download ONNX WebAssembly runtime.");
        }
      }
      ort.env.wasm.wasmPaths = { mjs: ortUrls.mjsUrl };
      ort.env.wasm.wasmBinary = wasmBytes.buffer;
    } else {
      ort.env.wasm.wasmPaths = {
        mjs: ortUrls.mjsUrl,
        wasm: ortUrls.wasmUrl,
      };
    }

    this.ortConfigured = true;
    return ort;
  }

  private async ensureWorkerOrtWasmStaged(
    backend: ImageBackend,
    options: SdxsLoadOptions,
  ): Promise<{ readonly ortUrls: ResolvedOrtWasmUrls; readonly wasmOpfsFileName?: string }> {
    const ortUrls = resolveOrtWasmUrls({
      backend,
      gateway: options.primaryGateway,
    });
    if (!ortUrls.isRemoteWasm) {
      return { ortUrls };
    }

    const wasmOpfsFileName = getRemoteOrtCacheFileName(ortUrls);
    const urls = [ortUrls.wasmUrl];
    if (supportsBinaryMediaGateway(options.fallbackGateway)) {
      const fallbackUrl = resolveOrtWasmUrls({
        variant: ortUrls.variant,
        gateway: options.fallbackGateway,
      }).wasmUrl;
      if (fallbackUrl !== ortUrls.wasmUrl) {
        urls.push(fallbackUrl);
      }
    }

    await runEphemeralStageAssetWorker(
      {
        type: "stage-asset",
        urls,
        expectedBytes: ortUrls.expectedBytes,
        expectedSha256: ortUrls.expectedSha256,
        strictSha256: options.strictSha256 && !this.verifiedCacheKeys.has(wasmOpfsFileName),
        opfsDirName: CACHE_NAMESPACE,
        targetFilename: wasmOpfsFileName,
        splitOnnx: false,
        chunkSizeBytes: WORKER_RANGE_CHUNK_BYTES,
      },
      {
        signal: options.signal,
        onProgress: (phase, loaded, total) => {
          options.onProgress?.({
            phase,
            loaded,
            total,
            message:
              phase === "verifying"
                ? "Verifying ONNX WebAssembly runtime..."
                : "Downloading ONNX WebAssembly runtime...",
            fromCache: false,
          });
        },
      },
    );
    if (options.strictSha256 && ortUrls.expectedSha256) {
      this.verifiedCacheKeys.add(wasmOpfsFileName);
    }
    return { ortUrls, wasmOpfsFileName };
  }

  private getTaesdAsset(): SdxsAssetSpec {
    const asset = SDXS_IMAGE_MODEL.assets.find((item) => item.key === "vaeDecoder");
    if (!asset) {
      throw new Error("Missing SDXS-512 TAESD VAE asset definition.");
    }
    return asset;
  }

  private async stageSingleAssetInWorker(
    asset: SdxsFullVaeAssetSpec,
    options: SdxsLoadOptions,
    progressMeta: {
      readonly index: number;
      readonly totalAssets: number;
      readonly completedBytes: number;
      readonly totalBytes: number;
    },
  ): Promise<{ readonly fromCache: boolean; readonly bytes: number }> {
    const urls = resolveSdxsAssetUrls(asset, {
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      preferLocal: options.preferLocal,
    });
    if (urls.length === 0) {
      throw new Error(`No downloadable source configured for ${asset.filename}.`);
    }

    const splitOnnx = isSplittableLargeAsset(asset);
    const splitNames = splitOnnx ? getSplitAssetNames(asset) : null;
    const cacheKey = getCacheFileName(asset);
    const needsStrict = options.strictSha256 && !this.verifiedCacheKeys.has(cacheKey);

    const staged = await runEphemeralStageAssetWorker(
      {
        type: "stage-asset",
        urls,
        expectedBytes: asset.bytes,
        expectedSha256: asset.sha256,
        strictSha256: needsStrict,
        opfsDirName: CACHE_NAMESPACE,
        targetFilename: cacheKey,
        splitOnnx,
        jitFilename: splitNames?.jitFilename,
        dataFilename: splitNames?.dataFilename,
        metaFilename: splitNames?.metaFilename,
        legacyRawFilename: splitNames?.legacyRawFilename,
        chunkSizeBytes: WORKER_RANGE_CHUNK_BYTES,
      },
      {
        signal: options.signal,
        onProgress: (phase, loaded) => {
          options.onProgress?.({
            phase,
            loaded: progressMeta.completedBytes + loaded,
            total: progressMeta.totalBytes,
            message:
              phase === "verifying"
                ? `Verifying SHA-256 for ${asset.filename}...`
                : `Downloading ${asset.filename} (${progressMeta.index}/${progressMeta.totalAssets})...`,
            fromCache: false,
          });
        },
      },
    );

    if (options.strictSha256 && asset.sha256) {
      this.verifiedCacheKeys.add(cacheKey);
    }
    if (staged.fromCache) {
      options.onProgress?.({
        phase: "downloading",
        loaded: progressMeta.completedBytes + staged.bytes,
        total: progressMeta.totalBytes,
        message: `Loaded ${asset.filename} from local cache (${progressMeta.index}/${progressMeta.totalAssets})`,
        fromCache: true,
      });
    }
    return staged;
  }

  private async stageAllAssetsInWorker(
    backend: ImageBackend,
    options: SdxsLoadOptions,
    desiredVaeQuality: SdxsVaeQuality,
  ): Promise<{ readonly allFromCache: boolean; readonly totalBytes: number; readonly vaeQuality: SdxsVaeQuality }> {
    await this.ensureWorkerOrtWasmStaged(backend, options);

    const useFullVae = desiredVaeQuality === "hd" && Boolean(options.fullVae);
    const taesdAsset = this.getTaesdAsset();
    const assets: readonly SdxsFullVaeAssetSpec[] = useFullVae && options.fullVae
      ? SDXS_IMAGE_MODEL.assets.map((asset) =>
          asset.key === "vaeDecoder" ? options.fullVae! : asset,
        )
      : SDXS_IMAGE_MODEL.assets;
    let totalBytes = assets.reduce((sum, item) => sum + item.bytes, 0);
    let completedBytes = 0;
    let allFromCache = true;
    let resolvedVaeQuality: SdxsVaeQuality = useFullVae ? "hd" : "fast";

    for (let i = 0; i < assets.length; i += 1) {
      const asset = assets[i];
      if (options.signal?.aborted) {
        throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
      }

      const isFullVaeEntry = useFullVae && options.fullVae && asset === options.fullVae;
      try {
        const staged = await this.stageSingleAssetInWorker(asset, options, {
          index: i + 1,
          totalAssets: assets.length,
          completedBytes,
          totalBytes,
        });
        if (!staged.fromCache) {
          allFromCache = false;
        }
        completedBytes += staged.bytes;
        if (isFullVaeEntry) {
          this.stagedFullVaeCacheKey = getCacheFileName(asset);
        } else if (asset.key === "vaeDecoder") {
          this.stagedTaesdReady = true;
        }
      } catch (error) {
        if (options.signal?.aborted || !isFullVaeEntry) {
          throw error;
        }
        // Graceful fallback from Full VAE to TAESD when HD VAE fails to stage.
        totalBytes = totalBytes - asset.bytes + taesdAsset.bytes;
        const fallbackStaged = await this.stageSingleAssetInWorker(taesdAsset, options, {
          index: i + 1,
          totalAssets: assets.length,
          completedBytes,
          totalBytes,
        });
        if (!fallbackStaged.fromCache) {
          allFromCache = false;
        }
        completedBytes += fallbackStaged.bytes;
        this.stagedTaesdReady = true;
        this.stagedFullVaeCacheKey = null;
        resolvedVaeQuality = "fast";
      }
    }

    if (!this.tokenizer) {
      const opfsDir = await openOpfsCacheDir();
      if (!opfsDir) {
        throw new Error("OPFS cache directory is unavailable after staging.");
      }
      const vocabAsset = assets.find((a) => a.key === "vocab");
      const mergesAsset = assets.find((a) => a.key === "merges");
      if (!vocabAsset || !mergesAsset) {
        throw new Error("Missing CLIP tokenizer asset definitions.");
      }
      const vocabFile = await (await opfsDir.getFileHandle(getCacheFileName(vocabAsset))).getFile();
      const mergesFile = await (
        await opfsDir.getFileHandle(getCacheFileName(mergesAsset))
      ).getFile();
      const vocabJson = JSON.parse(await vocabFile.text()) as Record<string, number>;
      const mergesText = await mergesFile.text();
      this.tokenizer = new ClipTokenizer(vocabJson, mergesText);
    }

    this.activeVaeQuality = resolvedVaeQuality;
    this.stagedReady = true;
    this.workerStagedMode = true;
    return { allFromCache, totalBytes, vaeQuality: resolvedVaeQuality };
  }

  private async fetchOrReadAsset(options: {
    readonly asset: SdxsFullVaeAssetSpec;
    readonly index: number;
    readonly totalAssets: number;
    readonly completedBytes: number;
    readonly totalBytes: number;
    readonly primaryGateway: string;
    readonly fallbackGateway: string;
    readonly preferLocal: boolean;
    readonly strictSha256: boolean;
    readonly signal?: AbortSignal;
    readonly onProgress?: (event: ImageLoadProgress) => void;
  }): Promise<{ readonly bytes: Uint8Array<ArrayBuffer>; readonly fromCache: boolean }> {
    const { asset } = options;
    const cacheKey = getCacheFileName(asset);
    const cached = await readCachedAssetBytes(cacheKey, asset.bytes);

    if (cached) {
      if (options.strictSha256 && asset.sha256 && !this.verifiedCacheKeys.has(cacheKey)) {
        options.onProgress?.({
          phase: "verifying",
          loaded: options.completedBytes + cached.byteLength,
          total: options.totalBytes,
          message: `Verifying cached ${asset.filename} (${options.index}/${options.totalAssets})...`,
          fromCache: true,
        });
        const actualHash = await computeSha256Hex(cached.buffer);
        if (actualHash === asset.sha256.toLowerCase()) {
          this.verifiedCacheKeys.add(cacheKey);
          return { bytes: cached, fromCache: true };
        }
      } else {
        options.onProgress?.({
          phase: "downloading",
          loaded: options.completedBytes + cached.byteLength,
          total: options.totalBytes,
          message: `Loaded ${asset.filename} from local cache (${options.index}/${options.totalAssets})`,
          fromCache: true,
        });
        return { bytes: cached, fromCache: true };
      }
    }

    const candidates = resolveSdxsAssetUrls(asset, {
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      preferLocal: options.preferLocal,
    });
    if (candidates.length === 0) {
      throw new Error(`No downloadable source configured for ${asset.filename}.`);
    }

    let lastError: unknown = null;
    for (const candidate of candidates) {
      try {
        const bytes = await fetchStreamedBytes(
          candidate,
          asset.bytes,
          (chunkLoaded) => {
            options.onProgress?.({
              phase: "downloading",
              loaded: options.completedBytes + chunkLoaded,
              total: options.totalBytes,
              message: `Downloading ${asset.filename} (${options.index}/${options.totalAssets})...`,
              fromCache: false,
            });
          },
          options.signal,
        );

        if (options.signal?.aborted) {
          throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
        }

        if (options.strictSha256 && asset.sha256) {
          options.onProgress?.({
            phase: "verifying",
            loaded: options.completedBytes + bytes.byteLength,
            total: options.totalBytes,
            message: `Verifying SHA-256 for ${asset.filename}...`,
            fromCache: false,
          });
          const actualHash = await computeSha256Hex(bytes.buffer);
          if (actualHash !== asset.sha256.toLowerCase()) {
            throw new Error(
              `SHA-256 mismatch for ${asset.filename}: expected ${asset.sha256.slice(0, 12)}..., got ${actualHash.slice(0, 12)}...`,
            );
          }
          this.verifiedCacheKeys.add(cacheKey);
        }

        await writeCachedAssetBytes(cacheKey, bytes);
        return { bytes, fromCache: false };
      } catch (error) {
        if (options.signal?.aborted) throw error;
        lastError = pickCandidateError(lastError, error);
      }
    }

    throw lastError instanceof Error
      ? lastError
      : new Error(`Failed to download ${asset.filename}.`);
  }

  private async createAssetSession(
    ort: OrtWebgpuModule,
    asset: SdxsFullVaeAssetSpec,
    backend: ImageBackend,
    options: SdxsLoadOptions,
    emitProgress = false,
  ): Promise<{ readonly session: OrtSession; readonly fromCache: boolean }> {
    const { bytes, fromCache } = await this.fetchOrReadAsset({
      asset,
      index: 1,
      totalAssets: 1,
      completedBytes: 0,
      totalBytes: asset.bytes,
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      preferLocal: options.preferLocal,
      strictSha256: options.strictSha256,
      signal: options.signal,
      onProgress: emitProgress ? options.onProgress : undefined,
    });
    if (emitProgress) {
      options.onProgress?.({
        phase: "initializing",
        loaded: bytes.byteLength,
        total: asset.bytes,
        message: `Initializing ${asset.label} on ${backend === "webgpu" ? "WebGPU" : "WASM CPU"}...`,
        fromCache,
        backend,
      });
    }
    const session = await ort.InferenceSession.create(bytes, this.createSessionOptions(backend));
    return { session, fromCache };
  }

  private async createStageSession(
    ort: OrtWebgpuModule,
    assetKey: "textEncoder" | "unet",
    backend: ImageBackend,
    options: SdxsLoadOptions,
  ): Promise<OrtSession> {
    const asset = SDXS_IMAGE_MODEL.assets.find((item) => item.key === assetKey);
    if (!asset) {
      throw new Error(`Missing SDXS asset definition for ${assetKey}.`);
    }
    const { session } = await this.createAssetSession(ort, asset, backend, options, false);
    return session;
  }

  private async buildSessions(
    ort: OrtWebgpuModule,
    backend: ImageBackend,
    options: SdxsLoadOptions,
    desiredVaeQuality: SdxsVaeQuality,
  ): Promise<{ readonly allFromCache: boolean; readonly totalBytes: number; readonly vaeQuality: SdxsVaeQuality }> {
    const useFullVae = desiredVaeQuality === "hd" && Boolean(options.fullVae);
    const taesdAsset = this.getTaesdAsset();
    const assets: readonly SdxsFullVaeAssetSpec[] = useFullVae && options.fullVae
      ? SDXS_IMAGE_MODEL.assets.map((asset) =>
          asset.key === "vaeDecoder" ? options.fullVae! : asset,
        )
      : SDXS_IMAGE_MODEL.assets;
    let totalBytes = assets.reduce((sum, item) => sum + item.bytes, 0);
    const sessOpts = this.createSessionOptions(backend);

    let completedBytes = 0;
    let allFromCache = true;
    let resolvedVaeQuality: SdxsVaeQuality = useFullVae ? "hd" : "fast";
    let vocabJson: Record<string, number> | null = null;
    let mergesText: string | null = null;

    for (let i = 0; i < assets.length; i += 1) {
      const asset = assets[i];
      if (options.signal?.aborted) {
        throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
      }

      if ((asset.key === "vocab" || asset.key === "merges") && this.tokenizer) {
        completedBytes += asset.bytes;
        continue;
      }

      const isFullVaeEntry = useFullVae && options.fullVae && asset === options.fullVae;

      // In mobile low-RAM mode fallback (when Workers are unavailable), stage large models on disk
      // instead of holding multiple large ONNX sessions in RAM simultaneously.
      const deferSession =
        this.lowMemoryMode &&
        (asset.key === "textEncoder" || asset.key === "unet" || isFullVaeEntry);
      if (
        deferSession &&
        (!options.strictSha256 || this.verifiedCacheKeys.has(getCacheFileName(asset))) &&
        (await hasCachedAssetBytes(getCacheFileName(asset), asset.bytes))
      ) {
        completedBytes += asset.bytes;
        if (isFullVaeEntry) {
          this.stagedFullVaeCacheKey = getCacheFileName(asset);
        }
        options.onProgress?.({
          phase: "downloading",
          loaded: completedBytes,
          total: totalBytes,
          message: `Loaded ${asset.filename} from local cache (${i + 1}/${assets.length})`,
          fromCache: true,
        });
        continue;
      }

      try {
        const { bytes, fromCache } = await this.fetchOrReadAsset({
          asset,
          index: i + 1,
          totalAssets: assets.length,
          completedBytes,
          totalBytes,
          primaryGateway: options.primaryGateway,
          fallbackGateway: options.fallbackGateway,
          preferLocal: options.preferLocal,
          strictSha256: options.strictSha256,
          signal: options.signal,
          onProgress: options.onProgress,
        });

        if (!fromCache) {
          allFromCache = false;
        }
        completedBytes += bytes.byteLength;

        if (asset.key === "vocab") {
          vocabJson = JSON.parse(new TextDecoder("utf-8").decode(bytes)) as Record<string, number>;
        } else if (asset.key === "merges") {
          mergesText = new TextDecoder("utf-8").decode(bytes);
          if (vocabJson) {
            this.tokenizer = new ClipTokenizer(vocabJson, mergesText);
            vocabJson = null;
            mergesText = null;
          }
        } else if (deferSession) {
          if (isFullVaeEntry) {
            this.stagedFullVaeCacheKey = getCacheFileName(asset);
          }
        } else {
          options.onProgress?.({
            phase: "initializing",
            loaded: completedBytes,
            total: totalBytes,
            message: `Initializing ${asset.label} on ${backend === "webgpu" ? "WebGPU" : "WASM CPU"}...`,
            fromCache: allFromCache,
            backend,
          });
          const session = await ort.InferenceSession.create(bytes, sessOpts);
          if (asset.key === "textEncoder") {
            this.textEncoder = session;
          } else if (asset.key === "unet") {
            this.unet = session;
          } else if (isFullVaeEntry) {
            this.fullVaeDecoder = session;
            this.fullVaeCacheKey = getCacheFileName(asset);
          } else {
            this.vaeDecoder = session;
          }
        }
      } catch (error) {
        if (options.signal?.aborted || !isFullVaeEntry) {
          throw error;
        }
        // Graceful fallback from Full VAE to TAESD when HD VAE cannot be fetched or initialized.
        totalBytes = totalBytes - asset.bytes + taesdAsset.bytes;
        const { bytes: fallbackBytes, fromCache: fallbackCached } = await this.fetchOrReadAsset({
          asset: taesdAsset,
          index: i + 1,
          totalAssets: assets.length,
          completedBytes,
          totalBytes,
          primaryGateway: options.primaryGateway,
          fallbackGateway: options.fallbackGateway,
          preferLocal: options.preferLocal,
          strictSha256: options.strictSha256,
          signal: options.signal,
          onProgress: options.onProgress,
        });
        if (!fallbackCached) {
          allFromCache = false;
        }
        completedBytes += fallbackBytes.byteLength;
        options.onProgress?.({
          phase: "initializing",
          loaded: completedBytes,
          total: totalBytes,
          message: `Initializing ${taesdAsset.label} on ${backend === "webgpu" ? "WebGPU" : "WASM CPU"}...`,
          fromCache: allFromCache,
          backend,
        });
        this.vaeDecoder = await ort.InferenceSession.create(fallbackBytes, sessOpts);
        this.fullVaeDecoder = null;
        this.fullVaeCacheKey = null;
        this.stagedFullVaeCacheKey = null;
        resolvedVaeQuality = "fast";
      }
    }

    if (!this.tokenizer && vocabJson && mergesText) {
      this.tokenizer = new ClipTokenizer(vocabJson, mergesText);
    }

    if (this.lowMemoryMode) {
      this.stagedReady = true;
    }

    this.activeVaeQuality = resolvedVaeQuality;
    return { allFromCache, totalBytes, vaeQuality: resolvedVaeQuality };
  }

  public async load(
    options: SdxsLoadOptions,
  ): Promise<{
    readonly backend: ImageBackend;
    readonly fromCache: boolean;
    readonly vaeQuality: SdxsVaeQuality;
  }> {
    if (this.isLoaded() && this.activeBackend) {
      const backend = this.activeBackend;
      const desiredVaeQuality = resolveSdxsVaeQuality({
        requested: options.vaeQuality,
        fullVae: options.fullVae,
        preferLocal: options.preferLocal,
        backend,
        lowMemory: this.lowMemoryMode,
      });

      if (desiredVaeQuality === "hd" && options.fullVae) {
        const fullKey = getCacheFileName(options.fullVae);
        if (this.lowMemoryMode && this.workerStagedMode) {
          if (this.stagedFullVaeCacheKey !== fullKey) {
            try {
              const staged = await this.stageSingleAssetInWorker(options.fullVae, options, {
                index: 1,
                totalAssets: 1,
                completedBytes: 0,
                totalBytes: options.fullVae.bytes,
              });
              this.stagedFullVaeCacheKey = fullKey;
              this.activeVaeQuality = "hd";
              return { backend, fromCache: staged.fromCache, vaeQuality: "hd" };
            } catch (error) {
              if (options.signal?.aborted) throw error;
              this.activeVaeQuality = "fast";
              return { backend, fromCache: true, vaeQuality: "fast" };
            }
          }
          this.activeVaeQuality = "hd";
          return { backend, fromCache: true, vaeQuality: "hd" };
        }

        if (!this.lowMemoryMode && this.ort && (!this.fullVaeDecoder || this.fullVaeCacheKey !== fullKey)) {
          try {
            const { session, fromCache } = await this.createAssetSession(
              this.ort,
              options.fullVae,
              backend,
              options,
              true,
            );
            const prev = this.fullVaeDecoder;
            this.fullVaeDecoder = session;
            this.fullVaeCacheKey = fullKey;
            this.activeVaeQuality = "hd";
            if (prev) {
              await prev.release().catch(() => {});
            }
            return { backend, fromCache, vaeQuality: "hd" };
          } catch (error) {
            if (options.signal?.aborted) throw error;
            this.activeVaeQuality = "fast";
            return { backend, fromCache: true, vaeQuality: "fast" };
          }
        }
        this.activeVaeQuality = "hd";
        return { backend, fromCache: true, vaeQuality: "hd" };
      }

      // Requested "fast" TAESD on an already-loaded engine
      if (this.lowMemoryMode && this.workerStagedMode) {
        if (!this.stagedTaesdReady) {
          const taesdAsset = this.getTaesdAsset();
          const staged = await this.stageSingleAssetInWorker(taesdAsset, options, {
            index: 1,
            totalAssets: 1,
            completedBytes: 0,
            totalBytes: taesdAsset.bytes,
          });
          this.stagedTaesdReady = true;
          this.activeVaeQuality = "fast";
          return { backend, fromCache: staged.fromCache, vaeQuality: "fast" };
        }
      } else if (this.ort && !this.vaeDecoder) {
        const taesdAsset = this.getTaesdAsset();
        const { session, fromCache } = await this.createAssetSession(
          this.ort,
          taesdAsset,
          backend,
          options,
          true,
        );
        this.vaeDecoder = session;
        this.activeVaeQuality = "fast";
        return { backend, fromCache, vaeQuality: "fast" };
      }

      this.activeVaeQuality = "fast";
      return { backend, fromCache: true, vaeQuality: "fast" };
    }

    this.lowMemoryMode = shouldUseLowMemoryStaging();

    options.onProgress?.({
      phase: "checking",
      loaded: 0,
      total: SDXS_IMAGE_MODEL.totalBytes,
      message: "Checking WebGPU support and local cache...",
      fromCache: false,
    });

    const capability = await probeImageBackendCapability();
    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    // Mobile / low-RAM path: range-chunked OPFS SyncAccessHandle staging + on-the-fly ONNX
    // protobuf external-data splitting & JIT reorder inside ephemeral Workers (0 ORT heap in main thread!).
    if (this.lowMemoryMode && canUseWorkerOpfsStaging()) {
      await this.unload();
      const backend = capability.preferred;
      const desiredVaeQuality = resolveSdxsVaeQuality({
        requested: options.vaeQuality,
        fullVae: options.fullVae,
        preferLocal: options.preferLocal,
        backend,
        lowMemory: true,
      });
      const { allFromCache, totalBytes, vaeQuality } = await this.stageAllAssetsInWorker(
        backend,
        options,
        desiredVaeQuality,
      );
      if (options.signal?.aborted) {
        await this.unload();
        throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
      }
      this.activeBackend = backend;
      const vaeSuffix = vaeQuality === "hd" ? " · HD VAE" : "";
      options.onProgress?.({
        phase: "ready",
        loaded: totalBytes,
        total: totalBytes,
        message: allFromCache
          ? `SDXS-512 ready from cache (${backend === "webgpu" ? "WebGPU" : "WASM CPU"}${vaeSuffix}).`
          : `SDXS-512 ready (${backend === "webgpu" ? "WebGPU" : "WASM CPU"}${vaeSuffix}).`,
        fromCache: allFromCache,
        backend,
      });
      return { backend, fromCache: allFromCache, vaeQuality };
    }

    const ort = await this.ensureOrt({
      backend: capability.preferred,
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      wasmThreads: capability.wasmThreads,
      strictSha256: options.strictSha256,
      signal: options.signal,
      onProgress: options.onProgress,
    });

    const backendsToTry: ImageBackend[] =
      capability.preferred === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

    let lastError: unknown = null;
    for (const backend of backendsToTry) {
      try {
        await this.unload();
        const desiredVaeQuality = resolveSdxsVaeQuality({
          requested: options.vaeQuality,
          fullVae: options.fullVae,
          preferLocal: options.preferLocal,
          backend,
          lowMemory: this.lowMemoryMode,
        });
        const { allFromCache, totalBytes, vaeQuality } = await this.buildSessions(
          ort,
          backend,
          options,
          desiredVaeQuality,
        );
        if (options.signal?.aborted) {
          await this.unload();
          throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
        }
        this.activeBackend = backend;
        const vaeSuffix = vaeQuality === "hd" ? " · HD VAE" : "";
        options.onProgress?.({
          phase: "ready",
          loaded: totalBytes,
          total: totalBytes,
          message: allFromCache
            ? `SDXS-512 ready from cache (${backend === "webgpu" ? "WebGPU" : "WASM CPU"}${vaeSuffix}).`
            : `SDXS-512 ready (${backend === "webgpu" ? "WebGPU" : "WASM CPU"}${vaeSuffix}).`,
          fromCache: allFromCache,
          backend,
        });
        return { backend, fromCache: allFromCache, vaeQuality };
      } catch (error) {
        await this.unload();
        if (options.signal?.aborted) throw error;
        lastError = error;
      }
    }

    throw lastError instanceof Error
      ? lastError
      : new Error("Failed to initialize SDXS-512 DreamShaper sessions.");
  }

  public async generate(options: SdxsGenerateOptions): Promise<SdxsGenerateResult> {
    if (!this.isLoaded()) {
      await this.load(options);
    }

    if (this.lowMemoryMode && this.workerStagedMode) {
      const initialBackend = this.activeBackend ?? "wasm";
      try {
        return await this.runWorkerInference(initialBackend, options);
      } catch (error) {
        if (options.signal?.aborted) throw error;
        if (initialBackend === "webgpu") {
          this.activeBackend = "wasm";
          return await this.runWorkerInference("wasm", options);
        }
        throw error;
      }
    }

    try {
      return await this.runInference(options);
    } catch (error) {
      if (options.signal?.aborted) throw error;
      // If WebGPU fails mid-inference (e.g. shader compilation or device lost), fall back cleanly to WASM.
      if (this.activeBackend === "webgpu" && this.ort) {
        await this.unload();
        const fallbackVaeQuality = resolveSdxsVaeQuality({
          requested: options.vaeQuality,
          fullVae: options.fullVae,
          preferLocal: options.preferLocal,
          backend: "wasm",
          lowMemory: this.lowMemoryMode,
        });
        await this.buildSessions(this.ort, "wasm", options, fallbackVaeQuality);
        this.activeBackend = "wasm";
        return await this.runInference(options);
      }
      throw error;
    }
  }

  private async runWorkerInference(
    backend: ImageBackend,
    options: SdxsGenerateOptions,
  ): Promise<SdxsGenerateResult> {
    if (!this.tokenizer) {
      throw new Error("SDXS-512 tokenizer is not loaded.");
    }

    const { ortUrls, wasmOpfsFileName } = await this.ensureWorkerOrtWasmStaged(backend, options);

    const textAsset = SDXS_IMAGE_MODEL.assets.find((item) => item.key === "textEncoder");
    const unetAsset = SDXS_IMAGE_MODEL.assets.find((item) => item.key === "unet");
    const vaeAsset = this.getTaesdAsset();
    if (!textAsset || !unetAsset) {
      throw new Error("Missing SDXS-512 model asset definitions.");
    }

    const textSplit = getSplitAssetNames(textAsset);
    const unetSplit = getSplitAssetNames(unetAsset);
    const taesdCacheName = getCacheFileName(vaeAsset);

    const startedAt = performance.now();
    const inputIds = this.tokenizer.encode(options.prompt);
    const initialNoise = generateGaussianLatents(SDXS_LATENT_COUNT, options.seed, SDXS_SIGMA);
    const scaledSample = new Float32Array(SDXS_LATENT_COUNT);
    for (let i = 0; i < SDXS_LATENT_COUNT; i += 1) {
      scaledSample[i] = initialNoise[i] * SDXS_INV_SQRT_SIGMA2_P1;
    }

    // Stage 1: Ephemeral CLIP Worker (terminates immediately after returning ~236 KB embeddings)
    const clipIdsBuf = inputIds.slice().buffer;
    const clipOut = await runEphemeralInferenceWorker(
      {
        type: "run-stage",
        stage: "clip",
        backend,
        ortVariant: ortUrls.variant,
        mjsUrl: ortUrls.mjsUrl,
        wasmUrl: wasmOpfsFileName ? undefined : ortUrls.wasmUrl,
        wasmOpfsFileName,
        opfsDirName: CACHE_NAMESPACE,
        modelOpfsName: textSplit.jitFilename,
        extDataPath: textSplit.dataFilename,
        extDataOpfsName: textSplit.dataFilename,
        graphOpt: "disabled",
        feeds: {
          input_ids: { type: "int64", buffer: clipIdsBuf, dims: [1, 77] },
        },
      },
      [clipIdsBuf],
      options.signal,
    );

    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    // Stage 2: Ephemeral UNet Worker (terminates immediately after returning 64 KB predicted eps)
    const sampleBuf = scaledSample.slice().buffer;
    const timestepBuf = new Float32Array([SDXS_TIMESTEP]).buffer;
    const hiddenBuf = clipOut.data.slice().buffer;
    const unetOut = await runEphemeralInferenceWorker(
      {
        type: "run-stage",
        stage: "unet",
        backend,
        ortVariant: ortUrls.variant,
        mjsUrl: ortUrls.mjsUrl,
        wasmUrl: wasmOpfsFileName ? undefined : ortUrls.wasmUrl,
        wasmOpfsFileName,
        opfsDirName: CACHE_NAMESPACE,
        modelOpfsName: unetSplit.jitFilename,
        extDataPath: unetSplit.dataFilename,
        extDataOpfsName: unetSplit.dataFilename,
        graphOpt: "disabled",
        feeds: {
          sample: {
            type: "float32",
            buffer: sampleBuf,
            dims: [1, SDXS_LATENT_CHANNELS, SDXS_LATENT_SIZE, SDXS_LATENT_SIZE],
          },
          timestep: { type: "float32", buffer: timestepBuf, dims: [1] },
          encoder_hidden_states: {
            type: "float32",
            buffer: hiddenBuf,
            dims: [...clipOut.dims],
          },
        },
      },
      [sampleBuf, timestepBuf, hiddenBuf],
      options.signal,
    );

    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const x0 = computeSdxsEulerStep(initialNoise, unetOut.data, SDXS_SIGMA);

    // Stage 3: Ephemeral VAE Worker (CLIP and UNet workers are already terminated!)
    const desiredVaeQuality = resolveSdxsVaeQuality({
      requested: options.vaeQuality,
      fullVae: options.fullVae,
      preferLocal: options.preferLocal,
      backend,
      lowMemory: true,
    });

    let vaeData: Float32Array | null = null;
    let actualVaeQuality: SdxsVaeQuality = "fast";

    if (desiredVaeQuality === "hd" && options.fullVae) {
      const fullVaeCacheName = getCacheFileName(options.fullVae);
      try {
        if (this.stagedFullVaeCacheKey !== fullVaeCacheName) {
          await this.stageSingleAssetInWorker(options.fullVae, options, {
            index: 1,
            totalAssets: 1,
            completedBytes: 0,
            totalBytes: options.fullVae.bytes,
          });
          this.stagedFullVaeCacheKey = fullVaeCacheName;
        }
        const scaledLatents = scaleLatentsForFullVae(x0, SDXS_FULL_VAE_SCALING_FACTOR);
        const fullLatentBuf = scaledLatents.buffer as ArrayBuffer;
        const fullVaeOut = await runEphemeralInferenceWorker(
          {
            type: "run-stage",
            stage: "vae",
            backend,
            ortVariant: ortUrls.variant,
            mjsUrl: ortUrls.mjsUrl,
            wasmUrl: wasmOpfsFileName ? undefined : ortUrls.wasmUrl,
            wasmOpfsFileName,
            opfsDirName: CACHE_NAMESPACE,
            modelOpfsName: fullVaeCacheName,
            graphOpt: "all",
            preferredOutputName: "sample",
            feeds: {
              latent_sample: {
                type: "float32",
                buffer: fullLatentBuf,
                dims: [1, SDXS_LATENT_CHANNELS, SDXS_LATENT_SIZE, SDXS_LATENT_SIZE],
              },
            },
          },
          [fullLatentBuf],
          options.signal,
        );
        vaeData = fullVaeOut.data;
        actualVaeQuality = "hd";
      } catch (error) {
        if (options.signal?.aborted) throw error;
        // Graceful fallback to TAESD fast decoder if Full VAE fails on this device.
        vaeData = null;
      }
    }

    if (!vaeData) {
      if (!this.stagedTaesdReady) {
        await this.stageSingleAssetInWorker(vaeAsset, options, {
          index: 1,
          totalAssets: 1,
          completedBytes: 0,
          totalBytes: vaeAsset.bytes,
        });
        this.stagedTaesdReady = true;
      }
      const latentBuf = x0.slice().buffer;
      const vaeOut = await runEphemeralInferenceWorker(
        {
          type: "run-stage",
          stage: "vae",
          backend,
          ortVariant: ortUrls.variant,
          mjsUrl: ortUrls.mjsUrl,
          wasmUrl: wasmOpfsFileName ? undefined : ortUrls.wasmUrl,
          wasmOpfsFileName,
          opfsDirName: CACHE_NAMESPACE,
          modelOpfsName: taesdCacheName,
          graphOpt: "all",
          feeds: {
            latent: {
              type: "float32",
              buffer: latentBuf,
              dims: [1, SDXS_LATENT_CHANNELS, SDXS_LATENT_SIZE, SDXS_LATENT_SIZE],
            },
          },
        },
        [latentBuf],
        options.signal,
      );
      vaeData = vaeOut.data;
      actualVaeQuality = "fast";
    }

    this.activeVaeQuality = actualVaeQuality;
    const rgba = nchwFloatToRgba(vaeData, SDXS_IMAGE_SIZE, SDXS_IMAGE_SIZE);
    const blob = await rgbaToPngBlob(rgba, SDXS_IMAGE_SIZE, SDXS_IMAGE_SIZE);

    return {
      blob,
      prompt: options.prompt,
      seed: options.seed,
      backend,
      elapsedMs: Math.max(1, Math.round(performance.now() - startedAt)),
      vaeQuality: actualVaeQuality,
      width: SDXS_IMAGE_SIZE,
      height: SDXS_IMAGE_SIZE,
    };
  }

  private async runTextAndUnetDesktop(
    ort: OrtWebgpuModule,
    inputIds: BigInt64Array,
    initialNoise: Float32Array,
    scaledSample: Float32Array,
    runOpts: import("onnxruntime-web/webgpu").InferenceSession.RunOptions,
  ): Promise<Float32Array> {
    if (!this.textEncoder || !this.unet) {
      throw new Error("SDXS-512 sessions are not loaded.");
    }
    const clipInput = new ort.Tensor("int64", inputIds, [1, 77]);
    let clipOut: Record<string, OrtTensor> | null = null;
    let sampleTensor: OrtTensor | null = null;
    let timestepTensor: OrtTensor | null = null;
    let unetOut: Record<string, OrtTensor> | null = null;

    try {
      clipOut = await this.textEncoder.run({ input_ids: clipInput }, runOpts);
      sampleTensor = new ort.Tensor("float32", scaledSample, [
        1,
        SDXS_LATENT_CHANNELS,
        SDXS_LATENT_SIZE,
        SDXS_LATENT_SIZE,
      ]);
      timestepTensor = new ort.Tensor("float32", new Float32Array([SDXS_TIMESTEP]), [1]);
      unetOut = await this.unet.run(
        {
          sample: sampleTensor,
          timestep: timestepTensor,
          encoder_hidden_states: clipOut.last_hidden_state,
        },
        runOpts,
      );
      return computeSdxsEulerStep(initialNoise, unetOut.out_sample.data as Float32Array, SDXS_SIGMA);
    } finally {
      disposeTensorSafe(clipInput);
      disposeTensorSafe(clipOut?.last_hidden_state);
      disposeTensorSafe(sampleTensor);
      disposeTensorSafe(timestepTensor);
      disposeTensorSafe(unetOut?.out_sample);
    }
  }

  private async runTextAndUnetSequential(
    ort: OrtWebgpuModule,
    backend: ImageBackend,
    inputIds: BigInt64Array,
    initialNoise: Float32Array,
    scaledSample: Float32Array,
    runOpts: import("onnxruntime-web/webgpu").InferenceSession.RunOptions,
    options: SdxsLoadOptions,
  ): Promise<Float32Array> {
    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    // Stage 1: load CLIP text encoder (124 MB) from OPFS/Cache, copy ~236 KB embeddings, release immediately.
    let hiddenData: Float32Array;
    let hiddenDims: number[];
    const textSession = await this.createStageSession(ort, "textEncoder", backend, options);
    let clipInput: OrtTensor | null = null;
    let clipOut: Record<string, OrtTensor> | null = null;
    try {
      clipInput = new ort.Tensor("int64", inputIds, [1, 77]);
      clipOut = await textSession.run({ input_ids: clipInput }, runOpts);
      hiddenDims = [...clipOut.last_hidden_state.dims];
      hiddenData = new Float32Array(clipOut.last_hidden_state.data as Float32Array);
    } finally {
      disposeTensorSafe(clipInput);
      disposeTensorSafe(clipOut?.last_hidden_state);
      await textSession.release().catch(() => {});
    }

    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    // Stage 2: load 1-step UNet (317 MB) from OPFS/Cache, copy 64 KB output, release immediately.
    let epsData: Float32Array;
    const unetSession = await this.createStageSession(ort, "unet", backend, options);
    let sampleTensor: OrtTensor | null = null;
    let timestepTensor: OrtTensor | null = null;
    let hiddenTensor: OrtTensor | null = null;
    let unetOut: Record<string, OrtTensor> | null = null;
    try {
      sampleTensor = new ort.Tensor("float32", scaledSample, [
        1,
        SDXS_LATENT_CHANNELS,
        SDXS_LATENT_SIZE,
        SDXS_LATENT_SIZE,
      ]);
      timestepTensor = new ort.Tensor("float32", new Float32Array([SDXS_TIMESTEP]), [1]);
      hiddenTensor = new ort.Tensor("float32", hiddenData, hiddenDims);
      unetOut = await unetSession.run(
        {
          sample: sampleTensor,
          timestep: timestepTensor,
          encoder_hidden_states: hiddenTensor,
        },
        runOpts,
      );
      epsData = new Float32Array(unetOut.out_sample.data as Float32Array);
    } finally {
      disposeTensorSafe(sampleTensor);
      disposeTensorSafe(timestepTensor);
      disposeTensorSafe(hiddenTensor);
      disposeTensorSafe(unetOut?.out_sample);
      await unetSession.release().catch(() => {});
    }

    return computeSdxsEulerStep(initialNoise, epsData, SDXS_SIGMA);
  }

  private async decodeWithFullVaeSession(
    ort: OrtWebgpuModule,
    session: OrtSession,
    x0: Float32Array,
    runOpts: import("onnxruntime-web/webgpu").InferenceSession.RunOptions,
  ): Promise<Uint8ClampedArray<ArrayBuffer>> {
    const scaledLatents = scaleLatentsForFullVae(x0, SDXS_FULL_VAE_SCALING_FACTOR);
    const inputName = session.inputNames?.[0] ?? "latent_sample";
    let latentTensor: OrtTensor | null = null;
    let vaeOut: Record<string, OrtTensor> | null = null;
    try {
      latentTensor = new ort.Tensor("float32", scaledLatents, [
        1,
        SDXS_LATENT_CHANNELS,
        SDXS_LATENT_SIZE,
        SDXS_LATENT_SIZE,
      ]);
      vaeOut = await session.run({ [inputName]: latentTensor }, runOpts);
      const outTensor = vaeOut.sample ?? Object.values(vaeOut)[0];
      return nchwFloatToRgba(outTensor.data as Float32Array, SDXS_IMAGE_SIZE, SDXS_IMAGE_SIZE);
    } finally {
      disposeTensorSafe(latentTensor);
      if (vaeOut) {
        for (const tensor of Object.values(vaeOut)) {
          disposeTensorSafe(tensor);
        }
      }
    }
  }

  private async runInference(options: SdxsGenerateOptions): Promise<SdxsGenerateResult> {
    if (!this.ort || !this.tokenizer || !this.activeBackend) {
      throw new Error("SDXS-512 sessions are not loaded.");
    }

    const ort = this.ort;
    const backend = this.activeBackend;
    const startedAt = performance.now();
    const inputIds = this.tokenizer.encode(options.prompt);
    const initialNoise = generateGaussianLatents(SDXS_LATENT_COUNT, options.seed, SDXS_SIGMA);
    const scaledSample = new Float32Array(SDXS_LATENT_COUNT);
    for (let i = 0; i < SDXS_LATENT_COUNT; i += 1) {
      scaledSample[i] = initialNoise[i] * SDXS_INV_SQRT_SIGMA2_P1;
    }

    const runOpts: import("onnxruntime-web/webgpu").InferenceSession.RunOptions = {
      logSeverityLevel: 3,
    };

    const x0 = this.lowMemoryMode
      ? await this.runTextAndUnetSequential(
          ort,
          backend,
          inputIds,
          initialNoise,
          scaledSample,
          runOpts,
          options,
        )
      : await this.runTextAndUnetDesktop(ort, inputIds, initialNoise, scaledSample, runOpts);

    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const desiredVaeQuality = resolveSdxsVaeQuality({
      requested: options.vaeQuality,
      fullVae: options.fullVae,
      preferLocal: options.preferLocal,
      backend,
      lowMemory: this.lowMemoryMode,
    });

    let rgba: Uint8ClampedArray<ArrayBuffer> | null = null;
    let actualVaeQuality: SdxsVaeQuality = "fast";

    if (desiredVaeQuality === "hd" && options.fullVae) {
      const fullKey = getCacheFileName(options.fullVae);
      if (this.lowMemoryMode) {
        // Low-RAM non-worker fallback: create Full VAE session only after CLIP and UNet are released, then release it.
        let ephemeralFullVae: OrtSession | null = null;
        try {
          const { session } = await this.createAssetSession(
            ort,
            options.fullVae,
            backend,
            options,
            false,
          );
          ephemeralFullVae = session;
          this.stagedFullVaeCacheKey = fullKey;
          rgba = await this.decodeWithFullVaeSession(ort, ephemeralFullVae, x0, runOpts);
          actualVaeQuality = "hd";
        } catch (error) {
          if (options.signal?.aborted) throw error;
          rgba = null;
        } finally {
          if (ephemeralFullVae) {
            await ephemeralFullVae.release().catch(() => {});
          }
        }
      } else {
        try {
          if (!this.fullVaeDecoder || this.fullVaeCacheKey !== fullKey) {
            const { session } = await this.createAssetSession(
              ort,
              options.fullVae,
              backend,
              options,
              true,
            );
            const prev = this.fullVaeDecoder;
            this.fullVaeDecoder = session;
            this.fullVaeCacheKey = fullKey;
            if (prev) {
              await prev.release().catch(() => {});
            }
          }
          rgba = await this.decodeWithFullVaeSession(ort, this.fullVaeDecoder, x0, runOpts);
          actualVaeQuality = "hd";
        } catch (error) {
          if (options.signal?.aborted) throw error;
          rgba = null;
        }
      }
    }

    if (!rgba) {
      if (!this.vaeDecoder) {
        const taesdAsset = this.getTaesdAsset();
        const { session } = await this.createAssetSession(ort, taesdAsset, backend, options, true);
        this.vaeDecoder = session;
      }

      let latentTensor: OrtTensor | null = null;
      let vaeOut: Record<string, OrtTensor> | null = null;
      try {
        latentTensor = new ort.Tensor("float32", x0, [
          1,
          SDXS_LATENT_CHANNELS,
          SDXS_LATENT_SIZE,
          SDXS_LATENT_SIZE,
        ]);
        vaeOut = await this.vaeDecoder.run({ latent: latentTensor }, runOpts);

        const imageTensor = vaeOut.image.data as Float32Array;
        rgba = nchwFloatToRgba(imageTensor, SDXS_IMAGE_SIZE, SDXS_IMAGE_SIZE);
        actualVaeQuality = "fast";
      } finally {
        disposeTensorSafe(latentTensor);
        disposeTensorSafe(vaeOut?.image);
      }
    }

    this.activeVaeQuality = actualVaeQuality;
    const blob = await rgbaToPngBlob(rgba, SDXS_IMAGE_SIZE, SDXS_IMAGE_SIZE);

    return {
      blob,
      prompt: options.prompt,
      seed: options.seed,
      backend,
      elapsedMs: Math.max(1, Math.round(performance.now() - startedAt)),
      vaeQuality: actualVaeQuality,
      width: SDXS_IMAGE_SIZE,
      height: SDXS_IMAGE_SIZE,
    };
  }
}

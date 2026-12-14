import { ClipTokenizer } from "./clip-tokenizer.ts";
import {
  DEFAULT_GATEWAY,
  FALLBACK_GATEWAY,
  ORT_ASYNCIFY_WASM_BYTES,
  ORT_WASM_SIG,
  SDXS_IMAGE_MODEL,
  resolveDefaultThreads,
} from "./config.ts";
import { isLoopbackHost, isValidSignature, normalizeBaseUrl } from "./forever-magnet.ts";
import { computeSha256Hex } from "./gguf-verify.ts";
import type { ImageBackend, SdxsAssetSpec } from "./types.ts";

const SDXS_TIMESTEP = 999.0;
export const SDXS_SIGMA = 14.614646911621094;
const SDXS_INV_SQRT_SIGMA2_P1 = 1.0 / Math.sqrt(SDXS_SIGMA * SDXS_SIGMA + 1.0);
const SDXS_IMAGE_SIZE = 512;
const SDXS_LATENT_CHANNELS = 4;
const SDXS_LATENT_SIZE = 64;
const SDXS_LATENT_COUNT = SDXS_LATENT_CHANNELS * SDXS_LATENT_SIZE * SDXS_LATENT_SIZE;

const ORT_MJS_REL_PATH = "./wasm/ort/ort-wasm-simd-threaded.asyncify.mjs";
const ORT_WASM_REL_PATH = "./wasm/ort/ort-wasm-simd-threaded.asyncify.wasm";
const CACHE_NAMESPACE = "weights-sol-sdxs-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";
const MOBILE_UA_RE = /Android|iPhone|iPad|iPod|Mobile|webOS|IEMobile|Opera Mini/i;

type OrtWebgpuModule = typeof import("onnxruntime-web/webgpu");
type OrtSession = import("onnxruntime-web/webgpu").InferenceSession;
type OrtTensor = import("onnxruntime-web/webgpu").Tensor;

interface SdxsLoadOptions {
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly preferLocal: boolean;
  readonly strictSha256: boolean;
  readonly signal?: AbortSignal;
  readonly onProgress?: (event: ImageLoadProgress) => void;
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

function resolveRelativeUrl(relativePath: string, baseURI?: string): string {
  const base =
    baseURI ?? (typeof document !== "undefined" ? document.baseURI : "http://localhost/");
  return new URL(relativePath, base).href;
}

export function resolveOrtWasmUrls(
  options: {
    readonly gateway?: string;
    readonly hostname?: string;
    readonly baseURI?: string;
    readonly ortWasmSig?: string;
  } = {},
): {
  readonly mjsUrl: string;
  readonly wasmUrl: string;
  readonly isRemoteWasm: boolean;
} {
  const hostname =
    options.hostname ?? (typeof window !== "undefined" ? window.location.hostname : "localhost");
  const loopback = isLoopbackHost(hostname);
  const cleanGateway = normalizeBaseUrl(options.gateway || DEFAULT_GATEWAY);
  const sig = (options.ortWasmSig ?? ORT_WASM_SIG).trim();
  const isRemoteWasm = !loopback && isValidSignature(sig);

  return {
    // Always keep the small ~53 KiB Emscripten glue same-origin so COOP/COEP workers load cleanly.
    mjsUrl: resolveRelativeUrl(ORT_MJS_REL_PATH, options.baseURI),
    wasmUrl: isRemoteWasm
      ? `${cleanGateway}/media/${encodeURIComponent(sig)}`
      : resolveRelativeUrl(ORT_WASM_REL_PATH, options.baseURI),
    isRemoteWasm,
  };
}

export function resolveSdxsAssetUrls(
  asset: Pick<SdxsAssetSpec, "localPath" | "sourceSig">,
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
    if (fallback && fallback !== primary) {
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

function getCacheFileName(asset: Pick<SdxsAssetSpec, "filename" | "sha256">): string {
  const prefix = asset.sha256 ? asset.sha256.slice(0, 16).toLowerCase() : "asset";
  const safeName = asset.filename.replace(/[^A-Za-z0-9._-]/g, "_");
  return `${prefix}-${safeName}`;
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

export async function checkSdxsCacheStatus(): Promise<boolean> {
  for (const asset of SDXS_IMAGE_MODEL.assets) {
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

export class SdxsImageEngine {
  private ort: OrtWebgpuModule | null = null;
  private ortConfigured = false;
  private tokenizer: ClipTokenizer | null = null;
  private textEncoder: OrtSession | null = null;
  private unet: OrtSession | null = null;
  private vaeDecoder: OrtSession | null = null;
  private activeBackend: ImageBackend | null = null;
  private lowMemoryMode = false;
  private stagedReady = false;
  private readonly verifiedCacheKeys = new Set<string>();

  public isLoaded(): boolean {
    if (!this.tokenizer || !this.vaeDecoder || !this.activeBackend) {
      return false;
    }
    if (this.lowMemoryMode) {
      return this.stagedReady;
    }
    return Boolean(this.textEncoder && this.unet);
  }

  public async unload(): Promise<void> {
    const sessions = [this.textEncoder, this.unet, this.vaeDecoder];
    this.textEncoder = null;
    this.unet = null;
    this.vaeDecoder = null;
    this.activeBackend = null;
    this.stagedReady = false;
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
    readonly primaryGateway: string;
    readonly fallbackGateway: string;
    readonly wasmThreads: number;
    readonly signal?: AbortSignal;
    readonly onProgress?: (event: ImageLoadProgress) => void;
  }): Promise<OrtWebgpuModule> {
    if (!this.ort) {
      this.ort = await import("onnxruntime-web/webgpu");
    }
    const ort = this.ort;
    if (this.ortConfigured) {
      return ort;
    }

    const ortUrls = resolveOrtWasmUrls({ gateway: options.primaryGateway });
    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads = options.wasmThreads;
    ort.env.logLevel = "error";

    if (ortUrls.isRemoteWasm) {
      const wasmCacheKey = `ort-asyncify-${ORT_WASM_SIG.slice(0, 16)}.wasm`;
      let wasmBytes = await readCachedAssetBytes(wasmCacheKey, ORT_ASYNCIFY_WASM_BYTES);
      if (!wasmBytes) {
        const candidates = [ortUrls.wasmUrl];
        const fallbackUrl = resolveOrtWasmUrls({ gateway: options.fallbackGateway }).wasmUrl;
        if (fallbackUrl !== ortUrls.wasmUrl) {
          candidates.push(fallbackUrl);
        }
        let lastError: unknown = null;
        for (const candidate of candidates) {
          try {
            wasmBytes = await fetchStreamedBytes(
              candidate,
              ORT_ASYNCIFY_WASM_BYTES,
              (loaded) => {
                options.onProgress?.({
                  phase: "downloading",
                  loaded,
                  total: ORT_ASYNCIFY_WASM_BYTES,
                  message: "Downloading ONNX WebAssembly runtime...",
                  fromCache: false,
                });
              },
              options.signal,
            );
            await writeCachedAssetBytes(wasmCacheKey, wasmBytes);
            break;
          } catch (error) {
            if (options.signal?.aborted) throw error;
            lastError = error;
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

  private async fetchOrReadAsset(options: {
    readonly asset: SdxsAssetSpec;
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
        lastError = error;
      }
    }

    throw lastError instanceof Error
      ? lastError
      : new Error(`Failed to download ${asset.filename}.`);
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
    const { bytes } = await this.fetchOrReadAsset({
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
    });
    return ort.InferenceSession.create(bytes, this.createSessionOptions(backend));
  }

  private async buildSessions(
    ort: OrtWebgpuModule,
    backend: ImageBackend,
    options: SdxsLoadOptions,
  ): Promise<{ readonly allFromCache: boolean }> {
    const assets = SDXS_IMAGE_MODEL.assets;
    const totalBytes = SDXS_IMAGE_MODEL.totalBytes;
    const sessOpts = this.createSessionOptions(backend);

    let completedBytes = 0;
    let allFromCache = true;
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

      // In mobile low-RAM mode, stage large models (textEncoder 124 MB, unet 317 MB) on disk/cache
      // instead of holding all 3 ONNX sessions in RAM simultaneously.
      const deferSession =
        this.lowMemoryMode && (asset.key === "textEncoder" || asset.key === "unet");
      if (
        deferSession &&
        (!options.strictSha256 || this.verifiedCacheKeys.has(getCacheFileName(asset))) &&
        (await hasCachedAssetBytes(getCacheFileName(asset), asset.bytes))
      ) {
        completedBytes += asset.bytes;
        options.onProgress?.({
          phase: "downloading",
          loaded: completedBytes,
          total: totalBytes,
          message: `Loaded ${asset.filename} from local cache (${i + 1}/${assets.length})`,
          fromCache: true,
        });
        continue;
      }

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
      } else if (!deferSession) {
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
        } else {
          this.vaeDecoder = session;
        }
      }
    }

    if (!this.tokenizer && vocabJson && mergesText) {
      this.tokenizer = new ClipTokenizer(vocabJson, mergesText);
    }

    if (this.lowMemoryMode) {
      this.stagedReady = true;
    }

    return { allFromCache };
  }

  public async load(
    options: SdxsLoadOptions,
  ): Promise<{ readonly backend: ImageBackend; readonly fromCache: boolean }> {
    if (this.isLoaded() && this.activeBackend) {
      return { backend: this.activeBackend, fromCache: true };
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

    const ort = await this.ensureOrt({
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      wasmThreads: capability.wasmThreads,
      signal: options.signal,
      onProgress: options.onProgress,
    });

    const backendsToTry: ImageBackend[] =
      capability.preferred === "webgpu" ? ["webgpu", "wasm"] : ["wasm"];

    let lastError: unknown = null;
    for (const backend of backendsToTry) {
      try {
        await this.unload();
        const { allFromCache } = await this.buildSessions(ort, backend, options);
        if (options.signal?.aborted) {
          await this.unload();
          throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
        }
        this.activeBackend = backend;
        options.onProgress?.({
          phase: "ready",
          loaded: SDXS_IMAGE_MODEL.totalBytes,
          total: SDXS_IMAGE_MODEL.totalBytes,
          message: allFromCache
            ? `SDXS-512 ready from cache (${backend === "webgpu" ? "WebGPU" : "WASM CPU"}).`
            : `SDXS-512 ready (${backend === "webgpu" ? "WebGPU" : "WASM CPU"}).`,
          fromCache: allFromCache,
          backend,
        });
        return { backend, fromCache: allFromCache };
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

  public async generate(
    options: SdxsLoadOptions & {
      readonly prompt: string;
      readonly seed: number;
    },
  ): Promise<{
    readonly blob: Blob;
    readonly prompt: string;
    readonly seed: number;
    readonly backend: ImageBackend;
    readonly elapsedMs: number;
  }> {
    if (!this.isLoaded()) {
      await this.load(options);
    }

    try {
      return await this.runInference(options);
    } catch (error) {
      if (options.signal?.aborted) throw error;
      // If WebGPU fails mid-inference (e.g. shader compilation or device lost), fall back cleanly to WASM.
      if (this.activeBackend === "webgpu" && this.ort) {
        await this.unload();
        await this.buildSessions(this.ort, "wasm", options);
        this.activeBackend = "wasm";
        return await this.runInference(options);
      }
      throw error;
    }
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

  private async runInference(
    options: SdxsLoadOptions & {
      readonly prompt: string;
      readonly seed: number;
    },
  ): Promise<{
    readonly blob: Blob;
    readonly prompt: string;
    readonly seed: number;
    readonly backend: ImageBackend;
    readonly elapsedMs: number;
  }> {
    if (!this.ort || !this.tokenizer || !this.vaeDecoder || !this.activeBackend) {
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
      const rgba = nchwFloatToRgba(imageTensor, SDXS_IMAGE_SIZE, SDXS_IMAGE_SIZE);
      const blob = await rgbaToPngBlob(rgba, SDXS_IMAGE_SIZE, SDXS_IMAGE_SIZE);

      return {
        blob,
        prompt: options.prompt,
        seed: options.seed,
        backend,
        elapsedMs: Math.max(1, Math.round(performance.now() - startedAt)),
      };
    } finally {
      disposeTensorSafe(latentTensor);
      disposeTensorSafe(vaeOut?.image);
    }
  }
}

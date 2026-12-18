// Dedicated Web Worker running Real-ESRGAN 4x (INT8 Cast+Mul ONNX, 16.3 MiB) via onnxruntime-web
// for 100% offline tiled super-resolution with seamless overlap feather blending.

import { pickCandidateError } from "./candidate-error.ts";
import type { OrtWasmVariant } from "./ort-wasm-urls.ts";
import type { ImageBackend } from "./types.ts";

export interface UpscaleAssetRequest {
  readonly cacheName: string;
  readonly label: string;
  readonly urls: readonly string[];
  readonly expectedBytes: number;
  readonly expectedSha256: string;
}

export interface UpscaleOrtConfig {
  readonly variant: OrtWasmVariant;
  readonly mjsUrl: string;
  readonly wasmUrl: string;
  readonly fallbackWasmUrl?: string;
  readonly isRemoteWasm: boolean;
  readonly cacheName: string;
  readonly expectedBytes: number;
  readonly expectedSha256: string;
  readonly numThreads: number;
  readonly preferWebGpu: boolean;
}

export interface UpscaleTilePlan {
  readonly index: number;
  readonly padX0: number;
  readonly padY0: number;
  readonly inputWidth: number;
  readonly inputHeight: number;
  readonly outX0: number;
  readonly outY0: number;
  readonly outWidth: number;
  readonly outHeight: number;
  readonly tileOutX0: number;
  readonly tileOutY0: number;
  readonly leftBlendOut: number;
  readonly rightBlendOut: number;
  readonly topBlendOut: number;
  readonly bottomBlendOut: number;
}

export type UpscaleWorkerRequest =
  | {
      readonly id: number;
      readonly type: "load";
      readonly modelAsset: UpscaleAssetRequest;
      readonly ortConfig: UpscaleOrtConfig;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "upscale";
      readonly rgbaBuffer: ArrayBuffer;
      readonly width: number;
      readonly height: number;
      readonly nativeScale: 4;
      readonly outputScale: 2 | 4;
      readonly tiles: readonly UpscaleTilePlan[];
      readonly modelAsset: UpscaleAssetRequest;
      readonly strictSha256: boolean;
    }
  | {
      readonly id: number;
      readonly type: "abort";
    }
  | {
      readonly id: number;
      readonly type: "unload";
    };

export type UpscaleWorkerResponse =
  | {
      readonly id: number;
      readonly type: "progress";
      readonly phase: "checking" | "downloading" | "verifying" | "initializing" | "upscaling" | "ready";
      readonly loaded: number;
      readonly total: number;
      readonly percent: number;
      readonly tileIndex?: number;
      readonly totalTiles?: number;
      readonly message: string;
      readonly fromCache: boolean;
      readonly backend?: ImageBackend;
    }
  | {
      readonly id: number;
      readonly type: "loaded";
      readonly backend: ImageBackend;
      readonly fromCache: boolean;
    }
  | {
      readonly id: number;
      readonly type: "upscaled";
      readonly rgbaBuffer: ArrayBuffer;
      readonly width: number;
      readonly height: number;
      readonly elapsedMs: number;
      readonly backend: ImageBackend;
      readonly scale: 2 | 4;
      readonly tileCount: number;
    }
  | {
      readonly id: number;
      readonly type: "unloaded";
    }
  | {
      readonly id: number;
      readonly type: "error";
      readonly message: string;
      readonly aborted?: boolean;
    };

interface Float16ArrayLike {
  readonly length: number;
  readonly buffer: ArrayBuffer;
  [index: number]: number;
}

interface Float16ArrayConstructorLike {
  new (length: number): Float16ArrayLike;
}

type OrtModule = typeof import("onnxruntime-web/webgpu");
type OrtSession = import("onnxruntime-web/webgpu").InferenceSession;
type OrtTensor = import("onnxruntime-web/webgpu").Tensor;

const UPSCALE_CACHE_NS = "weights-sol-upscale-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";

let ortMod: OrtModule | null = null;
let ortVariantLoaded: OrtWasmVariant | null = null;
let ortConfiguredKey: string | null = null;
let ortWasmBlobUrl: string | null = null;
let session: OrtSession | null = null;
let loadedCacheName: string | null = null;
let activeBackend: ImageBackend = "wasm";
let loadedFromCache = false;
let abortRequested = false;
const verifiedCacheKeys = new Set<string>();

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

function getFloat16ArrayCtor(): Float16ArrayConstructorLike | null {
  const ctor = (globalThis as unknown as { readonly Float16Array?: Float16ArrayConstructorLike })
    .Float16Array;
  return typeof ctor === "function" ? ctor : null;
}

function f32ToF16Bits(val: number): number {
  f32Scratch[0] = val;
  const x = u32Scratch[0];
  const sign = (x >>> 16) & 0x8000;
  const exp = ((x >>> 23) & 0xff) - 127 + 15;
  const mant = x & 0x007fffff;

  if (exp >= 31) {
    if (((x >>> 23) & 0xff) === 0xff && mant !== 0) {
      return sign | 0x7e00;
    }
    return sign | 0x7c00;
  }
  if (exp <= 0) {
    if (exp < -10) return sign;
    const m = (mant | 0x00800000) >>> (14 - exp);
    return sign | ((m + 1) >>> 1);
  }
  const rounded = mant + 0x00001000;
  if (rounded >= 0x00800000) {
    const nextExp = exp + 1;
    return nextExp >= 31 ? sign | 0x7c00 : sign | (nextExp << 10);
  }
  return sign | (exp << 10) | (rounded >>> 13);
}

function f16BitsToF32(h: number): number {
  const sign = (h & 0x8000) !== 0 ? -1 : 1;
  const exp = (h >>> 10) & 0x1f;
  const frac = h & 0x03ff;
  if (exp === 0) {
    return sign * 6.103515625e-5 * (frac / 1024);
  }
  if (exp === 31) {
    return frac !== 0 ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

function post(msg: UpscaleWorkerResponse, transfer?: Transferable[]): void {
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
    tensor?.dispose?.();
  } catch {
    // Ignore already disposed tensor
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
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) {
    return null;
  }
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(UPSCALE_CACHE_NS, { create: true });
  } catch {
    return null;
  }
}

async function readCached(
  cacheName: string,
  expectedBytes: number,
): Promise<Uint8Array<ArrayBuffer> | null> {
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
      // Cache miss
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(UPSCALE_CACHE_NS);
      const url = `${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`;
      const match = await cache.match(url);
      if (match) {
        const bytes = new Uint8Array(await match.arrayBuffer());
        if (expectedBytes > 0 ? bytes.byteLength === expectedBytes : bytes.byteLength > 0) {
          return bytes;
        }
        await cache.delete(url).catch(() => {});
      }
    } catch {
      // Cache API unavailable
    }
  }
  return null;
}

async function writeCached(cacheName: string, bytes: Uint8Array<ArrayBuffer>): Promise<void> {
  const dir = await openOpfsDir();
  if (dir) {
    try {
      const fh = await dir.getFileHandle(cacheName, { create: true });
      const writable = await fh.createWritable();
      try {
        await writable.write(bytes);
        await writable.close();
        return;
      } catch {
        await writable.abort().catch(() => {});
        await dir.removeEntry(cacheName).catch(() => {});
      }
    } catch {
      // Fall through to Cache Storage
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(UPSCALE_CACHE_NS);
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
      // Ignore storage quota errors
    }
  }
}

async function removeCached(cacheName: string): Promise<void> {
  const dir = await openOpfsDir();
  if (dir) {
    await dir.removeEntry(cacheName).catch(() => {});
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(UPSCALE_CACHE_NS);
      await cache.delete(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`).catch(() => {});
    } catch {
      // Ignore
    }
  }
}

async function importOrtVariant(variant: OrtWasmVariant): Promise<OrtModule> {
  if (variant === "jspi") {
    return (await import("onnxruntime-web/jspi")) as unknown as OrtModule;
  }
  if (variant === "basic") {
    return (await import("onnxruntime-web/wasm")) as unknown as OrtModule;
  }
  return await import("onnxruntime-web/webgpu");
}

async function ensureOrt(
  reqId: number,
  cfg: UpscaleOrtConfig,
  strictSha256: boolean,
): Promise<OrtModule> {
  const key = `${cfg.variant}|${cfg.mjsUrl}|${cfg.wasmUrl}|${cfg.numThreads}`;
  if (ortMod && ortConfiguredKey === key) {
    return ortMod;
  }

  if (!ortMod || ortVariantLoaded !== cfg.variant) {
    ortMod = await importOrtVariant(cfg.variant);
    ortVariantLoaded = cfg.variant;
  }
  const ort = ortMod;

  let wasmUrl = cfg.wasmUrl;
  if (cfg.isRemoteWasm) {
    let bytes = await readCached(cfg.cacheName, cfg.expectedBytes);
    if (bytes && strictSha256 && cfg.expectedSha256 && !verifiedCacheKeys.has(cfg.cacheName)) {
      const actual = await computeSha256Hex(bytes);
      if (actual === cfg.expectedSha256.toLowerCase()) {
        verifiedCacheKeys.add(cfg.cacheName);
      } else {
        await removeCached(cfg.cacheName);
        bytes = null;
      }
    }
    if (!bytes) {
      const candidates = [cfg.wasmUrl];
      if (cfg.fallbackWasmUrl && cfg.fallbackWasmUrl !== cfg.wasmUrl) {
        candidates.push(cfg.fallbackWasmUrl);
      }
      let lastErr: unknown = null;
      for (const candidate of candidates) {
        try {
          const res = await fetch(candidate, { mode: "cors", credentials: "omit" });
          if (!res.ok) throw new Error(`HTTP ${res.status} downloading ONNX runtime.`);
          bytes = new Uint8Array(await res.arrayBuffer());
          if (strictSha256 && cfg.expectedSha256) {
            post({
              id: reqId,
              type: "progress",
              phase: "verifying",
              loaded: bytes.byteLength,
              total: cfg.expectedBytes || bytes.byteLength,
              percent: 100,
              message: "Verifying ONNX WebAssembly runtime...",
              fromCache: false,
            });
            const actual = await computeSha256Hex(bytes);
            if (actual !== cfg.expectedSha256.toLowerCase()) {
              throw new Error("SHA-256 mismatch for ONNX WebAssembly runtime.");
            }
            verifiedCacheKeys.add(cfg.cacheName);
          }
          await writeCached(cfg.cacheName, bytes);
          break;
        } catch (err) {
          lastErr = pickCandidateError(lastErr, err);
        }
      }
      if (!bytes) {
        throw lastErr instanceof Error ? lastErr : new Error("Failed to fetch ONNX runtime.");
      }
    }
    if (ortWasmBlobUrl) {
      URL.revokeObjectURL(ortWasmBlobUrl);
    }
    ortWasmBlobUrl = URL.createObjectURL(new Blob([bytes], { type: "application/wasm" }));
    wasmUrl = ortWasmBlobUrl;
  }

  ort.env.wasm.wasmPaths = { mjs: cfg.mjsUrl, wasm: wasmUrl };
  ort.env.wasm.numThreads = cfg.numThreads;
  ort.env.wasm.simd = true;
  ort.env.wasm.proxy = false;
  ort.env.logLevel = "error";
  ortConfiguredKey = key;
  return ort;
}

async function fetchOrReadModel(
  reqId: number,
  asset: UpscaleAssetRequest,
  strictSha256: boolean,
): Promise<{ readonly bytes: Uint8Array<ArrayBuffer>; readonly fromCache: boolean }> {
  const cached = await readCached(asset.cacheName, asset.expectedBytes);
  if (cached) {
    if (strictSha256 && asset.expectedSha256 && !verifiedCacheKeys.has(asset.cacheName)) {
      post({
        id: reqId,
        type: "progress",
        phase: "verifying",
        loaded: cached.byteLength,
        total: asset.expectedBytes || cached.byteLength,
        percent: 100,
        message: `Verifying cached ${asset.label}...`,
        fromCache: true,
      });
      const actual = await computeSha256Hex(cached);
      if (actual === asset.expectedSha256.toLowerCase()) {
        verifiedCacheKeys.add(asset.cacheName);
        return { bytes: cached, fromCache: true };
      }
      await removeCached(asset.cacheName);
    } else {
      post({
        id: reqId,
        type: "progress",
        phase: "downloading",
        loaded: cached.byteLength,
        total: asset.expectedBytes || cached.byteLength,
        percent: 100,
        message: `Loaded ${asset.label} from local cache`,
        fromCache: true,
      });
      return { bytes: cached, fromCache: true };
    }
  }

  if (asset.urls.length === 0) {
    throw new Error(`No downloadable source configured for ${asset.label}.`);
  }

  let lastErr: unknown = null;
  for (const url of asset.urls) {
    if (abortRequested) {
      throw new DOMException("Aborted", "AbortError");
    }
    try {
      const res = await fetch(url, { mode: "cors", credentials: "omit" });
      if (!res.ok) {
        throw new Error(`HTTP ${res.status} fetching ${asset.label}`);
      }
      const headerLen = Number(res.headers.get("content-length") || 0);
      const total = headerLen || asset.expectedBytes || 0;

      let out: Uint8Array<ArrayBuffer>;
      if (!res.body) {
        out = new Uint8Array(await res.arrayBuffer());
      } else {
        const canPrealloc =
          Number.isSafeInteger(headerLen) &&
          headerLen > 0 &&
          !res.headers.get("content-encoding");
        let direct: Uint8Array<ArrayBuffer> | null = canPrealloc
          ? new Uint8Array(new ArrayBuffer(headerLen))
          : null;
        const reader = res.body.getReader();
        const chunks: Uint8Array[] = [];
        let loaded = 0;
        let lastEmitAt = 0;

        try {
          for (;;) {
            if (abortRequested) {
              await reader.cancel().catch(() => {});
              throw new DOMException("Aborted", "AbortError");
            }
            const { done, value } = await reader.read();
            if (done) break;
            if (value && value.byteLength > 0) {
              if (direct) {
                if (loaded + value.byteLength <= direct.byteLength) {
                  direct.set(value, loaded);
                } else {
                  if (loaded > 0) chunks.push(direct.slice(0, loaded));
                  chunks.push(value);
                  direct = null;
                }
              } else {
                chunks.push(value);
              }
              loaded += value.byteLength;
              const now = performance.now();
              if (now - lastEmitAt >= 60 || (total > 0 && loaded >= total)) {
                lastEmitAt = now;
                post({
                  id: reqId,
                  type: "progress",
                  phase: "downloading",
                  loaded,
                  total: total || loaded,
                  percent: total > 0 ? Math.min(100, Math.round((loaded / total) * 100)) : 0,
                  message: `Downloading ${asset.label}...`,
                  fromCache: false,
                });
              }
            }
          }
        } catch (err) {
          await reader.cancel().catch(() => {});
          throw err;
        }

        if (direct) {
          out = loaded === direct.byteLength ? direct : direct.slice(0, loaded);
        } else {
          out = new Uint8Array(new ArrayBuffer(loaded));
          let pos = 0;
          for (const c of chunks) {
            out.set(c, pos);
            pos += c.byteLength;
          }
        }
      }

      if (asset.expectedBytes > 0 && out.byteLength !== asset.expectedBytes) {
        throw new Error(
          `Size mismatch for ${asset.label}: expected ${asset.expectedBytes} B, got ${out.byteLength} B.`,
        );
      }

      if (strictSha256 && asset.expectedSha256) {
        post({
          id: reqId,
          type: "progress",
          phase: "verifying",
          loaded: out.byteLength,
          total: asset.expectedBytes || out.byteLength,
          percent: 100,
          message: `Verifying SHA-256 for ${asset.label}...`,
          fromCache: false,
        });
        const actual = await computeSha256Hex(out);
        if (actual !== asset.expectedSha256.toLowerCase()) {
          throw new Error(
            `SHA-256 mismatch for ${asset.label}: expected ${asset.expectedSha256.slice(0, 12)}..., got ${actual.slice(0, 12)}...`,
          );
        }
        verifiedCacheKeys.add(asset.cacheName);
      }

      await writeCached(asset.cacheName, out);
      return { bytes: out, fromCache: false };
    } catch (err) {
      if (abortRequested) throw err;
      lastErr = pickCandidateError(lastErr, err);
    }
  }

  throw lastErr instanceof Error ? lastErr : new Error(`Failed to download ${asset.label}.`);
}

async function createEsrganSession(
  ort: OrtModule,
  bytes: Uint8Array<ArrayBuffer>,
  backend: ImageBackend,
): Promise<OrtSession> {
  // Always use lazyRelease on WebGPU (never "disabled", which triggers 1-byte alignment errors on WebKit).
  const executionProvider =
    backend === "webgpu"
      ? ({ name: "webgpu", storageBufferCacheMode: "lazyRelease" } as const)
      : "wasm";

  return await ort.InferenceSession.create(bytes, {
    executionProviders: [executionProvider],
    graphOptimizationLevel: "all",
    enableCpuMemArena: false,
    enableMemPattern: true,
    logSeverityLevel: 3,
  });
}

function buildTileInputTensor(
  ort: OrtModule,
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  tile: UpscaleTilePlan,
): OrtTensor {
  const tileW = tile.inputWidth;
  const tileH = tile.inputHeight;
  const plane = tileW * tileH;
  const inv255 = 1.0 / 255.0;
  const F16 = getFloat16ArrayCtor();

  if (F16) {
    const data = new F16(3 * plane);
    for (let y = 0; y < tileH; y += 1) {
      const srcRow = (tile.padY0 + y) * srcWidth + tile.padX0;
      const dstRow = y * tileW;
      for (let x = 0; x < tileW; x += 1) {
        const s = (srcRow + x) * 4;
        const d = dstRow + x;
        data[d] = srcRgba[s] * inv255;
        data[plane + d] = srcRgba[s + 1] * inv255;
        data[2 * plane + d] = srcRgba[s + 2] * inv255;
      }
    }
    return new ort.Tensor("float16", data as unknown as Uint16Array, [1, 3, tileH, tileW]);
  }

  const data = new Uint16Array(3 * plane);
  for (let y = 0; y < tileH; y += 1) {
    const srcRow = (tile.padY0 + y) * srcWidth + tile.padX0;
    const dstRow = y * tileW;
    for (let x = 0; x < tileW; x += 1) {
      const s = (srcRow + x) * 4;
      const d = dstRow + x;
      data[d] = f32ToF16Bits(srcRgba[s] * inv255);
      data[plane + d] = f32ToF16Bits(srcRgba[s + 1] * inv255);
      data[2 * plane + d] = f32ToF16Bits(srcRgba[s + 2] * inv255);
    }
  }
  return new ort.Tensor("float16", data, [1, 3, tileH, tileW]);
}

function computeRampWeight(pos: number, length: number, leftBlend: number, rightBlend: number): number {
  if (leftBlend > 0 && pos < 2 * leftBlend) {
    return (pos + 0.5) / (2 * leftBlend);
  }
  if (rightBlend > 0 && pos >= length - 2 * rightBlend) {
    return (length - pos - 0.5) / (2 * rightBlend);
  }
  return 1.0;
}

function blendTileIntoAccum(
  outTensor: OrtTensor,
  tile: UpscaleTilePlan,
  fullOutWidth: number,
  accumRgb: Uint16Array,
  nativeScale: number,
): void {
  const tileFullW = tile.inputWidth * nativeScale;
  const tileFullH = tile.inputHeight * nativeScale;
  const tilePlane = tileFullW * tileFullH;
  const raw = outTensor.data as ArrayLike<number>;
  const isUint16Bits = raw instanceof Uint16Array;

  const wxLut = new Float32Array(tile.outWidth);
  for (let dx = 0; dx < tile.outWidth; dx += 1) {
    wxLut[dx] = computeRampWeight(dx, tile.outWidth, tile.leftBlendOut, tile.rightBlendOut);
  }

  for (let dy = 0; dy < tile.outHeight; dy += 1) {
    const wy = computeRampWeight(dy, tile.outHeight, tile.topBlendOut, tile.bottomBlendOut);
    const srcRow = (tile.tileOutY0 + dy) * tileFullW + tile.tileOutX0;
    const dstRow = (tile.outY0 + dy) * fullOutWidth + tile.outX0;

    for (let dx = 0; dx < tile.outWidth; dx += 1) {
      const wScale = wxLut[dx] * wy * 65535;
      const sp = srcRow + dx;
      let r = isUint16Bits ? f16BitsToF32(raw[sp]) : raw[sp];
      let g = isUint16Bits ? f16BitsToF32(raw[tilePlane + sp]) : raw[tilePlane + sp];
      let b = isUint16Bits ? f16BitsToF32(raw[2 * tilePlane + sp]) : raw[2 * tilePlane + sp];

      r = r > 0 ? (r < 1 ? r : 1) : 0;
      g = g > 0 ? (g < 1 ? g : 1) : 0;
      b = b > 0 ? (b < 1 ? b : 1) : 0;

      const dp = (dstRow + dx) * 3;
      const nr = accumRgb[dp] + Math.round(r * wScale);
      const ng = accumRgb[dp + 1] + Math.round(g * wScale);
      const nb = accumRgb[dp + 2] + Math.round(b * wScale);
      accumRgb[dp] = nr > 65535 ? 65535 : nr;
      accumRgb[dp + 1] = ng > 65535 ? 65535 : ng;
      accumRgb[dp + 2] = nb > 65535 ? 65535 : nb;
    }
  }
}

function writeSingleTileToRgba(
  outTensor: OrtTensor,
  tile: UpscaleTilePlan,
  nativeScale: number,
): Uint8ClampedArray<ArrayBuffer> {
  const tileFullW = tile.inputWidth * nativeScale;
  const tileFullH = tile.inputHeight * nativeScale;
  const tilePlane = tileFullW * tileFullH;
  const raw = outTensor.data as ArrayLike<number>;
  const isUint16Bits = raw instanceof Uint16Array;
  const rgba = new Uint8ClampedArray(new ArrayBuffer(tile.outWidth * tile.outHeight * 4));

  for (let dy = 0; dy < tile.outHeight; dy += 1) {
    const srcRow = (tile.tileOutY0 + dy) * tileFullW + tile.tileOutX0;
    const dstRow = dy * tile.outWidth;
    for (let dx = 0; dx < tile.outWidth; dx += 1) {
      const sp = srcRow + dx;
      let r = isUint16Bits ? f16BitsToF32(raw[sp]) : raw[sp];
      let g = isUint16Bits ? f16BitsToF32(raw[tilePlane + sp]) : raw[tilePlane + sp];
      let b = isUint16Bits ? f16BitsToF32(raw[2 * tilePlane + sp]) : raw[2 * tilePlane + sp];
      r = r > 0 ? (r < 1 ? r : 1) : 0;
      g = g > 0 ? (g < 1 ? g : 1) : 0;
      b = b > 0 ? (b < 1 ? b : 1) : 0;
      const o = (dstRow + dx) * 4;
      rgba[o] = Math.round(r * 255);
      rgba[o + 1] = Math.round(g * 255);
      rgba[o + 2] = Math.round(b * 255);
      rgba[o + 3] = 255;
    }
  }
  return rgba;
}

function accumRgbToRgba(accumRgb: Uint16Array, width: number, height: number): Uint8ClampedArray<ArrayBuffer> {
  const count = width * height;
  const rgba = new Uint8ClampedArray(new ArrayBuffer(count * 4));
  for (let i = 0; i < count; i += 1) {
    const si = i * 3;
    const di = i * 4;
    rgba[di] = Math.min(255, Math.round(accumRgb[si] / 257));
    rgba[di + 1] = Math.min(255, Math.round(accumRgb[si + 1] / 257));
    rgba[di + 2] = Math.min(255, Math.round(accumRgb[si + 2] / 257));
    rgba[di + 3] = 255;
  }
  return rgba;
}

function lanczos2(x: number): number {
  const ax = Math.abs(x);
  if (ax < 1e-6) return 1.0;
  if (ax >= 2.0) return 0.0;
  const pix = Math.PI * ax;
  const halfPix = 0.5 * pix;
  return (Math.sin(pix) / pix) * (Math.sin(halfPix) / halfPix);
}

// High-quality separable Lanczos-2 2x downsampler (e.g. 2048x2048 -> 1024x1024).
function downsampleRgba2xWorker(
  srcRgba: Uint8ClampedArray,
  srcWidth: number,
  srcHeight: number,
): { readonly rgba: Uint8ClampedArray<ArrayBuffer>; readonly width: number; readonly height: number } {
  const dstWidth = Math.max(1, Math.round(srcWidth / 2));
  const dstHeight = Math.max(1, Math.round(srcHeight / 2));
  const offsets = [-3, -2, -1, 0, 1, 2, 3, 4] as const;
  const rawWeights = offsets.map((off) => lanczos2((off - 0.5) * 0.5));
  const weightSum = rawWeights.reduce((acc, w) => acc + w, 0);
  const weights = new Float32Array(rawWeights.map((w) => w / weightSum));

  const tmp = new Float32Array(dstWidth * srcHeight * 3);
  const maxSrcX = srcWidth - 1;
  for (let y = 0; y < srcHeight; y += 1) {
    const srcRow = y * srcWidth;
    const dstRow = y * dstWidth;
    for (let dx = 0; dx < dstWidth; dx += 1) {
      const base = dx * 2;
      let r = 0;
      let g = 0;
      let b = 0;
      for (let t = 0; t < 8; t += 1) {
        let sx = base + offsets[t];
        if (sx < 0) sx = 0;
        else if (sx > maxSrcX) sx = maxSrcX;
        const si = (srcRow + sx) * 4;
        const w = weights[t];
        r += srcRgba[si] * w;
        g += srcRgba[si + 1] * w;
        b += srcRgba[si + 2] * w;
      }
      const di = (dstRow + dx) * 3;
      tmp[di] = r;
      tmp[di + 1] = g;
      tmp[di + 2] = b;
    }
  }

  const out = new Uint8ClampedArray(new ArrayBuffer(dstWidth * dstHeight * 4));
  const maxSrcY = srcHeight - 1;
  for (let dy = 0; dy < dstHeight; dy += 1) {
    const baseY = dy * 2;
    const dstRow = dy * dstWidth;
    for (let dx = 0; dx < dstWidth; dx += 1) {
      let r = 0;
      let g = 0;
      let b = 0;
      for (let t = 0; t < 8; t += 1) {
        let sy = baseY + offsets[t];
        if (sy < 0) sy = 0;
        else if (sy > maxSrcY) sy = maxSrcY;
        const ti = (sy * dstWidth + dx) * 3;
        const w = weights[t];
        r += tmp[ti] * w;
        g += tmp[ti + 1] * w;
        b += tmp[ti + 2] * w;
      }
      const oi = (dstRow + dx) * 4;
      out[oi] = r <= 0 ? 0 : r >= 255 ? 255 : Math.round(r);
      out[oi + 1] = g <= 0 ? 0 : g >= 255 ? 255 : Math.round(g);
      out[oi + 2] = b <= 0 ? 0 : b >= 255 ? 255 : Math.round(b);
      out[oi + 3] = 255;
    }
  }

  return { rgba: out, width: dstWidth, height: dstHeight };
}

async function releaseSessionSafe(): Promise<void> {
  const prev = session;
  session = null;
  loadedCacheName = null;
  if (prev) {
    await prev.release().catch(() => {});
  }
}

async function handleLoad(
  req: Extract<UpscaleWorkerRequest, { readonly type: "load" }>,
): Promise<void> {
  abortRequested = false;
  if (session && loadedCacheName === req.modelAsset.cacheName) {
    post({
      id: req.id,
      type: "loaded",
      backend: activeBackend,
      fromCache: true,
    });
    return;
  }

  post({
    id: req.id,
    type: "progress",
    phase: "checking",
    loaded: 0,
    total: req.modelAsset.expectedBytes,
    percent: 0,
    message: "Preparing Real-ESRGAN 4x HD upscaler...",
    fromCache: false,
  });

  const ort = await ensureOrt(req.id, req.ortConfig, req.strictSha256);
  const { bytes, fromCache } = await fetchOrReadModel(req.id, req.modelAsset, req.strictSha256);
  if (abortRequested) {
    throw new DOMException("Aborted", "AbortError");
  }

  const backendsToTry: ImageBackend[] = req.ortConfig.preferWebGpu ? ["webgpu", "wasm"] : ["wasm"];
  let lastErr: unknown = null;

  for (const backend of backendsToTry) {
    try {
      await releaseSessionSafe();
      post({
        id: req.id,
        type: "progress",
        phase: "initializing",
        loaded: bytes.byteLength,
        total: req.modelAsset.expectedBytes || bytes.byteLength,
        percent: 100,
        message: `Initializing Real-ESRGAN 4x on ${backend === "webgpu" ? "WebGPU" : "WASM CPU"}...`,
        fromCache,
        backend,
      });
      session = await createEsrganSession(ort, bytes, backend);
      loadedCacheName = req.modelAsset.cacheName;
      activeBackend = backend;
      loadedFromCache = fromCache;

      post({
        id: req.id,
        type: "progress",
        phase: "ready",
        loaded: bytes.byteLength,
        total: req.modelAsset.expectedBytes || bytes.byteLength,
        percent: 100,
        message: `Real-ESRGAN 4x ready (${backend === "webgpu" ? "WebGPU" : "WASM CPU"}).`,
        fromCache,
        backend,
      });
      post({
        id: req.id,
        type: "loaded",
        backend,
        fromCache,
      });
      return;
    } catch (err) {
      await releaseSessionSafe();
      if (abortRequested) throw err;
      lastErr = err;
    }
  }

  throw lastErr instanceof Error ? lastErr : new Error("Failed to initialize Real-ESRGAN 4x session.");
}

async function runTiledInference(
  req: Extract<UpscaleWorkerRequest, { readonly type: "upscale" }>,
  ort: OrtModule,
  activeSession: OrtSession,
  srcRgba: Uint8ClampedArray,
  backend: ImageBackend,
): Promise<Uint8ClampedArray<ArrayBuffer>> {
  const fullOutW = req.width * req.nativeScale;
  const fullOutH = req.height * req.nativeScale;
  const inputName = activeSession.inputNames?.[0] ?? "input";
  const outputName = activeSession.outputNames?.[0] ?? "output";
  const totalTiles = req.tiles.length;

  if (totalTiles === 1) {
    if (abortRequested) {
      throw new DOMException("Aborted", "AbortError");
    }
    const tile = req.tiles[0];
    const inTensor = buildTileInputTensor(ort, srcRgba, req.width, tile);
    let outMap: Record<string, OrtTensor> | null = null;
    try {
      outMap = await activeSession.run({ [inputName]: inTensor }, { logSeverityLevel: 3 });
      const outTensor = outMap[outputName] ?? Object.values(outMap)[0];
      const rgba = writeSingleTileToRgba(outTensor, tile, req.nativeScale);
      post({
        id: req.id,
        type: "progress",
        phase: "upscaling",
        loaded: 1,
        total: 1,
        percent: 100,
        tileIndex: 1,
        totalTiles: 1,
        message: "Upscaling tile 1/1...",
        fromCache: loadedFromCache,
        backend,
      });
      return rgba;
    } finally {
      disposeSafe(inTensor);
      if (outMap) {
        for (const t of Object.values(outMap)) disposeSafe(t);
      }
    }
  }

  const accumRgb = new Uint16Array(fullOutW * fullOutH * 3);
  for (let i = 0; i < totalTiles; i += 1) {
    if (abortRequested) {
      throw new DOMException("Aborted", "AbortError");
    }
    const tile = req.tiles[i];
    const inTensor = buildTileInputTensor(ort, srcRgba, req.width, tile);
    let outMap: Record<string, OrtTensor> | null = null;
    try {
      outMap = await activeSession.run({ [inputName]: inTensor }, { logSeverityLevel: 3 });
      if (abortRequested) {
        throw new DOMException("Aborted", "AbortError");
      }
      const outTensor = outMap[outputName] ?? Object.values(outMap)[0];
      blendTileIntoAccum(outTensor, tile, fullOutW, accumRgb, req.nativeScale);
    } finally {
      disposeSafe(inTensor);
      if (outMap) {
        for (const t of Object.values(outMap)) disposeSafe(t);
      }
    }

    const doneCount = i + 1;
    post({
      id: req.id,
      type: "progress",
      phase: "upscaling",
      loaded: doneCount,
      total: totalTiles,
      percent: Math.round((doneCount / totalTiles) * 100),
      tileIndex: doneCount,
      totalTiles,
      message: `Upscaling tile ${doneCount}/${totalTiles}...`,
      fromCache: loadedFromCache,
      backend,
    });
  }

  return accumRgbToRgba(accumRgb, fullOutW, fullOutH);
}

async function handleUpscale(
  req: Extract<UpscaleWorkerRequest, { readonly type: "upscale" }>,
): Promise<void> {
  abortRequested = false;
  if (!ortMod || !session) {
    throw new Error("Real-ESRGAN 4x session is not loaded.");
  }

  const startedAt = performance.now();
  const srcRgba = new Uint8ClampedArray(req.rgbaBuffer);
  let rgba4x: Uint8ClampedArray<ArrayBuffer>;

  try {
    rgba4x = await runTiledInference(req, ortMod, session, srcRgba, activeBackend);
  } catch (err) {
    if (abortRequested || activeBackend !== "webgpu") {
      throw err;
    }
    // Mid-run WebGPU failure: fall back cleanly to WASM CPU using cached weights.
    await releaseSessionSafe();
    const { bytes } = await fetchOrReadModel(req.id, req.modelAsset, req.strictSha256);
    if (abortRequested) {
      throw new DOMException("Aborted", "AbortError");
    }
    session = await createEsrganSession(ortMod, bytes, "wasm");
    loadedCacheName = req.modelAsset.cacheName;
    activeBackend = "wasm";
    rgba4x = await runTiledInference(req, ortMod, session, srcRgba, "wasm");
  }

  if (abortRequested) {
    throw new DOMException("Aborted", "AbortError");
  }

  let finalRgba = rgba4x;
  let finalWidth = req.width * req.nativeScale;
  let finalHeight = req.height * req.nativeScale;

  if (req.outputScale === 2) {
    const down = downsampleRgba2xWorker(rgba4x, finalWidth, finalHeight);
    finalRgba = down.rgba;
    finalWidth = down.width;
    finalHeight = down.height;
  }

  post(
    {
      id: req.id,
      type: "upscaled",
      rgbaBuffer: finalRgba.buffer,
      width: finalWidth,
      height: finalHeight,
      elapsedMs: Math.max(1, Math.round(performance.now() - startedAt)),
      backend: activeBackend,
      scale: req.outputScale,
      tileCount: req.tiles.length,
    },
    [finalRgba.buffer],
  );
}

const workerSelf = self as unknown as {
  onmessage: ((ev: MessageEvent<UpscaleWorkerRequest>) => void) | null;
};

workerSelf.onmessage = (ev: MessageEvent<UpscaleWorkerRequest>) => {
  const req = ev.data;
  if (req.type === "abort") {
    abortRequested = true;
    return;
  }
  if (req.type === "unload") {
    abortRequested = true;
    void releaseSessionSafe().finally(() => {
      post({ id: req.id, type: "unloaded" });
    });
    return;
  }

  const run = async () => {
    try {
      if (req.type === "load") {
        await handleLoad(req);
      } else if (req.type === "upscale") {
        await handleUpscale(req);
      }
    } catch (err) {
      const isAbort =
        abortRequested || (err instanceof DOMException && err.name === "AbortError");
      post({
        id: req.id,
        type: "error",
        message: isAbort ? "Upscaling canceled." : err instanceof Error ? err.message : String(err),
        aborted: isAbort,
      });
    }
  };

  void run();
};

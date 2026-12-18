// Main-thread runtime manager and pure tiling/blending utilities for Real-ESRGAN 4x HD
// offline super-resolution (16.3 MiB INT8 Cast+Mul ONNX, WebGPU + WASM).

import { DEFAULT_GATEWAY, FALLBACK_GATEWAY, resolveDefaultThreads } from "./config.ts";
import {
  isValidSignature,
  normalizeBaseUrl,
  supportsBinaryMediaGateway,
} from "./forever-magnet.ts";
import { resolveOrtWasmUrls } from "./ort-wasm-urls.ts";
import { probeImageBackendCapability, shouldUseLowMemoryStaging } from "./sdxs-engine.ts";
import type { ImageBackend } from "./types.ts";
import type {
  UpscaleAssetRequest,
  UpscaleTilePlan,
  UpscaleWorkerRequest,
  UpscaleWorkerResponse,
} from "./upscale-worker.ts";

export type { UpscaleTilePlan };

export type UpscaleOutputScale = 2 | 4;

export interface UpscalerAssetSpec {
  readonly key: string;
  readonly filename: string;
  readonly label: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly localPath: string;
  readonly sourceSig?: string;
}

export interface UpscalerModelSpec {
  readonly id: string;
  readonly displayName: string;
  readonly shortName: string;
  readonly nativeScale: 4;
  readonly summary: string;
  readonly totalBytes: number;
  readonly model: UpscalerAssetSpec;
}

export const UPSCALE_NATIVE_SCALE = 4 as const;
export const UPSCALE_DESKTOP_TILE_SIZE = 256;
export const UPSCALE_MOBILE_TILE_SIZE = 128;
export const UPSCALE_DEFAULT_TILE_PAD = 16;
export const UPSCALE_DESKTOP_MAX_INPUT_EDGE = 1024;
export const UPSCALE_MOBILE_MAX_INPUT_EDGE = 768;

const UPSCALE_CACHE_NS = "weights-sol-upscale-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";

export const DEFAULT_REALESRGAN_MODEL: UpscalerModelSpec = {
  id: "realesrgan-x4-cmint8",
  displayName: "Real-ESRGAN 4x HD (INT8)",
  shortName: "Real-ESRGAN 4x",
  nativeScale: 4,
  summary:
    "Tiled 4x RRDBNet-23 super-resolution (16.3 MiB INT8 ONNX) running locally via WebGPU or WASM.",
  totalBytes: 17_091_350,
  model: {
    key: "realesrgan_x4",
    filename: "realesrgan_x4.onnx",
    label: "Real-ESRGAN 4x (INT8)",
    bytes: 17_091_350,
    sha256: "067e8a2774d6232bf3f6e59be5ea2e1a86b9b44936bba4b8a106d44fe3b3f991",
    localPath: "./local-models/realesrgan/realesrgan_x4.onnx",
    sourceSig: "",
  },
};

export interface UpscaleProgressEvent {
  readonly phase:
    | "checking"
    | "downloading"
    | "verifying"
    | "initializing"
    | "upscaling"
    | "encoding"
    | "ready";
  readonly loaded: number;
  readonly total: number;
  readonly percent: number;
  readonly tileIndex?: number;
  readonly totalTiles?: number;
  readonly message: string;
  readonly fromCache: boolean;
  readonly backend?: ImageBackend;
}

export interface UpscaleRuntimeOptions {
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly preferLocal: boolean;
  readonly strictSha256: boolean;
  readonly modelAsset?: UpscalerAssetSpec;
  readonly onProgress?: (event: UpscaleProgressEvent) => void;
}

export interface UpscaleImageOptions extends UpscaleRuntimeOptions {
  readonly scale?: UpscaleOutputScale;
  readonly tileSize?: number;
  readonly tilePad?: number;
  readonly maxInputEdge?: number;
  readonly signal?: AbortSignal;
}

export interface UpscaleResult {
  readonly blob: Blob;
  readonly width: number;
  readonly height: number;
  readonly elapsedMs: number;
  readonly backend: ImageBackend;
  readonly scale: UpscaleOutputScale;
  readonly tileCount: number;
}

export interface UpscaleTileGridResult {
  readonly tiles: readonly UpscaleTilePlan[];
  readonly tilesX: number;
  readonly tilesY: number;
  readonly tileSize: number;
  readonly tilePad: number;
  readonly outWidth: number;
  readonly outHeight: number;
}

const f32Scratch = new Float32Array(1);
const u32Scratch = new Uint32Array(f32Scratch.buffer);

export function float32ToFloat16Bits(val: number): number {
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

export function float16BitsToFloat32(bits: number): number {
  const sign = (bits & 0x8000) !== 0 ? -1 : 1;
  const exp = (bits >>> 10) & 0x1f;
  const frac = bits & 0x03ff;
  if (exp === 0) {
    return sign * 6.103515625e-5 * (frac / 1024);
  }
  if (exp === 31) {
    return frac !== 0 ? Number.NaN : sign * Number.POSITIVE_INFINITY;
  }
  return sign * Math.pow(2, exp - 15) * (1 + frac / 1024);
}

export function isUpscalerAvailable(
  asset: Pick<UpscalerAssetSpec, "localPath" | "sourceSig"> | null | undefined = DEFAULT_REALESRGAN_MODEL.model,
  options: { readonly preferLocal?: boolean } = {},
): boolean {
  if (!asset) return false;
  if (isValidSignature(asset.sourceSig?.trim() ?? "")) {
    return true;
  }
  return Boolean(options.preferLocal && asset.localPath?.trim());
}

export function resolveUpscalerAssetUrls(
  asset: Pick<UpscalerAssetSpec, "localPath" | "sourceSig">,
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
  if (!options.preferLocal && hasSig) {
    pushUnique(localUrl);
  }
  return urls;
}

export function resolveDefaultUpscaleTileSize(lowMemory = shouldUseLowMemoryStaging()): number {
  return lowMemory ? UPSCALE_MOBILE_TILE_SIZE : UPSCALE_DESKTOP_TILE_SIZE;
}

export function computeTileRampWeight(
  pos: number,
  length: number,
  leftBlend: number,
  rightBlend: number,
): number {
  if (leftBlend > 0 && pos < 2 * leftBlend) {
    return (pos + 0.5) / (2 * leftBlend);
  }
  if (rightBlend > 0 && pos >= length - 2 * rightBlend) {
    return (length - pos - 0.5) / (2 * rightBlend);
  }
  return 1.0;
}

/**
 * Computes a seamless tiled Real-ESRGAN grid with context padding and exact
 * partition-of-unity linear overlap feather blending across all interior seams.
 */
export function computeUpscaleTileGrid(
  width: number,
  height: number,
  options: {
    readonly tileSize?: number;
    readonly tilePad?: number;
    readonly nativeScale?: 4;
  } = {},
): UpscaleTileGridResult {
  const cleanW = Math.max(1, Math.round(width));
  const cleanH = Math.max(1, Math.round(height));
  const tileSize = Math.max(32, Math.round(options.tileSize ?? UPSCALE_DESKTOP_TILE_SIZE));
  const tilePad = Math.max(0, Math.round(options.tilePad ?? UPSCALE_DEFAULT_TILE_PAD));
  const scale = options.nativeScale ?? UPSCALE_NATIVE_SCALE;

  const tilesX = Math.max(1, Math.ceil(cleanW / tileSize));
  const tilesY = Math.max(1, Math.ceil(cleanH / tileSize));

  const coreX0: number[] = [];
  const coreX1: number[] = [];
  for (let tx = 0; tx < tilesX; tx += 1) {
    const x0 = tx * tileSize;
    coreX0.push(x0);
    coreX1.push(Math.min(cleanW, x0 + tileSize));
  }

  const coreY0: number[] = [];
  const coreY1: number[] = [];
  for (let ty = 0; ty < tilesY; ty += 1) {
    const y0 = ty * tileSize;
    coreY0.push(y0);
    coreY1.push(Math.min(cleanH, y0 + tileSize));
  }

  // Reserve up to 4 input pixels (= 16px half-width, 32px full crossfade at 4x) for feathering
  // while keeping at least (tilePad - 4) = 12 input pixels discarded as pure conv context border.
  const maxBlendIn = Math.min(4, Math.floor(tilePad / 2));

  const seamHalfX: number[] = new Array(tilesX + 1).fill(0);
  for (let tx = 1; tx < tilesX; tx += 1) {
    const prevW = coreX1[tx - 1] - coreX0[tx - 1];
    const curW = coreX1[tx] - coreX0[tx];
    seamHalfX[tx] = Math.min(maxBlendIn, Math.floor(prevW / 2), Math.floor(curW / 2));
  }

  const seamHalfY: number[] = new Array(tilesY + 1).fill(0);
  for (let ty = 1; ty < tilesY; ty += 1) {
    const prevH = coreY1[ty - 1] - coreY0[ty - 1];
    const curH = coreY1[ty] - coreY0[ty];
    seamHalfY[ty] = Math.min(maxBlendIn, Math.floor(prevH / 2), Math.floor(curH / 2));
  }

  const tiles: UpscaleTilePlan[] = [];
  let index = 0;
  for (let ty = 0; ty < tilesY; ty += 1) {
    const cy0 = coreY0[ty];
    const cy1 = coreY1[ty];
    const padY0 = Math.max(0, cy0 - tilePad);
    const padY1 = Math.min(cleanH, cy1 + tilePad);
    const topBlendOut = seamHalfY[ty] * scale;
    const bottomBlendOut = seamHalfY[ty + 1] * scale;
    const outY0 = cy0 * scale - topBlendOut;
    const outY1 = cy1 * scale + bottomBlendOut;

    for (let tx = 0; tx < tilesX; tx += 1) {
      const cx0 = coreX0[tx];
      const cx1 = coreX1[tx];
      const padX0 = Math.max(0, cx0 - tilePad);
      const padX1 = Math.min(cleanW, cx1 + tilePad);
      const leftBlendOut = seamHalfX[tx] * scale;
      const rightBlendOut = seamHalfX[tx + 1] * scale;
      const outX0 = cx0 * scale - leftBlendOut;
      const outX1 = cx1 * scale + rightBlendOut;

      tiles.push({
        index,
        padX0,
        padY0,
        inputWidth: padX1 - padX0,
        inputHeight: padY1 - padY0,
        outX0,
        outY0,
        outWidth: outX1 - outX0,
        outHeight: outY1 - outY0,
        tileOutX0: outX0 - padX0 * scale,
        tileOutY0: outY0 - padY0 * scale,
        leftBlendOut,
        rightBlendOut,
        topBlendOut,
        bottomBlendOut,
      });
      index += 1;
    }
  }

  return {
    tiles,
    tilesX,
    tilesY,
    tileSize,
    tilePad,
    outWidth: cleanW * scale,
    outHeight: cleanH * scale,
  };
}

function lanczos2(x: number): number {
  const ax = Math.abs(x);
  if (ax < 1e-6) return 1.0;
  if (ax >= 2.0) return 0.0;
  const pix = Math.PI * ax;
  const halfPix = 0.5 * pix;
  return (Math.sin(pix) / pix) * (Math.sin(halfPix) / halfPix);
}

/**
 * Separable Lanczos-2 2x downsampler (e.g. 2048x2048 -> 1024x1024) for crisp 2x HD mode.
 */
export function downsampleRgba2x(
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

function getModelCacheName(asset: Pick<UpscalerAssetSpec, "key" | "filename" | "sha256">): string {
  const prefix = asset.sha256 ? asset.sha256.slice(0, 16).toLowerCase() : "asset";
  const safeName = asset.filename.replace(/[^A-Za-z0-9._-]/g, "_");
  return `${asset.key}-${prefix}-${safeName}`;
}

function buildAssetRequest(
  asset: UpscalerAssetSpec,
  options: Pick<UpscaleRuntimeOptions, "primaryGateway" | "fallbackGateway" | "preferLocal">,
): UpscaleAssetRequest {
  return {
    cacheName: getModelCacheName(asset),
    label: asset.label,
    urls: resolveUpscalerAssetUrls(asset, {
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      preferLocal: options.preferLocal,
    }),
    expectedBytes: asset.bytes,
    expectedSha256: asset.sha256,
  };
}

export async function checkUpscalerCacheStatus(
  asset: UpscalerAssetSpec = DEFAULT_REALESRGAN_MODEL.model,
): Promise<boolean> {
  const cacheName = getModelCacheName(asset);
  if (typeof navigator !== "undefined" && navigator.storage?.getDirectory) {
    try {
      const root = await navigator.storage.getDirectory();
      const dir = await root.getDirectoryHandle(UPSCALE_CACHE_NS);
      const fh = await dir.getFileHandle(cacheName);
      const file = await fh.getFile();
      if (asset.bytes > 0 ? file.size === asset.bytes : file.size > 0) {
        return true;
      }
    } catch {
      // Cache miss or unavailable OPFS
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(UPSCALE_CACHE_NS);
      const match = await cache.match(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(cacheName)}`);
      if (match) {
        const lenHeader = Number(match.headers?.get("Content-Length") || 0);
        if (asset.bytes <= 0 || lenHeader === asset.bytes) {
          return true;
        }
      }
    } catch {
      // Cache API unavailable
    }
  }
  return false;
}

async function decodeImageBlobToRgba(
  blob: Blob,
  maxInputEdge: number,
): Promise<{
  readonly rgba: Uint8ClampedArray<ArrayBuffer>;
  readonly width: number;
  readonly height: number;
}> {
  let srcWidth = 0;
  let srcHeight = 0;
  let drawSource: CanvasImageSource;
  let cleanupSource: () => void = () => {};

  if (typeof createImageBitmap === "function") {
    const bitmap = await createImageBitmap(blob);
    srcWidth = bitmap.width;
    srcHeight = bitmap.height;
    drawSource = bitmap;
    cleanupSource = () => bitmap.close();
  } else {
    const objectUrl = URL.createObjectURL(blob);
    try {
      const img = new Image();
      img.decoding = "async";
      await new Promise<void>((resolve, reject) => {
        img.onload = () => resolve();
        img.onerror = () => reject(new Error("Could not decode image for upscaling."));
        img.src = objectUrl;
      });
      srcWidth = img.naturalWidth || img.width;
      srcHeight = img.naturalHeight || img.height;
      drawSource = img;
      cleanupSource = () => URL.revokeObjectURL(objectUrl);
    } catch (err) {
      URL.revokeObjectURL(objectUrl);
      throw err;
    }
  }

  try {
    if (srcWidth <= 0 || srcHeight <= 0) {
      throw new Error("Input image has invalid dimensions.");
    }
    const maxEdge = Math.max(srcWidth, srcHeight);
    const ratio = maxInputEdge > 0 && maxEdge > maxInputEdge ? maxInputEdge / maxEdge : 1;
    const width = Math.max(1, Math.round(srcWidth * ratio));
    const height = Math.max(1, Math.round(srcHeight * ratio));

    const canvas = document.createElement("canvas");
    canvas.width = width;
    canvas.height = height;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) {
      throw new Error("Could not acquire 2D canvas context to decode input image.");
    }
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(drawSource, 0, 0, width, height);
    const imageData = ctx.getImageData(0, 0, width, height);
    const copied = new Uint8ClampedArray(new ArrayBuffer(imageData.data.byteLength));
    copied.set(imageData.data);
    canvas.width = 0;
    canvas.height = 0;
    return { rgba: copied, width, height };
  } finally {
    cleanupSource();
  }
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
    throw new Error("Could not acquire 2D canvas context for upscaled PNG export.");
  }
  ctx.putImageData(new ImageData(rgba, width, height), 0, 0);
  try {
    return await new Promise<Blob>((resolve, reject) => {
      canvas.toBlob((blob) => {
        if (blob) {
          resolve(blob);
        } else {
          reject(new Error("Canvas PNG encoding returned empty blob."));
        }
      }, "image/png");
    });
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}

export class RealEsrganUpscalerEngine {
  private worker: Worker | null = null;
  private nextReqId = 1;
  private loaded = false;
  private loadedCacheName: string | null = null;
  private activeBackend: ImageBackend | null = null;

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./upscale-worker.ts", import.meta.url), {
        type: "module",
      });
    }
    return this.worker;
  }

  private terminateWorkerImmediate(): void {
    this.loaded = false;
    this.loadedCacheName = null;
    this.activeBackend = null;
    if (!this.worker) return;
    const w = this.worker;
    this.worker = null;
    try {
      w.terminate();
    } catch {
      // Ignore terminate errors
    }
  }

  public isLoaded(): boolean {
    return this.loaded;
  }

  public getBackend(): ImageBackend | null {
    return this.activeBackend;
  }

  public async load(
    options: UpscaleRuntimeOptions,
    signal?: AbortSignal,
  ): Promise<{ readonly backend: ImageBackend; readonly fromCache: boolean }> {
    const asset = options.modelAsset ?? DEFAULT_REALESRGAN_MODEL.model;
    if (!isUpscalerAvailable(asset, { preferLocal: options.preferLocal })) {
      throw new Error("Real-ESRGAN 4x HD upscaler is not available on this host yet.");
    }

    const assetReq = buildAssetRequest(asset, options);
    if (this.loaded && this.activeBackend && this.loadedCacheName === assetReq.cacheName) {
      return { backend: this.activeBackend, fromCache: true };
    }

    if (signal?.aborted) {
      throw signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const cap = await probeImageBackendCapability();
    if (signal?.aborted) {
      throw signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const ortUrls = resolveOrtWasmUrls({
      backend: cap.preferred,
      gateway: options.primaryGateway,
    });
    const fallbackOrtWasmUrl = supportsBinaryMediaGateway(options.fallbackGateway)
      ? resolveOrtWasmUrls({
          variant: ortUrls.variant,
          gateway: options.fallbackGateway,
        }).wasmUrl
      : undefined;

    const numThreads = cap.crossOriginIsolated ? Math.min(4, resolveDefaultThreads()) : 1;
    const worker = this.ensureWorker();
    const reqId = this.nextReqId++;

    return await new Promise((resolve, reject) => {
      let settled = false;
      const cleanup = () => {
        worker.removeEventListener("message", onMessage);
        worker.removeEventListener("error", onError);
        signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = () => {
        if (settled) return;
        settled = true;
        cleanup();
        this.terminateWorkerImmediate();
        reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
      };
      const onError = (ev: ErrorEvent) => {
        if (settled) return;
        settled = true;
        cleanup();
        this.terminateWorkerImmediate();
        reject(new Error(ev.message || "Real-ESRGAN upscaler worker failed."));
      };
      const onMessage = (ev: MessageEvent<UpscaleWorkerResponse>) => {
        const msg = ev.data;
        if (msg.id !== reqId) return;
        if (msg.type === "progress") {
          options.onProgress?.(msg);
        } else if (msg.type === "loaded") {
          if (settled) return;
          settled = true;
          cleanup();
          this.loaded = true;
          this.loadedCacheName = assetReq.cacheName;
          this.activeBackend = msg.backend;
          resolve({ backend: msg.backend, fromCache: msg.fromCache });
        } else if (msg.type === "error") {
          if (settled) return;
          settled = true;
          cleanup();
          reject(
            msg.aborted
              ? (signal?.reason ?? new DOMException("Aborted", "AbortError"))
              : new Error(msg.message),
          );
        }
      };

      if (signal?.aborted) {
        settled = true;
        reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
        return;
      }
      signal?.addEventListener("abort", onAbort, { once: true });
      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);

      const payload: UpscaleWorkerRequest = {
        id: reqId,
        type: "load",
        modelAsset: assetReq,
        ortConfig: {
          variant: ortUrls.variant,
          mjsUrl: ortUrls.mjsUrl,
          wasmUrl: ortUrls.wasmUrl,
          fallbackWasmUrl:
            fallbackOrtWasmUrl && fallbackOrtWasmUrl !== ortUrls.wasmUrl
              ? fallbackOrtWasmUrl
              : undefined,
          isRemoteWasm: ortUrls.isRemoteWasm,
          cacheName: `ort-${ortUrls.variant}-${ortUrls.sig.slice(0, 16)}.wasm`,
          expectedBytes: ortUrls.expectedBytes,
          expectedSha256: ortUrls.expectedSha256,
          numThreads,
          preferWebGpu: cap.preferred === "webgpu",
        },
        strictSha256: options.strictSha256,
      };
      worker.postMessage(payload);
    });
  }

  public async upscale(input: Blob, options: UpscaleImageOptions): Promise<UpscaleResult> {
    const startedAt = performance.now();
    const lowMem = shouldUseLowMemoryStaging();
    const scale: UpscaleOutputScale = options.scale ?? 4;
    const tileSize = options.tileSize ?? resolveDefaultUpscaleTileSize(lowMem);
    const tilePad = options.tilePad ?? UPSCALE_DEFAULT_TILE_PAD;
    const maxInputEdge =
      options.maxInputEdge ?? (lowMem ? UPSCALE_MOBILE_MAX_INPUT_EDGE : UPSCALE_DESKTOP_MAX_INPUT_EDGE);
    const asset = options.modelAsset ?? DEFAULT_REALESRGAN_MODEL.model;
    const assetReq = buildAssetRequest(asset, options);

    await this.load(options, options.signal);
    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const decoded = await decodeImageBlobToRgba(input, maxInputEdge);
    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const grid = computeUpscaleTileGrid(decoded.width, decoded.height, {
      tileSize,
      tilePad,
      nativeScale: UPSCALE_NATIVE_SCALE,
    });

    const worker = this.ensureWorker();
    const reqId = this.nextReqId++;
    const rgbaBuffer = decoded.rgba.buffer;

    const workerRes = await new Promise<{
      readonly rgba: Uint8ClampedArray<ArrayBuffer>;
      readonly width: number;
      readonly height: number;
      readonly backend: ImageBackend;
      readonly tileCount: number;
    }>((resolve, reject) => {
      let settled = false;
      const cleanup = () => {
        worker.removeEventListener("message", onMessage);
        worker.removeEventListener("error", onError);
        options.signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = () => {
        if (settled) return;
        settled = true;
        cleanup();
        try {
          worker.postMessage({ id: reqId, type: "abort" } satisfies UpscaleWorkerRequest);
        } catch {
          // Ignore postMessage failure on abort
        }
        this.terminateWorkerImmediate();
        reject(options.signal?.reason ?? new DOMException("Aborted", "AbortError"));
      };
      const onError = (ev: ErrorEvent) => {
        if (settled) return;
        settled = true;
        cleanup();
        this.terminateWorkerImmediate();
        reject(new Error(ev.message || "Real-ESRGAN upscaling failed."));
      };
      const onMessage = (ev: MessageEvent<UpscaleWorkerResponse>) => {
        const msg = ev.data;
        if (msg.id !== reqId) return;
        if (msg.type === "progress") {
          options.onProgress?.(msg);
        } else if (msg.type === "upscaled") {
          if (settled) return;
          settled = true;
          cleanup();
          this.activeBackend = msg.backend;
          resolve({
            rgba: new Uint8ClampedArray(msg.rgbaBuffer),
            width: msg.width,
            height: msg.height,
            backend: msg.backend,
            tileCount: msg.tileCount,
          });
        } else if (msg.type === "error") {
          if (settled) return;
          settled = true;
          cleanup();
          reject(
            msg.aborted
              ? (options.signal?.reason ?? new DOMException("Aborted", "AbortError"))
              : new Error(msg.message),
          );
        }
      };

      if (options.signal?.aborted) {
        settled = true;
        reject(options.signal.reason ?? new DOMException("Aborted", "AbortError"));
        return;
      }
      options.signal?.addEventListener("abort", onAbort, { once: true });
      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);

      const payload: UpscaleWorkerRequest = {
        id: reqId,
        type: "upscale",
        rgbaBuffer,
        width: decoded.width,
        height: decoded.height,
        nativeScale: UPSCALE_NATIVE_SCALE,
        outputScale: scale,
        tiles: grid.tiles,
        modelAsset: assetReq,
        strictSha256: options.strictSha256,
      };
      worker.postMessage(payload, [rgbaBuffer]);
    });

    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    options.onProgress?.({
      phase: "encoding",
      loaded: workerRes.tileCount,
      total: workerRes.tileCount,
      percent: 100,
      tileIndex: workerRes.tileCount,
      totalTiles: workerRes.tileCount,
      message: `Encoding ${workerRes.width}x${workerRes.height} PNG...`,
      fromCache: true,
      backend: workerRes.backend,
    });

    const blob = await rgbaToPngBlob(workerRes.rgba, workerRes.width, workerRes.height);

    // Release mobile worker heap immediately after upscaling so phones stay below Jetsam RAM caps.
    if (lowMem) {
      await this.unload();
    }

    return {
      blob,
      width: workerRes.width,
      height: workerRes.height,
      elapsedMs: Math.max(1, Math.round(performance.now() - startedAt)),
      backend: workerRes.backend,
      scale,
      tileCount: workerRes.tileCount,
    };
  }

  public async unload(): Promise<void> {
    this.terminateWorkerImmediate();
  }
}

export const upscaleRuntime = new RealEsrganUpscalerEngine();

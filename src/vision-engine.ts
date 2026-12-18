// Main-thread runtime manager for LFM2-VL-450M offline Vision & Live Camera.

import { computeLfm2ImageGrid } from "./bpe-tokenizer.ts";
import {
  DEFAULT_GATEWAY,
  FALLBACK_GATEWAY,
  LFM2_VL_MODEL,
  resolveDefaultThreads,
} from "./config.ts";
import {
  isValidSignature,
  normalizeBaseUrl,
  supportsBinaryMediaGateway,
} from "./forever-magnet.ts";
import { resolveOrtWasmUrls } from "./ort-wasm-urls.ts";
import type { ImageBackend, VoiceAssetSpec } from "./types.ts";
import type {
  VisionAssetRequest,
  VisionWorkerRequest,
  VisionWorkerResponse,
} from "./vision-worker.ts";

export interface VisionLoadProgress {
  readonly phase: "checking" | "downloading" | "verifying" | "initializing" | "ready";
  readonly loaded: number;
  readonly total: number;
  readonly message: string;
  readonly fromCache: boolean;
  readonly backend?: ImageBackend;
}

export interface VisionRuntimeOptions {
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly preferLocal: boolean;
  readonly strictSha256: boolean;
  readonly onProgress?: (event: VisionLoadProgress) => void;
}

function resolveAssetUrls(
  asset: VoiceAssetSpec,
  options: {
    readonly primaryGateway: string;
    readonly fallbackGateway: string;
    readonly preferLocal: boolean;
  },
): readonly string[] {
  const urls: string[] = [];
  const base = typeof document !== "undefined" ? document.baseURI : "http://localhost/";
  const localUrl = asset.localPath ? new URL(asset.localPath, base).href : null;
  const sig = asset.sourceSig?.trim() ?? "";
  const primary = normalizeBaseUrl(options.primaryGateway || DEFAULT_GATEWAY);
  const fallback = normalizeBaseUrl(options.fallbackGateway || FALLBACK_GATEWAY);

  const push = (u: string | null) => {
    if (u && !urls.includes(u)) urls.push(u);
  };

  if (options.preferLocal) push(localUrl);
  if (isValidSignature(sig)) {
    push(`${primary}/media/${encodeURIComponent(sig)}`);
    if (fallback && fallback !== primary && supportsBinaryMediaGateway(fallback)) {
      push(`${fallback}/media/${encodeURIComponent(sig)}`);
    }
  }
  if (!options.preferLocal) push(localUrl);
  return urls;
}

function toAssetReq(
  asset: VoiceAssetSpec,
  options: VisionRuntimeOptions,
  externalPath?: string,
): VisionAssetRequest {
  return {
    cacheName: `${asset.key}-${asset.filename}`,
    externalPath,
    label: asset.label,
    urls: resolveAssetUrls(asset, options),
    expectedBytes: asset.bytes,
    expectedSha256: asset.sha256,
  };
}

export async function decodeImageDataUrlToRgba(
  dataUrl: string,
  maxPatches = 576,
): Promise<{
  readonly rgba: Uint8ClampedArray;
  readonly width: number;
  readonly height: number;
}> {
  const img = new Image();
  img.decoding = "async";
  await new Promise<void>((resolve, reject) => {
    img.onload = () => resolve();
    img.onerror = () => reject(new Error("Could not decode image."));
    img.src = dataUrl;
  });

  const grid = computeLfm2ImageGrid(img.naturalWidth || img.width, img.naturalHeight || img.height, maxPatches);
  const canvas = document.createElement("canvas");
  canvas.width = grid.width;
  canvas.height = grid.height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) throw new Error("Canvas 2D context unavailable.");
  ctx.imageSmoothingEnabled = true;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(img, 0, 0, grid.width, grid.height);
  const imageData = ctx.getImageData(0, 0, grid.width, grid.height);
  return { rgba: imageData.data, width: grid.width, height: grid.height };
}

export function captureVideoFrameToDataUrl(
  video: HTMLVideoElement,
  maxEdge = 512,
): { readonly dataUrl: string; readonly width: number; readonly height: number } | null {
  const vw = video.videoWidth;
  const vh = video.videoHeight;
  if (!vw || !vh) return null;

  const scale = Math.min(1, maxEdge / Math.max(vw, vh));
  const width = Math.max(64, Math.round(vw * scale));
  const height = Math.max(64, Math.round(vh * scale));
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) return null;
  ctx.drawImage(video, 0, 0, width, height);
  return { dataUrl: canvas.toDataURL("image/jpeg", 0.85), width, height };
}

class OfflineVisionRuntime {
  private worker: Worker | null = null;
  private nextReqId = 1;
  private loaded = false;
  private activeBackend: ImageBackend | null = null;
  private loadPromise: Promise<{ readonly backend: ImageBackend; readonly fromCache: boolean }> | null =
    null;

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./vision-worker.ts", import.meta.url), {
        type: "module",
      });
    }
    return this.worker;
  }

  public isLoaded(): boolean {
    return this.loaded;
  }

  public getBackend(): ImageBackend | null {
    return this.activeBackend;
  }

  public async ensureLoaded(
    options: VisionRuntimeOptions,
    signal?: AbortSignal,
  ): Promise<{ readonly backend: ImageBackend; readonly fromCache: boolean }> {
    if (this.loaded && this.activeBackend) {
      return { backend: this.activeBackend, fromCache: true };
    }
    if (this.loadPromise) return this.loadPromise;

    const promise = (async () => {
      const worker = this.ensureWorker();
      const hasGpu = typeof navigator !== "undefined" && "gpu" in navigator;
      const ortUrls = resolveOrtWasmUrls({
        backend: hasGpu ? "webgpu" : "wasm",
        gateway: options.primaryGateway,
      });
      const numThreads =
        typeof crossOriginIsolated !== "undefined" && crossOriginIsolated
          ? Math.min(4, resolveDefaultThreads())
          : 1;

      const reqId = this.nextReqId++;
      return await new Promise<{ readonly backend: ImageBackend; readonly fromCache: boolean }>(
        (resolve, reject) => {
          const cleanup = () => {
            worker.removeEventListener("message", onMessage);
            worker.removeEventListener("error", onError);
            signal?.removeEventListener("abort", onAbort);
          };
          const onAbort = () => {
            cleanup();
            reject(signal?.reason ?? new DOMException("Aborted", "AbortError"));
          };
          const onError = (ev: ErrorEvent) => {
            cleanup();
            reject(new Error(ev.message || "Vision worker crashed."));
          };
          const onMessage = (ev: MessageEvent<VisionWorkerResponse>) => {
            const msg = ev.data;
            if (msg.id !== reqId) return;
            if (msg.type === "progress") {
              options.onProgress?.(msg);
            } else if (msg.type === "loaded") {
              cleanup();
              this.loaded = true;
              this.activeBackend = msg.backend;
              resolve({ backend: msg.backend, fromCache: msg.fromCache });
            } else if (msg.type === "error") {
              cleanup();
              reject(new Error(msg.message));
            }
          };

          if (signal?.aborted) {
            reject(signal.reason ?? new DOMException("Aborted", "AbortError"));
            return;
          }
          signal?.addEventListener("abort", onAbort, { once: true });
          worker.addEventListener("message", onMessage);
          worker.addEventListener("error", onError);

          const payload: VisionWorkerRequest = {
            id: reqId,
            type: "load",
            tokenizerAsset: toAssetReq(LFM2_VL_MODEL.tokenizer, options),
            visionGraph: toAssetReq(LFM2_VL_MODEL.visionEncoder, options),
            visionData: toAssetReq(
              LFM2_VL_MODEL.visionEncoderData,
              options,
              "vision_encoder_q4.onnx_data",
            ),
            embedGraph: toAssetReq(LFM2_VL_MODEL.embedTokens, options),
            embedData: toAssetReq(
              LFM2_VL_MODEL.embedTokensData,
              options,
              "embed_tokens_fp16.onnx_data",
            ),
            decoderGraph: toAssetReq(LFM2_VL_MODEL.decoder, options),
            decoderData: toAssetReq(
              LFM2_VL_MODEL.decoderData,
              options,
              "decoder_model_merged_q4.onnx_data",
            ),
            ortConfig: {
              mjsUrl: ortUrls.mjsUrl,
              wasmUrl: ortUrls.wasmUrl,
              isRemoteWasm: ortUrls.isRemoteWasm,
              cacheName: `ort-${ortUrls.variant}-${ortUrls.expectedBytes}`,
              expectedBytes: ortUrls.expectedBytes,
              expectedSha256: ortUrls.expectedSha256,
              numThreads,
              preferWebGpu: hasGpu,
            },
            strictSha256: options.strictSha256,
          };
          worker.postMessage(payload);
        },
      );
    })();

    this.loadPromise = promise;
    try {
      return await promise;
    } finally {
      if (this.loadPromise === promise) {
        this.loadPromise = null;
      }
    }
  }

  public async describeImage(options: {
    readonly imageDataUrl: string;
    readonly prompt: string;
    readonly systemPrompt?: string;
    readonly maxPatches?: number;
    readonly maxNewTokens?: number;
    readonly temperature?: number;
    readonly runtime: VisionRuntimeOptions;
    readonly signal?: AbortSignal;
    readonly onToken?: (update: {
      readonly text: string;
      readonly tokenCount: number;
      readonly liveTokPerSec: number;
    }) => void;
  }): Promise<{
    readonly text: string;
    readonly tokenCount: number;
    readonly tokensPerSecond: number;
    readonly visionMs: number;
    readonly elapsedMs: number;
    readonly aborted: boolean;
    readonly backend: ImageBackend;
  }> {
    await this.ensureLoaded(options.runtime, options.signal);
    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const { rgba, width, height } = await decodeImageDataUrlToRgba(
      options.imageDataUrl,
      options.maxPatches ?? 576,
    );
    const worker = this.ensureWorker();
    const reqId = this.nextReqId++;

    return await new Promise((resolve, reject) => {
      const cleanup = () => {
        worker.removeEventListener("message", onMessage);
        worker.removeEventListener("error", onError);
        options.signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = () => {
        worker.postMessage({ id: reqId, type: "abort" } satisfies VisionWorkerRequest);
      };
      const onError = (ev: ErrorEvent) => {
        cleanup();
        reject(new Error(ev.message || "Vision inference failed."));
      };
      const onMessage = (ev: MessageEvent<VisionWorkerResponse>) => {
        const msg = ev.data;
        if (msg.id !== reqId) return;
        if (msg.type === "token") {
          options.onToken?.({
            text: msg.text,
            tokenCount: msg.tokenCount,
            liveTokPerSec: msg.liveTokPerSec,
          });
        } else if (msg.type === "done") {
          cleanup();
          resolve({
            text: msg.text,
            tokenCount: msg.tokenCount,
            tokensPerSecond: msg.tokensPerSecond,
            visionMs: msg.visionMs,
            elapsedMs: msg.elapsedMs,
            aborted: msg.aborted,
            backend: msg.backend,
          });
        } else if (msg.type === "error") {
          cleanup();
          reject(new Error(msg.message));
        }
      };

      options.signal?.addEventListener("abort", onAbort, { once: true });
      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);

      const payload: VisionWorkerRequest = {
        id: reqId,
        type: "generate",
        rgba,
        width,
        height,
        prompt: options.prompt.trim() || "Describe what you see clearly and concisely.",
        systemPrompt:
          options.systemPrompt ??
          "You are a helpful, accurate vision assistant running locally in the browser.",
        maxNewTokens: options.maxNewTokens ?? 220,
        temperature: options.temperature ?? 0.15,
      };
      worker.postMessage(payload, [rgba.buffer]);
    });
  }

  public async unload(): Promise<void> {
    this.loaded = false;
    this.activeBackend = null;
    if (!this.worker) return;
    const worker = this.worker;
    this.worker = null;
    try {
      worker.terminate();
    } catch {
      // ignore
    }
  }
}

export const visionRuntime = new OfflineVisionRuntime();

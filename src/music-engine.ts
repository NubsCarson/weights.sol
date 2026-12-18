// Main-thread runtime manager for Meta MusicGen-Small (Q4/INT8 ONNX) offline music generation.

import {
  DEFAULT_GATEWAY,
  FALLBACK_GATEWAY,
  MUSICGEN_SMALL_MODEL,
  resolveDefaultThreads,
} from "./config.ts";
import {
  isValidSignature,
  normalizeBaseUrl,
  supportsBinaryMediaGateway,
} from "./forever-magnet.ts";
import { resolveOrtWasmUrls } from "./ort-wasm-urls.ts";
import { computeWaveformPeaks, encodeMonoPcmToWavBlob } from "./unigram-tokenizer.ts";
import type { ImageBackend, VoiceAssetSpec } from "./types.ts";
import type {
  MusicAssetRequest,
  MusicWorkerRequest,
  MusicWorkerResponse,
} from "./music-worker.ts";

export interface MusicProgressEvent {
  readonly phase:
    | "checking"
    | "downloading"
    | "verifying"
    | "initializing"
    | "generating"
    | "decoding"
    | "ready";
  readonly loaded: number;
  readonly total: number;
  readonly message: string;
  readonly fromCache: boolean;
  readonly backend?: ImageBackend;
}

export interface MusicRuntimeOptions {
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly preferLocal: boolean;
  readonly strictSha256: boolean;
  readonly onProgress?: (event: MusicProgressEvent) => void;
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

function toAssetReq(asset: VoiceAssetSpec, options: MusicRuntimeOptions): MusicAssetRequest {
  return {
    cacheName: `${asset.key}-${asset.filename}`,
    label: asset.label,
    urls: resolveAssetUrls(asset, options),
    expectedBytes: asset.bytes,
    expectedSha256: asset.sha256,
  };
}

class OfflineMusicRuntime {
  private worker: Worker | null = null;
  private nextReqId = 1;
  private loaded = false;
  private activeBackend: ImageBackend | null = null;

  private ensureWorker(): Worker {
    if (!this.worker) {
      this.worker = new Worker(new URL("./music-worker.ts", import.meta.url), {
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
    options: MusicRuntimeOptions,
    signal?: AbortSignal,
  ): Promise<{ readonly backend: ImageBackend; readonly fromCache: boolean }> {
    if (this.loaded && this.activeBackend) {
      return { backend: this.activeBackend, fromCache: true };
    }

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
    return await new Promise((resolve, reject) => {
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
        reject(new Error(ev.message || "Music worker crashed."));
      };
      const onMessage = (ev: MessageEvent<MusicWorkerResponse>) => {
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

      const payload: MusicWorkerRequest = {
        id: reqId,
        type: "load",
        tokenizerAsset: toAssetReq(MUSICGEN_SMALL_MODEL.tokenizer, options),
        textEncoderAsset: toAssetReq(MUSICGEN_SMALL_MODEL.textEncoder, options),
        decoderAsset: toAssetReq(MUSICGEN_SMALL_MODEL.decoder, options),
        encodecAsset: toAssetReq(MUSICGEN_SMALL_MODEL.encodecDecode, options),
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
    });
  }

  public async generateTrack(options: {
    readonly prompt: string;
    readonly durationSec: number;
    readonly seed: number;
    readonly guidanceScale?: number;
    readonly temperature?: number;
    readonly topK?: number;
    readonly runtime: MusicRuntimeOptions;
    readonly signal?: AbortSignal;
  }): Promise<{
    readonly wavBlob: Blob;
    readonly peaks: readonly number[];
    readonly durationSec: number;
    readonly sampleRate: number;
    readonly elapsedMs: number;
    readonly backend: ImageBackend;
    readonly seed: number;
  }> {
    await this.ensureLoaded(options.runtime, options.signal);
    if (options.signal?.aborted) {
      throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
    }

    const worker = this.ensureWorker();
    const reqId = this.nextReqId++;

    return await new Promise((resolve, reject) => {
      const cleanup = () => {
        worker.removeEventListener("message", onMessage);
        worker.removeEventListener("error", onError);
        options.signal?.removeEventListener("abort", onAbort);
      };
      const onAbort = () => {
        worker.postMessage({ id: reqId, type: "abort" } satisfies MusicWorkerRequest);
      };
      const onError = (ev: ErrorEvent) => {
        cleanup();
        reject(new Error(ev.message || "Music generation failed."));
      };
      const onMessage = (ev: MessageEvent<MusicWorkerResponse>) => {
        const msg = ev.data;
        if (msg.id !== reqId) return;
        if (msg.type === "progress") {
          options.runtime.onProgress?.(msg);
        } else if (msg.type === "generated") {
          cleanup();
          const wavBlob = encodeMonoPcmToWavBlob(msg.pcm32k, msg.sampleRate);
          const peaks = computeWaveformPeaks(msg.pcm32k, 56);
          resolve({
            wavBlob,
            peaks,
            durationSec: msg.durationSec,
            sampleRate: msg.sampleRate,
            elapsedMs: msg.elapsedMs,
            backend: msg.backend,
            seed: options.seed,
          });
        } else if (msg.type === "error") {
          cleanup();
          reject(new Error(msg.message));
        }
      };

      options.signal?.addEventListener("abort", onAbort, { once: true });
      worker.addEventListener("message", onMessage);
      worker.addEventListener("error", onError);

      const payload: MusicWorkerRequest = {
        id: reqId,
        type: "generate",
        prompt: options.prompt.trim(),
        durationSec: options.durationSec,
        guidanceScale: options.guidanceScale ?? 3.0,
        temperature: options.temperature ?? 1.0,
        topK: options.topK ?? 250,
        seed: options.seed,
      };
      worker.postMessage(payload);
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

export const musicRuntime = new OfflineMusicRuntime();

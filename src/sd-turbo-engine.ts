// Local 4-step SD-Turbo Quality Image Engine (OpenCLIP Q4F16 + UNet Q4F16 + Full AutoencoderKL FP16)
// running directly via onnxruntime-web/webgpu with exact Diffusers EulerDiscreteScheduler (trailing).

import { ClipTokenizer } from "./clip-tokenizer.ts";
import { pickCandidateError } from "./candidate-error.ts";
import { SD_TURBO_IMAGE_MODEL, resolveDefaultThreads } from "./config.ts";
import { computeSha256Hex } from "./gguf-verify.ts";
import { resolveOrtWasmUrls } from "./ort-wasm-urls.ts";
import {
  generateGaussianLatents,
  probeImageBackendCapability,
  resolveSdxsAssetUrls,
  type ImageLoadProgress,
} from "./sdxs-engine.ts";
import type { ImageBackend, SdxsAssetSpec } from "./types.ts";

const SD_TURBO_SIZE = 512;
const LATENT_CHANNELS = 4;
const LATENT_SIZE = 64;
const LATENT_COUNT = LATENT_CHANNELS * LATENT_SIZE * LATENT_SIZE;
const VAE_SCALING_FACTOR = 0.18215;
const CACHE_NAMESPACE = "weights-sol-sdturbo-v1";
const SYNTHETIC_CACHE_ORIGIN = "https://weights.sol.local-cache/";

type OrtWebgpuModule = typeof import("onnxruntime-web/webgpu");
type OrtSession = import("onnxruntime-web/webgpu").InferenceSession;
type OrtTensor = import("onnxruntime-web/webgpu").Tensor;

export interface EulerSchedule {
  readonly timesteps: readonly number[];
  readonly sigmas: readonly number[]; // length = steps + 1, final sigma = 0
}

/**
 * Exact Diffusers EulerDiscreteScheduler (scaled_linear betas, trailing spacing, steps_offset=1)
 * matching stabilityai/sd-turbo scheduler_config.json.
 */
export function buildSdTurboEulerSchedule(steps = 4): EulerSchedule {
  const numTrainTimesteps = 1000;
  const sqrtStart = Math.sqrt(0.00085);
  const sqrtEnd = Math.sqrt(0.012);
  const sigmasAll = new Float64Array(numTrainTimesteps);

  let alphaCumprod = 1.0;
  for (let t = 0; t < numTrainTimesteps; t += 1) {
    const betaSqrt = sqrtStart + ((sqrtEnd - sqrtStart) * t) / (numTrainTimesteps - 1);
    const beta = betaSqrt * betaSqrt;
    alphaCumprod *= 1.0 - beta;
    sigmasAll[t] = Math.sqrt((1.0 - alphaCumprod) / alphaCumprod);
  }

  const clampedSteps = Math.max(1, Math.min(8, Math.round(steps)));
  const stepRatio = numTrainTimesteps / clampedSteps;
  const timesteps: number[] = [];
  const sigmas: number[] = [];
  for (let i = 0; i < clampedSteps; i += 1) {
    const t = Math.max(0, Math.min(numTrainTimesteps - 1, Math.round(numTrainTimesteps - 1 - i * stepRatio)));
    timesteps.push(t);
    sigmas.push(sigmasAll[t]);
  }
  sigmas.push(0.0);
  return { timesteps, sigmas };
}

function disposeSafe(t: OrtTensor | null | undefined): void {
  try {
    t?.dispose();
  } catch {
    // ignore
  }
}

async function openOpfsDir(): Promise<FileSystemDirectoryHandle | null> {
  if (typeof navigator === "undefined" || !navigator.storage?.getDirectory) return null;
  try {
    const root = await navigator.storage.getDirectory();
    return await root.getDirectoryHandle(CACHE_NAMESPACE, { create: true });
  } catch {
    return null;
  }
}

async function readCached(name: string, expectedBytes: number): Promise<Uint8Array<ArrayBuffer> | null> {
  const dir = await openOpfsDir();
  if (dir) {
    try {
      const fh = await dir.getFileHandle(name);
      const file = await fh.getFile();
      if (expectedBytes > 0 ? file.size === expectedBytes : file.size > 0) {
        return new Uint8Array(await file.arrayBuffer());
      }
      await dir.removeEntry(name).catch(() => {});
    } catch {
      // miss
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAMESPACE);
      const match = await cache.match(`${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(name)}`);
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

async function writeCached(name: string, bytes: Uint8Array<ArrayBuffer>): Promise<void> {
  const dir = await openOpfsDir();
  if (dir) {
    try {
      const fh = await dir.getFileHandle(name, { create: true });
      const w = await fh.createWritable();
      try {
        await w.write(bytes);
        await w.close();
        return;
      } catch {
        await w.abort().catch(() => {});
        await dir.removeEntry(name).catch(() => {});
      }
    } catch {
      // fallback
    }
  }
  if (typeof caches !== "undefined") {
    try {
      const cache = await caches.open(CACHE_NAMESPACE);
      await cache.put(
        `${SYNTHETIC_CACHE_ORIGIN}${encodeURIComponent(name)}`,
        new Response(bytes, { headers: { "Content-Type": "application/octet-stream" } }),
      );
    } catch {
      // ignore
    }
  }
}

function nchwSignedToRgba(data: Float32Array, width: number, height: number): Uint8ClampedArray {
  const plane = width * height;
  const rgba = new Uint8ClampedArray(plane * 4);
  for (let i = 0; i < plane; i += 1) {
    const r = Math.max(0, Math.min(255, Math.round((data[i] * 0.5 + 0.5) * 255)));
    const g = Math.max(0, Math.min(255, Math.round((data[plane + i] * 0.5 + 0.5) * 255)));
    const b = Math.max(0, Math.min(255, Math.round((data[plane * 2 + i] * 0.5 + 0.5) * 255)));
    const o = i * 4;
    rgba[o] = r;
    rgba[o + 1] = g;
    rgba[o + 2] = b;
    rgba[o + 3] = 255;
  }
  return rgba;
}

async function rgbaToPngBlob(rgba: Uint8ClampedArray, width: number, height: number): Promise<Blob> {
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d");
  if (!ctx) throw new Error("Canvas 2D context unavailable.");
  ctx.putImageData(new ImageData(new Uint8ClampedArray(rgba), width, height), 0, 0);
  return await new Promise<Blob>((resolve, reject) => {
    canvas.toBlob((b) => (b ? resolve(b) : reject(new Error("PNG encoding failed."))), "image/png");
  });
}

export class SdTurboImageEngine {
  private ort: OrtWebgpuModule | null = null;
  private tokenizer: ClipTokenizer | null = null;
  private textEncoder: OrtSession | null = null;
  private unet: OrtSession | null = null;
  private vaeDecoder: OrtSession | null = null;
  private activeBackend: ImageBackend | null = null;
  private ortWasmBlobUrl: string | null = null;

  public isLoaded(): boolean {
    return Boolean(this.tokenizer && this.textEncoder && this.unet && this.vaeDecoder);
  }

  public async unload(): Promise<void> {
    await Promise.all([
      this.textEncoder?.release().catch(() => {}),
      this.unet?.release().catch(() => {}),
      this.vaeDecoder?.release().catch(() => {}),
    ]);
    this.textEncoder = null;
    this.unet = null;
    this.vaeDecoder = null;
    this.activeBackend = null;
  }

  private async ensureOrt(options: {
    readonly primaryGateway: string;
    readonly backend: ImageBackend;
  }): Promise<OrtWebgpuModule> {
    if (this.ort) return this.ort;
    const ort = await import("onnxruntime-web/webgpu");
    const ortUrls = resolveOrtWasmUrls({
      backend: options.backend,
      gateway: options.primaryGateway,
    });
    let wasmUrl = ortUrls.wasmUrl;
    if (ortUrls.isRemoteWasm) {
      const cacheKey = `ort-${ortUrls.variant}-${ortUrls.expectedBytes}`;
      let bytes = await readCached(cacheKey, ortUrls.expectedBytes);
      if (!bytes) {
        const res = await fetch(ortUrls.wasmUrl, { mode: "cors", credentials: "omit" });
        if (!res.ok) throw new Error(`HTTP ${res.status} loading ONNX runtime.`);
        bytes = new Uint8Array(await res.arrayBuffer());
        await writeCached(cacheKey, bytes);
      }
      if (this.ortWasmBlobUrl) URL.revokeObjectURL(this.ortWasmBlobUrl);
      this.ortWasmBlobUrl = URL.createObjectURL(new Blob([bytes], { type: "application/wasm" }));
      wasmUrl = this.ortWasmBlobUrl;
    }
    ort.env.wasm.wasmPaths = { mjs: ortUrls.mjsUrl, wasm: wasmUrl };
    ort.env.wasm.numThreads =
      typeof crossOriginIsolated !== "undefined" && crossOriginIsolated
        ? Math.min(4, resolveDefaultThreads())
        : 1;
    ort.env.wasm.simd = true;
    ort.env.wasm.proxy = false;
    ort.env.logLevel = "error";
    this.ort = ort;
    return ort;
  }

  private async fetchAsset(
    asset: SdxsAssetSpec,
    options: {
      readonly primaryGateway: string;
      readonly fallbackGateway: string;
      readonly preferLocal: boolean;
      readonly strictSha256: boolean;
      readonly completedBytes: number;
      readonly totalBytes: number;
      readonly index: number;
      readonly totalAssets: number;
      readonly signal?: AbortSignal;
      readonly onProgress?: (event: ImageLoadProgress) => void;
    },
  ): Promise<{ readonly bytes: Uint8Array<ArrayBuffer>; readonly fromCache: boolean }> {
    const cacheName = `sdturbo-${asset.key}-${asset.filename}`;
    const cached = await readCached(cacheName, asset.bytes);
    if (cached) {
      options.onProgress?.({
        phase: "downloading",
        loaded: options.completedBytes + cached.byteLength,
        total: options.totalBytes,
        message: `Loaded ${asset.label} from cache (${options.index}/${options.totalAssets})`,
        fromCache: true,
      });
      return { bytes: cached, fromCache: true };
    }

    const candidates = resolveSdxsAssetUrls(asset, {
      primaryGateway: options.primaryGateway,
      fallbackGateway: options.fallbackGateway,
      preferLocal: options.preferLocal,
    });

    let lastErr: unknown = null;
    for (const url of candidates) {
      try {
        const res = await fetch(url, { mode: "cors", credentials: "omit", signal: options.signal });
        if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${asset.filename}`);
        const headerLen = Number(res.headers.get("content-length") || 0);
        const expected = headerLen > 0 ? headerLen : asset.bytes;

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
                options.onProgress?.({
                  phase: "downloading",
                  loaded: options.completedBytes + received,
                  total: options.totalBytes,
                  message: `Downloading ${asset.label} (${options.index}/${options.totalAssets})...`,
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

        if (options.strictSha256 && asset.sha256) {
          const actual = await computeSha256Hex(out.buffer);
          if (actual !== asset.sha256.toLowerCase()) {
            throw new Error(`SHA-256 mismatch for ${asset.filename}`);
          }
        }
        await writeCached(cacheName, out);
        return { bytes: out, fromCache: false };
      } catch (err) {
        if (options.signal?.aborted) throw err;
        lastErr = pickCandidateError(lastErr, err);
      }
    }
    throw lastErr instanceof Error ? lastErr : new Error(`Failed to fetch ${asset.filename}`);
  }

  public async load(options: {
    readonly primaryGateway: string;
    readonly fallbackGateway: string;
    readonly preferLocal: boolean;
    readonly strictSha256: boolean;
    readonly signal?: AbortSignal;
    readonly onProgress?: (event: ImageLoadProgress) => void;
  }): Promise<{ readonly backend: ImageBackend; readonly fromCache: boolean }> {
    if (this.isLoaded() && this.activeBackend) {
      return { backend: this.activeBackend, fromCache: true };
    }

    const cap = await probeImageBackendCapability();
    const backend: ImageBackend = cap.preferred;
    if (backend !== "webgpu") {
      throw new Error(
        "SD-Turbo Quality mode requires WebGPU (desktop browser). Switch to Fast (SDXS-512) on WASM CPU devices.",
      );
    }

    options.onProgress?.({
      phase: "checking",
      loaded: 0,
      total: SD_TURBO_IMAGE_MODEL.totalBytes,
      message: "Preparing SD-Turbo (4-step Quality)...",
      fromCache: false,
      backend,
    });

    const ort = await this.ensureOrt({ primaryGateway: options.primaryGateway, backend });
    const assets = SD_TURBO_IMAGE_MODEL.assets;
    const totalBytes = SD_TURBO_IMAGE_MODEL.totalBytes;

    let completedBytes = 0;
    let allFromCache = true;
    let vocabJson: Record<string, number> | null = null;
    let mergesText: string | null = null;

    const sessOpts = {
      executionProviders: ["webgpu" as const],
      graphOptimizationLevel: "all" as const,
      logSeverityLevel: 3 as const,
    };

    try {
      for (let i = 0; i < assets.length; i += 1) {
        const asset = assets[i];
        if (options.signal?.aborted) {
          throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
        }
        const { bytes, fromCache } = await this.fetchAsset(asset, {
          primaryGateway: options.primaryGateway,
          fallbackGateway: options.fallbackGateway,
          preferLocal: options.preferLocal,
          strictSha256: options.strictSha256,
          completedBytes,
          totalBytes,
          index: i + 1,
          totalAssets: assets.length,
          signal: options.signal,
          onProgress: options.onProgress,
        });
        if (!fromCache) allFromCache = false;
        completedBytes += bytes.byteLength;

        if (asset.key === "vocab") {
          vocabJson = JSON.parse(new TextDecoder("utf-8").decode(bytes)) as Record<string, number>;
        } else if (asset.key === "merges") {
          mergesText = new TextDecoder("utf-8").decode(bytes);
          if (vocabJson) {
            // SD 2.1 OpenCLIP pads with token 0 ("!").
            this.tokenizer = new ClipTokenizer(vocabJson, mergesText, { padTokenId: 0 });
            vocabJson = null;
            mergesText = null;
          }
        } else {
          options.onProgress?.({
            phase: "initializing",
            loaded: completedBytes,
            total: totalBytes,
            message: `Initializing ${asset.label} on WebGPU...`,
            fromCache: allFromCache,
            backend,
          });
          const session = await ort.InferenceSession.create(bytes, sessOpts);
          if (asset.key === "textEncoder") this.textEncoder = session;
          else if (asset.key === "unet") this.unet = session;
          else this.vaeDecoder = session;
        }
      }

      if (!this.tokenizer && vocabJson && mergesText) {
        this.tokenizer = new ClipTokenizer(vocabJson, mergesText, { padTokenId: 0 });
      }
      this.activeBackend = backend;

      options.onProgress?.({
        phase: "ready",
        loaded: totalBytes,
        total: totalBytes,
        message: "SD-Turbo (4-step Quality) ready on WebGPU.",
        fromCache: allFromCache,
        backend,
      });

      return { backend, fromCache: allFromCache };
    } catch (error) {
      await this.unload();
      throw error;
    }
  }

  public async generate(options: {
    readonly prompt: string;
    readonly seed: number;
    readonly steps?: number;
    readonly primaryGateway: string;
    readonly fallbackGateway: string;
    readonly preferLocal: boolean;
    readonly strictSha256: boolean;
    readonly signal?: AbortSignal;
    readonly onProgress?: (event: ImageLoadProgress) => void;
  }): Promise<{
    readonly blob: Blob;
    readonly prompt: string;
    readonly seed: number;
    readonly backend: ImageBackend;
    readonly elapsedMs: number;
  }> {
    if (!this.isLoaded()) {
      await this.load(options);
    }
    if (!this.ort || !this.tokenizer || !this.textEncoder || !this.unet || !this.vaeDecoder) {
      throw new Error("SD-Turbo sessions are not loaded.");
    }

    const ort = this.ort;
    const steps = options.steps ?? SD_TURBO_IMAGE_MODEL.steps;
    const schedule = buildSdTurboEulerSchedule(steps);
    const startedAt = performance.now();

    const inputIds = this.tokenizer.encodeInt32(options.prompt);
    const clipIn = new ort.Tensor("int32", inputIds, [1, 77]);
    let clipOut: Record<string, OrtTensor> | null = null;
    let hiddenTensor: OrtTensor | null = null;

    try {
      clipOut = await this.textEncoder.run({ input_ids: clipIn });
      hiddenTensor = clipOut.last_hidden_state;

      const latents = generateGaussianLatents(LATENT_COUNT, options.seed, schedule.sigmas[0]);
      const scaled = new Float32Array(LATENT_COUNT);

      for (let i = 0; i < schedule.timesteps.length; i += 1) {
        if (options.signal?.aborted) {
          throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
        }
        const t = schedule.timesteps[i];
        const sigma = schedule.sigmas[i];
        const sigmaNext = schedule.sigmas[i + 1];
        const invScale = 1.0 / Math.sqrt(sigma * sigma + 1.0);

        for (let j = 0; j < LATENT_COUNT; j += 1) {
          scaled[j] = latents[j] * invScale;
        }

        const sampleTensor = new ort.Tensor("float32", scaled.slice(), [
          1,
          LATENT_CHANNELS,
          LATENT_SIZE,
          LATENT_SIZE,
        ]);
        const timestepTensor = new ort.Tensor("int64", new BigInt64Array([BigInt(t)]), [1]);
        let unetOut: Record<string, OrtTensor> | null = null;
        try {
          unetOut = await this.unet.run({
            sample: sampleTensor,
            timestep: timestepTensor,
            encoder_hidden_states: hiddenTensor,
          });
          const eps = unetOut.out_sample.data as Float32Array;
          const dt = sigmaNext - sigma;
          for (let j = 0; j < LATENT_COUNT; j += 1) {
            latents[j] += eps[j] * dt;
          }
        } finally {
          disposeSafe(sampleTensor);
          disposeSafe(timestepTensor);
          disposeSafe(unetOut?.out_sample);
        }
      }

      if (options.signal?.aborted) {
        throw options.signal.reason ?? new DOMException("Aborted", "AbortError");
      }

      // Scale latents for full SD 2.1 AutoencoderKL VAE decoder.
      const vaeInput = new Float32Array(LATENT_COUNT);
      const invScaling = 1.0 / VAE_SCALING_FACTOR;
      for (let j = 0; j < LATENT_COUNT; j += 1) {
        vaeInput[j] = latents[j] * invScaling;
      }

      const vaeTensor = new ort.Tensor("float32", vaeInput, [
        1,
        LATENT_CHANNELS,
        LATENT_SIZE,
        LATENT_SIZE,
      ]);
      let vaeOut: Record<string, OrtTensor> | null = null;
      try {
        vaeOut = await this.vaeDecoder.run({ latent_sample: vaeTensor });
        const sample = (vaeOut.sample ?? Object.values(vaeOut)[0]).data as Float32Array;
        const rgba = nchwSignedToRgba(sample, SD_TURBO_SIZE, SD_TURBO_SIZE);
        const blob = await rgbaToPngBlob(rgba, SD_TURBO_SIZE, SD_TURBO_SIZE);
        return {
          blob,
          prompt: options.prompt,
          seed: options.seed,
          backend: this.activeBackend ?? "webgpu",
          elapsedMs: Math.max(1, Math.round(performance.now() - startedAt)),
        };
      } finally {
        disposeSafe(vaeTensor);
        if (vaeOut) {
          for (const t of Object.values(vaeOut)) disposeSafe(t);
        }
      }
    } finally {
      disposeSafe(clipIn);
      if (clipOut) {
        for (const t of Object.values(clipOut)) disposeSafe(t);
      }
    }
  }
}

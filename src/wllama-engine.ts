import { Wllama, WllamaAbortError, WllamaRuntimeError } from "@wllama/wllama";
import {
  DEFAULT_GATEWAY,
  DEFAULT_MAX_TOKENS_FAST,
  DEFAULT_MAX_TOKENS_THINKING,
  DEFAULT_N_CTX,
  DEFAULT_REASONING_BUDGET_TOKENS,
  WLLAMA_COMPAT_WASM_SIG,
  WLLAMA_WASM_SIG,
  resolveDefaultThreads,
} from "./config.ts";
import { isLoopbackHost, isValidSignature, normalizeBaseUrl } from "./forever-magnet.ts";
import {
  ModelInvalidHeaderError,
  downloadAndVerifyGgufBlob,
  verifyGgufHeader,
} from "./gguf-verify.ts";
import {
  estimateTokenCount,
  finalizeAssistantOutput,
  parseThinkOutput,
} from "./thinking.ts";

export interface LoadProgressEvent {
  readonly phase: "probing" | "verifying" | "downloading" | "initializing" | "ready";
  readonly loaded: number;
  readonly total: number;
  readonly message: string;
}

export class LocalModelRuntimeError extends Error {
  public readonly code = "LOCAL_RUNTIME_ERROR" as const;
  public readonly headerVerified = true;
  public readonly causeError?: unknown;

  public constructor(message: string, causeError?: unknown) {
    super(message);
    this.name = "LocalModelRuntimeError";
    this.causeError = causeError;
  }
}

export function isLocalModelRuntimeError(error: unknown): error is LocalModelRuntimeError {
  return (
    error instanceof LocalModelRuntimeError ||
    (Boolean(error) &&
      typeof error === "object" &&
      (error as { readonly code?: unknown }).code === "LOCAL_RUNTIME_ERROR")
  );
}

function getErrorNameAndMessage(error: unknown): { name: string; message: string } {
  const name =
    error && typeof error === "object" && "name" in error
      ? String((error as { readonly name?: unknown }).name ?? "")
      : "";
  const message =
    error instanceof Error
      ? error.message
      : error && typeof error === "object" && "message" in error
        ? String((error as { readonly message?: unknown }).message ?? "")
        : String(error ?? "");
  return { name, message };
}

export function isQuotaStorageError(error: unknown): boolean {
  const { name, message } = getErrorNameAndMessage(error);
  return name === "QuotaExceededError" || /no space|quota|storage is full/i.test(message);
}

export function isOpfsStorageError(error: unknown): boolean {
  if (isQuotaStorageError(error)) return true;
  const { name, message } = getErrorNameAndMessage(error);
  if (name === "UnknownError" || name === "SecurityError" || name === "NotAllowedError") {
    return true;
  }
  return /unknown transient reason|no supported storage backend|opfs|getdirectory|createsyncaccesshandle|storage|file system|not allowed|securityerror|unknownerror/i.test(
    message,
  );
}

export const SAFE_MODE_N_CTX = 1024;
export const MOBILE_INITIAL_MAX_THREADS = 2;

export interface WllamaBaseLoadParams {
  readonly n_threads: number;
  readonly n_ctx: number;
  readonly n_parallel: 1;
  readonly n_gpu_layers?: number;
  readonly token_embd_on_gpu?: boolean;
  readonly reasoning_format: "deepseek";
  readonly reasoning_budget_tokens: number;
}

export function isMobileRuntime(options?: {
  readonly userAgent?: string;
  readonly innerWidth?: number;
  readonly maxTouchPoints?: number;
}): boolean {
  const ua =
    options?.userAgent ??
    (typeof navigator !== "undefined" ? navigator.userAgent || "" : "");
  if (/Android|iPhone|iPad|iPod|Mobile/i.test(ua)) {
    return true;
  }
  const touchPoints =
    options?.maxTouchPoints ??
    (typeof navigator !== "undefined" ? navigator.maxTouchPoints || 0 : 0);
  // iPadOS 13+ reports Macintosh UA with multi-touch support.
  if (/Macintosh/i.test(ua) && touchPoints > 1) {
    return true;
  }
  const width =
    options?.innerWidth ??
    (typeof window !== "undefined" ? window.innerWidth : Number.POSITIVE_INFINITY);
  return Number.isFinite(width) && width <= 820;
}

export function buildWllamaLoadParams(options: {
  readonly nCtx: number;
  readonly safeMode: boolean;
  readonly isMobile: boolean;
  readonly defaultThreads?: number;
}): WllamaBaseLoadParams {
  const baseThreads = options.defaultThreads ?? resolveDefaultThreads();
  if (options.safeMode) {
    return {
      n_gpu_layers: 0,
      token_embd_on_gpu: false,
      n_threads: 1,
      n_ctx: Math.min(options.nCtx, SAFE_MODE_N_CTX),
      n_parallel: 1,
      reasoning_format: "deepseek",
      reasoning_budget_tokens: DEFAULT_REASONING_BUDGET_TOKENS,
    };
  }
  if (options.isMobile) {
    // On mobile browsers (iOS Safari WebKit/Asyncify compat and Android mobile GPUs),
    // skip WebGPU offload by default (n_gpu_layers: 0 sets workerResources.noWebGPU = true
    // in @wllama/wllama) to avoid ggml-webgpu GGML_ASSERT/device-lost (ABORT) crashes
    // and unified-RAM spikes, while capping pthreads at 2 (keeping llama-cpp.js's
    // getWasmMemory() iOS step-down allocator active while halving pthread worker RAM).
    return {
      n_gpu_layers: 0,
      token_embd_on_gpu: false,
      n_threads: Math.min(MOBILE_INITIAL_MAX_THREADS, baseThreads),
      n_ctx: options.nCtx,
      n_parallel: 1,
      reasoning_format: "deepseek",
      reasoning_budget_tokens: DEFAULT_REASONING_BUDGET_TOKENS,
    };
  }
  return {
    n_threads: baseThreads,
    n_ctx: options.nCtx,
    n_parallel: 1,
    reasoning_format: "deepseek",
    reasoning_budget_tokens: DEFAULT_REASONING_BUDGET_TOKENS,
  };
}

function isSameLoadProfile(a: WllamaBaseLoadParams, b: WllamaBaseLoadParams): boolean {
  return (
    a.n_gpu_layers === b.n_gpu_layers &&
    a.n_threads === b.n_threads &&
    a.n_ctx === b.n_ctx
  );
}

export function isWasmRuntimeAbortError(error: unknown): boolean {
  if (!error) return false;
  if (error instanceof WllamaRuntimeError) return true;
  const { name, message } = getErrorNameAndMessage(error);
  if (name === "RuntimeError") return true;
  // Never confuse OPFS/storage errors (such as Safari Private UnknownError mentioning
  // "out of memory") with a WASM worker abort unless it explicitly carries (ABORT).
  if (isOpfsStorageError(error) && !/\(ABORT\)/i.test(message)) {
    return false;
  }
  return (
    /\(ABORT\)/i.test(message) ||
    /\baborted\s*\(/i.test(message) ||
    /\bexit\s*\(\s*-?\d+\s*\)/i.test(message) ||
    /\bwasm\b.*\babort/i.test(message) ||
    /\bwllama has crashed\b/i.test(message) ||
    /\bcannot allocate webassembly\.memory\b/i.test(message) ||
    /\bout of memory\b|\boom\b|\bmemory access out of bounds\b|\bunreachable\b/i.test(message) ||
    /\bggml_webgpu\b|\bwebgpu\b.*\b(lost|error|failed|abort)/i.test(message) ||
    /\baction\s+"load"\s+failed\b/i.test(message) ||
    /\bfailed to load model\b/i.test(message) ||
    /\bfile read failed\b/i.test(message) ||
    /\binvalid state:\s*\d+/i.test(message) ||
    /\bfailed to asynchronously prepare wasm\b/i.test(message) ||
    /\bunknown error,\s*please see console\.log\b/i.test(message)
  );
}

function isLikelyCacheReadError(error: unknown): boolean {
  const { message } = getErrorNameAndMessage(error);
  return /file read failed|the file in the cache changed|failed to open file|model file not found|invalid gguf|corrupt/i.test(
    message,
  );
}

export function formatWasmAbortMessage(
  error: unknown,
  stage: "load" | "generate",
): string {
  const { message } = getErrorNameAndMessage(error);
  const looksLikeMemory =
    /out of memory|oom|cannot allocate webassembly\.memory|memory access|allocation|memory/i.test(
      message,
    );
  const looksLikeGpu = /webgpu|gpu|adapter|device lost|shader/i.test(message);

  if (stage === "generate") {
    if (looksLikeMemory) {
      return "The model ran out of browser memory while replying and was unloaded. Close other tabs and send again to reload, or switch to LFM2 350M.";
    }
    if (looksLikeGpu) {
      return "Your browser GPU reset while generating a reply, so the model was unloaded. Send again to reload in safe CPU mode, or switch to LFM2 350M.";
    }
    return "The local model runtime stopped unexpectedly (likely a browser memory or GPU limit) and was unloaded. Send again to reload in safe CPU mode, or switch to LFM2 350M.";
  }

  if (looksLikeMemory) {
    return "Your browser ran out of memory while loading this model, even in safe CPU mode. Try LFM2 350M or close other browser tabs and retry.";
  }
  if (looksLikeGpu) {
    return "Your browser could not initialize this model (GPU or memory limit), even in safe CPU mode. Try LFM2 350M or close other tabs and retry.";
  }
  return "Your browser could not load this model into local memory (memory or GPU limit), even after retrying in safe CPU mode. Try LFM2 350M or close other tabs and retry.";
}

export async function probeOpfsAvailable(): Promise<boolean> {
  if (
    typeof navigator === "undefined" ||
    !navigator.storage ||
    typeof navigator.storage.getDirectory !== "function"
  ) {
    return false;
  }
  try {
    const root = await navigator.storage.getDirectory();
    return Boolean(root && typeof root.getDirectoryHandle === "function");
  } catch {
    return false;
  }
}

export interface BrowserWeightEngineDeps {
  readonly createInstance?: (wasmUrls: {
    readonly defaultWasm: string;
    readonly compatWasm: string;
  }) => Wllama;
  readonly checkOpfsAvailable?: () => Promise<boolean>;
  readonly isMobile?: () => boolean;
}

function resolveRelativeAsset(relativePath: string, baseURI?: string): string {
  const base =
    baseURI ?? (typeof document !== "undefined" ? document.baseURI : "http://localhost/");
  return new URL(relativePath, base).href;
}

export function resolveWllamaWasmUrls(
  options: {
    readonly gateway?: string;
    readonly hostname?: string;
    readonly baseURI?: string;
    readonly wasmSig?: string;
    readonly compatWasmSig?: string;
  } = {},
): {
  readonly defaultWasm: string;
  readonly compatWasm: string;
} {
  const hostname =
    options.hostname ?? (typeof window !== "undefined" ? window.location.hostname : "localhost");
  const loopback = isLoopbackHost(hostname);
  const cleanGateway = normalizeBaseUrl(options.gateway || DEFAULT_GATEWAY);
  const wasmSig = (options.wasmSig ?? WLLAMA_WASM_SIG).trim();
  const compatSig = (options.compatWasmSig ?? WLLAMA_COMPAT_WASM_SIG).trim();

  const defaultWasm =
    !loopback && isValidSignature(wasmSig)
      ? `${cleanGateway}/media/${encodeURIComponent(wasmSig)}`
      : resolveRelativeAsset("./wasm/wllama.wasm", options.baseURI);

  const compatWasm =
    !loopback && isValidSignature(compatSig)
      ? `${cleanGateway}/media/${encodeURIComponent(compatSig)}`
      : resolveRelativeAsset("./wasm/wllama-compat.wasm", options.baseURI);

  return { defaultWasm, compatWasm };
}

export class BrowserWeightEngine {
  private wllama: Wllama | null = null;
  private activeWasmGateway: string | null = null;
  private activeContextSize: number | null = null;
  private activeModelKey: string | null = null;
  private loadSeq = 0;
  private readonly safeModeModels = new Set<string>();
  private readonly createWllamaInstance?: BrowserWeightEngineDeps["createInstance"];
  private readonly checkOpfsAvailableFn: () => Promise<boolean>;
  private readonly isMobileFn: () => boolean;

  public constructor(deps: BrowserWeightEngineDeps = {}) {
    this.createWllamaInstance = deps.createInstance;
    this.checkOpfsAvailableFn = deps.checkOpfsAvailable ?? probeOpfsAvailable;
    this.isMobileFn = deps.isMobile ?? isMobileRuntime;
  }

  private ensureInstance(wasmGateway?: string): Wllama {
    const gatewayKey = normalizeBaseUrl(wasmGateway || DEFAULT_GATEWAY);
    if (this.wllama && this.activeWasmGateway === gatewayKey) {
      return this.wllama;
    }
    const { defaultWasm, compatWasm } = resolveWllamaWasmUrls({ gateway: gatewayKey });
    const instance = this.createWllamaInstance
      ? this.createWllamaInstance({ defaultWasm, compatWasm })
      : (() => {
          const created = new Wllama(
            {
              default: defaultWasm,
            },
            {
              suppressNativeLog: true,
              allowOffline: true,
            },
          );
          created.setCompat({
            wasm: compatWasm,
          });
          return created;
        })();
    this.wllama = instance;
    this.activeWasmGateway = gatewayKey;
    return instance;
  }

  private async unloadInstance(target: Wllama | null): Promise<void> {
    if (!target) return;
    if (this.wllama === target) {
      this.wllama = null;
      this.activeWasmGateway = null;
      this.activeContextSize = null;
      this.activeModelKey = null;
    }
    await target.exit().catch(() => {});
  }

  public isLoaded(): boolean {
    return Boolean(this.wllama?.isModelLoaded());
  }

  public getActiveContextSize(): number | null {
    return this.isLoaded() ? this.activeContextSize : null;
  }

  public async unload(): Promise<void> {
    await this.unloadInstance(this.wllama);
  }

  public async loadModel(options: {
    modelKey: string;
    url: string;
    wasmGateway?: string;
    expectedSha256?: string;
    strictSha256: boolean;
    nCtx?: number;
    onProgress?: (event: LoadProgressEvent) => void;
    signal?: AbortSignal;
  }): Promise<{ verifiedSha256: string | null; rangeSupported: boolean }> {
    const resolvedUrl = new URL(options.url, document.baseURI).href;
    const nCtx = options.nCtx ?? DEFAULT_N_CTX;
    const myLoadSeq = ++this.loadSeq;

    const isCancelledOrSuperseded = (): boolean =>
      Boolean(options.signal?.aborted) || this.loadSeq !== myLoadSeq;

    const throwIfCancelledOrSuperseded = (): void => {
      if (isCancelledOrSuperseded()) {
        throw options.signal?.reason ?? new DOMException("Aborted", "AbortError");
      }
    };

    const reportProgress = (event: LoadProgressEvent): void => {
      if (!isCancelledOrSuperseded()) {
        options.onProgress?.(event);
      }
    };

    reportProgress({
      phase: "probing",
      loaded: 0,
      total: 0,
      message: "Probing GGUF header and HTTP byte ranges...",
    });

    const header = await verifyGgufHeader(resolvedUrl, options.signal);
    throwIfCancelledOrSuperseded();
    if (!header.valid) {
      throw new ModelInvalidHeaderError(header.magic);
    }

    const mobile = this.isMobileFn();
    const startSafeMode = this.safeModeModels.has(options.modelKey);
    const initialParams = buildWllamaLoadParams({
      nCtx,
      safeMode: startSafeMode,
      isMobile: mobile,
    });
    const safeParams = buildWllamaLoadParams({
      nCtx,
      safeMode: true,
      isMobile: mobile,
    });

    let ownedInstance: Wllama | null = null;

    const createFreshInstance = async (): Promise<Wllama> => {
      throwIfCancelledOrSuperseded();
      if (ownedInstance) {
        const prev = ownedInstance;
        ownedInstance = null;
        await this.unloadInstance(prev);
      } else {
        await this.unload();
      }
      throwIfCancelledOrSuperseded();
      const next = this.ensureInstance(options.wasmGateway);
      ownedInstance = next;
      return next;
    };

    const runWithAbortCleanup = async <T>(inst: Wllama, task: () => Promise<T>): Promise<T> => {
      const signal = options.signal;
      if (isCancelledOrSuperseded()) {
        await this.unloadInstance(inst);
        if (ownedInstance === inst) ownedInstance = null;
        throw signal?.reason ?? new DOMException("Aborted", "AbortError");
      }
      const onAbort = () => {
        if (ownedInstance === inst) ownedInstance = null;
        void this.unloadInstance(inst);
      };
      signal?.addEventListener("abort", onAbort, { once: true });
      try {
        const result = await task();
        if (isCancelledOrSuperseded()) {
          if (ownedInstance === inst) ownedInstance = null;
          await this.unloadInstance(inst);
          throw signal?.reason ?? new DOMException("Aborted", "AbortError");
        }
        return result;
      } finally {
        signal?.removeEventListener("abort", onAbort);
      }
    };

    const markLoaded = async (inst: Wllama, params: WllamaBaseLoadParams): Promise<void> => {
      if (this.wllama !== inst || isCancelledOrSuperseded()) {
        await this.unloadInstance(inst);
        throw options.signal?.reason ?? new DOMException("Aborted", "AbortError");
      }
      this.activeContextSize = params.n_ctx;
      this.activeModelKey = options.modelKey;
      if (isSameLoadProfile(params, safeParams)) {
        this.safeModeModels.add(options.modelKey);
      }
    };

    const loadBlobWithSafeRetry = async (
      blob: Blob,
      bytes: number,
      forceStartSafe = false,
    ): Promise<void> => {
      const attempt1Params = forceStartSafe ? safeParams : initialParams;
      const attempt1Inst = await createFreshInstance();
      try {
        await runWithAbortCleanup(attempt1Inst, () =>
          attempt1Inst.loadModel([blob], attempt1Params),
        );
        await markLoaded(attempt1Inst, attempt1Params);
        return;
      } catch (error) {
        await this.unloadInstance(attempt1Inst);
        if (ownedInstance === attempt1Inst) ownedInstance = null;
        if (isCancelledOrSuperseded()) throw error;
        if (!isWasmRuntimeAbortError(error)) {
          throw error;
        }
        if (isSameLoadProfile(attempt1Params, safeParams)) {
          throw new LocalModelRuntimeError(formatWasmAbortMessage(error, "load"), error);
        }
        // Retry once in safe CPU-only single-thread mode, reusing the Blob already in memory.
        reportProgress({
          phase: "initializing",
          loaded: bytes,
          total: bytes,
          message: "Retrying in safe CPU mode...",
        });
        const safeInst = await createFreshInstance();
        try {
          await runWithAbortCleanup(safeInst, () => safeInst.loadModel([blob], safeParams));
          await markLoaded(safeInst, safeParams);
        } catch (safeError) {
          await this.unloadInstance(safeInst);
          if (ownedInstance === safeInst) ownedInstance = null;
          if (isCancelledOrSuperseded()) throw safeError;
          if (isWasmRuntimeAbortError(safeError)) {
            throw new LocalModelRuntimeError(
              formatWasmAbortMessage(safeError, "load"),
              safeError,
            );
          }
          throw safeError;
        }
      }
    };

    const loadViaMemoryBlob = async (
      forceStartSafe = false,
    ): Promise<{ bytes: number; sha256: string }> => {
      throwIfCancelledOrSuperseded();
      reportProgress({
        phase: "downloading",
        loaded: 0,
        total: header.totalBytes ?? 0,
        message: "Downloading GGUF weights...",
      });
      const verified = await downloadAndVerifyGgufBlob(
        resolvedUrl,
        options.strictSha256 ? (options.expectedSha256 ?? "") : "",
        (loaded, total) => {
          reportProgress({
            phase: "downloading",
            loaded,
            total: total || header.totalBytes || 0,
            message: "Downloading GGUF weights...",
          });
        },
        options.signal,
      );
      throwIfCancelledOrSuperseded();
      reportProgress({
        phase: "initializing",
        loaded: verified.bytes,
        total: verified.bytes,
        message: forceStartSafe
          ? "Initializing safe CPU mode..."
          : "Initializing WebAssembly runtime...",
      });
      await loadBlobWithSafeRetry(verified.blob, verified.bytes, forceStartSafe);
      return { bytes: verified.bytes, sha256: verified.sha256 };
    };

    try {
      throwIfCancelledOrSuperseded();
      await this.unload();
      throwIfCancelledOrSuperseded();

      if (options.strictSha256 && options.expectedSha256) {
        reportProgress({
          phase: "verifying",
          loaded: 0,
          total: header.totalBytes ?? 0,
          message: "Streaming weights for strict SHA-256 verification...",
        });

        const verified = await downloadAndVerifyGgufBlob(
          resolvedUrl,
          options.expectedSha256,
          (loaded, total) => {
            reportProgress({
              phase: "verifying",
              loaded,
              total: total || header.totalBytes || 0,
              message: "Verifying SHA-256 checksum before loading into WASM...",
            });
          },
          options.signal,
        );
        throwIfCancelledOrSuperseded();

        reportProgress({
          phase: "initializing",
          loaded: verified.bytes,
          total: verified.bytes,
          message: "SHA-256 verified. Initializing WebAssembly runtime...",
        });

        await loadBlobWithSafeRetry(verified.blob, verified.bytes, false);

        reportProgress({
          phase: "ready",
          loaded: verified.bytes,
          total: verified.bytes,
          message: "Model verified and ready.",
        });
        return { verifiedSha256: verified.sha256, rangeSupported: header.rangeSupported };
      }

      const opfsAvailable = await this.checkOpfsAvailableFn();
      throwIfCancelledOrSuperseded();

      if (!opfsAvailable) {
        const loadedBlob = await loadViaMemoryBlob(false);
        reportProgress({
          phase: "ready",
          loaded: loadedBlob.bytes || header.totalBytes || 1,
          total: loadedBlob.bytes || header.totalBytes || 1,
          message: "Model ready.",
        });
        return {
          verifiedSha256: loadedBlob.sha256 || null,
          rangeSupported: header.rangeSupported,
        };
      }

      reportProgress({
        phase: "downloading",
        loaded: 0,
        total: header.totalBytes ?? 0,
        message: header.rangeSupported
          ? "Streaming GGUF weights..."
          : "Downloading GGUF weights...",
      });

      const loadUrl = /\.gguf(?:\?.*)?$/i.test(resolvedUrl)
        ? resolvedUrl
        : `${resolvedUrl}${resolvedUrl.includes("?") ? "&" : "?"}filename=${encodeURIComponent(options.modelKey)}.gguf`;

      const makeUrlLoadParams = (params: WllamaBaseLoadParams, initializingMsg: string) => ({
        ...params,
        useCache: true,
        signal: options.signal,
        progressCallback: ({ loaded, total }: { loaded: number; total: number }) => {
          reportProgress({
            phase: loaded >= total && total > 0 ? "initializing" : "downloading",
            loaded,
            total,
            message:
              loaded >= total && total > 0 ? initializingMsg : "Streaming GGUF weights...",
          });
        },
      });

      const clearOpfsCache = async (inst: Wllama | null): Promise<void> => {
        if (!inst?.cacheManager) return;
        if (typeof inst.cacheManager.clear === "function") {
          await inst.cacheManager.clear().catch(() => {});
        } else if (typeof inst.cacheManager.delete === "function") {
          await inst.cacheManager.delete(loadUrl).catch(() => {});
        }
      };

      const runUrlAttempt = async (
        inst: Wllama,
        params: WllamaBaseLoadParams,
        initMsg: string,
      ): Promise<void> => {
        await runWithAbortCleanup(inst, () =>
          inst.loadModelFromUrl(loadUrl, makeUrlLoadParams(params, initMsg)),
        );
        await markLoaded(inst, params);
      };

      let fallbackBytes = 0;
      let fallbackSha256: string | null = null;
      let cacheCleared = false;

      const recoverFromUrlWasmAbort = async (
        initialError: unknown,
        crashedInst: Wllama,
      ): Promise<void> => {
        let lastCacheOwner: Wllama = crashedInst;
        // Terminate crashed worker first so any OPFS sync access handle is released.
        await this.unloadInstance(crashedInst);
        if (ownedInstance === crashedInst) ownedInstance = null;
        throwIfCancelledOrSuperseded();

        const skipCachedSafeRetry =
          isSameLoadProfile(initialParams, safeParams) || isLikelyCacheReadError(initialError);

        if (!skipCachedSafeRetry) {
          reportProgress({
            phase: "initializing",
            loaded: header.totalBytes ?? 0,
            total: header.totalBytes ?? 0,
            message: "Retrying in safe CPU mode...",
          });
          const safeInst = await createFreshInstance();
          try {
            await runUrlAttempt(safeInst, safeParams, "Retrying in safe CPU mode...");
            return;
          } catch (safeError) {
            lastCacheOwner = safeInst;
            await this.unloadInstance(safeInst);
            if (ownedInstance === safeInst) ownedInstance = null;
            if (isCancelledOrSuperseded()) throw safeError;
            if (isOpfsStorageError(safeError)) {
              const loadedBlob = await loadViaMemoryBlob(true);
              fallbackBytes = loadedBlob.bytes;
              fallbackSha256 = loadedBlob.sha256 || null;
              return;
            }
            if (!isWasmRuntimeAbortError(safeError)) {
              throw safeError;
            }
            if (cacheCleared) {
              throw new LocalModelRuntimeError(
                formatWasmAbortMessage(safeError, "load"),
                safeError,
              );
            }
          }
        } else if (cacheCleared) {
          throw new LocalModelRuntimeError(
            formatWasmAbortMessage(initialError, "load"),
            initialError,
          );
        }

        // Clear potentially corrupted OPFS cache and retry once cleanly in safe CPU mode.
        throwIfCancelledOrSuperseded();
        await clearOpfsCache(lastCacheOwner);
        cacheCleared = true;
        throwIfCancelledOrSuperseded();

        reportProgress({
          phase: "downloading",
          loaded: 0,
          total: header.totalBytes ?? 0,
          message: "Cache reset. Re-downloading weights in safe CPU mode...",
        });

        const freshInst = await createFreshInstance();
        try {
          await runUrlAttempt(
            freshInst,
            safeParams,
            "Weights refreshed. Initializing safe CPU mode...",
          );
        } catch (freshError) {
          await this.unloadInstance(freshInst);
          if (ownedInstance === freshInst) ownedInstance = null;
          if (isCancelledOrSuperseded()) throw freshError;
          if (isOpfsStorageError(freshError)) {
            const loadedBlob = await loadViaMemoryBlob(true);
            fallbackBytes = loadedBlob.bytes;
            fallbackSha256 = loadedBlob.sha256 || null;
            return;
          }
          if (isWasmRuntimeAbortError(freshError)) {
            throw new LocalModelRuntimeError(
              formatWasmAbortMessage(freshError, "load"),
              freshError,
            );
          }
          throw freshError;
        }
      };

      const attempt1Inst = await createFreshInstance();
      try {
        await runUrlAttempt(
          attempt1Inst,
          initialParams,
          "Weights cached. Initializing WebAssembly runtime...",
        );
      } catch (error) {
        if (isCancelledOrSuperseded()) {
          await this.unloadInstance(attempt1Inst);
          if (ownedInstance === attempt1Inst) ownedInstance = null;
          throw error;
        }
        if (isQuotaStorageError(error)) {
          await this.unloadInstance(attempt1Inst);
          if (ownedInstance === attempt1Inst) ownedInstance = null;
          throwIfCancelledOrSuperseded();
          await clearOpfsCache(attempt1Inst);
          cacheCleared = true;
          throwIfCancelledOrSuperseded();
          const retryInst = await createFreshInstance();
          try {
            await runUrlAttempt(
              retryInst,
              initialParams,
              "Weights cached. Initializing WebAssembly runtime...",
            );
          } catch (retryError) {
            if (isCancelledOrSuperseded()) {
              await this.unloadInstance(retryInst);
              if (ownedInstance === retryInst) ownedInstance = null;
              throw retryError;
            }
            if (isOpfsStorageError(retryError)) {
              await this.unloadInstance(retryInst);
              if (ownedInstance === retryInst) ownedInstance = null;
              const loadedBlob = await loadViaMemoryBlob(false);
              fallbackBytes = loadedBlob.bytes;
              fallbackSha256 = loadedBlob.sha256 || null;
            } else if (isWasmRuntimeAbortError(retryError)) {
              await recoverFromUrlWasmAbort(retryError, retryInst);
            } else {
              await this.unloadInstance(retryInst);
              if (ownedInstance === retryInst) ownedInstance = null;
              throw retryError;
            }
          }
        } else if (isOpfsStorageError(error)) {
          await this.unloadInstance(attempt1Inst);
          if (ownedInstance === attempt1Inst) ownedInstance = null;
          const loadedBlob = await loadViaMemoryBlob(false);
          fallbackBytes = loadedBlob.bytes;
          fallbackSha256 = loadedBlob.sha256 || null;
        } else if (isWasmRuntimeAbortError(error)) {
          await recoverFromUrlWasmAbort(error, attempt1Inst);
        } else {
          await this.unloadInstance(attempt1Inst);
          if (ownedInstance === attempt1Inst) ownedInstance = null;
          throw error;
        }
      }

      reportProgress({
        phase: "ready",
        loaded: fallbackBytes || header.totalBytes || 1,
        total: fallbackBytes || header.totalBytes || 1,
        message: "Model ready.",
      });

      return { verifiedSha256: fallbackSha256, rangeSupported: header.rangeSupported };
    } catch (error) {
      if (ownedInstance) {
        const leftover = ownedInstance;
        ownedInstance = null;
        await this.unloadInstance(leftover);
      }
      if (isCancelledOrSuperseded()) throw error;
      if (isLocalModelRuntimeError(error)) throw error;
      if (isWasmRuntimeAbortError(error)) {
        throw new LocalModelRuntimeError(formatWasmAbortMessage(error, "load"), error);
      }
      const msg = error instanceof Error ? error.message : String(error);
      throw new LocalModelRuntimeError(msg || "Could not load model into browser memory.", error);
    }
  }

  public async generateReply(options: {
    messages: readonly { readonly role: "system" | "user" | "assistant"; readonly content: string }[];
    enableThinking?: boolean;
    maxTokens?: number;
    temperature?: number;
    abortSignal?: AbortSignal;
    onToken: (update: {
      readonly text: string;
      readonly thinking: string;
      readonly isThinkingOpen: boolean;
      readonly tokenCount: number;
      readonly thinkingTokenCount: number;
      readonly liveTokPerSec: number;
    }) => void;
  }): Promise<{
    readonly text: string;
    readonly thinking: string;
    readonly tokenCount: number;
    readonly thinkingTokenCount: number;
    readonly tokensPerSecond: number;
    readonly elapsedMs: number;
    readonly aborted: boolean;
  }> {
    const activeInstance = this.wllama;
    if (!activeInstance || !activeInstance.isModelLoaded()) {
      throw new Error("Load a model before sending a message.");
    }

    const enableThinking = Boolean(options.enableThinking);
    const maxTokens =
      options.maxTokens ??
      (enableThinking ? DEFAULT_MAX_TOKENS_THINKING : DEFAULT_MAX_TOKENS_FAST);

    const startedAt = performance.now();
    let rawContent = "";
    let rawReasoning = "";
    let chunkCount = 0;
    let reasoningChunkCount = 0;
    let reportedTokPerSec = 0;
    let reportedPredicted = 0;
    let reportedReasoningTokens = 0;
    let aborted = false;

    try {
      await activeInstance.createChatCompletion({
        messages: options.messages.map((msg) => ({
          role: msg.role,
          content: msg.content,
        })),
        stream: true,
        max_tokens: maxTokens,
        temperature: options.temperature ?? (enableThinking ? 0.6 : 0.55),
        ...(enableThinking ? { repeat_penalty: 1.1 } : {}),
        timings_per_token: true,
        chat_template_kwargs: {
          enable_thinking: enableThinking,
        },
        abortSignal: options.abortSignal,
        onData: (chunk) => {
          const delta = chunk.choices?.[0]?.delta as
            | { readonly content?: string | null; readonly reasoning_content?: string | null }
            | undefined;
          const contentPiece = delta?.content;
          const reasoningPiece = delta?.reasoning_content;

          if (typeof reasoningPiece === "string" && reasoningPiece.length > 0) {
            rawReasoning += reasoningPiece;
            reasoningChunkCount += 1;
            chunkCount += 1;
          }
          if (typeof contentPiece === "string" && contentPiece.length > 0) {
            rawContent += contentPiece;
            chunkCount += 1;
          }
          if (chunk.timings?.predicted_per_second) {
            reportedTokPerSec = chunk.timings.predicted_per_second;
          }
          if (chunk.timings?.predicted_n) {
            reportedPredicted = chunk.timings.predicted_n;
          }
          if (chunk.usage?.completion_tokens_details?.reasoning_tokens) {
            reportedReasoningTokens = chunk.usage.completion_tokens_details.reasoning_tokens;
          }

          const elapsedSec = Math.max((performance.now() - startedAt) / 1000, 0.001);
          const totalTokens = reportedPredicted || chunkCount;
          const liveTokPerSec = reportedTokPerSec || totalTokens / elapsedSec;
          const parsed = parseThinkOutput(rawContent, rawReasoning);
          const thinkingTokenCount =
            reportedReasoningTokens ||
            reasoningChunkCount ||
            estimateTokenCount(parsed.thinking);

          options.onToken({
            text: parsed.answer,
            thinking: parsed.thinking,
            isThinkingOpen: parsed.isThinkingOpen,
            tokenCount: totalTokens,
            thinkingTokenCount,
            liveTokPerSec,
          });
        },
      });
    } catch (error) {
      const rawMessage = error instanceof Error ? error.message : String(error);
      const isRuntimeCrash = isWasmRuntimeAbortError(error);
      const isUserAbort =
        !isRuntimeCrash &&
        (Boolean(options.abortSignal?.aborted) ||
          error instanceof WllamaAbortError ||
          (error instanceof Error && error.name === "AbortError"));
      if (isUserAbort) {
        aborted = true;
      } else {
        const crashedModelKey = this.activeModelKey;
        await this.unloadInstance(activeInstance);
        if (isRuntimeCrash) {
          if (crashedModelKey) {
            this.safeModeModels.add(crashedModelKey);
          }
          throw new Error(formatWasmAbortMessage(error, "generate"));
        }
        throw error instanceof Error ? error : new Error(rawMessage);
      }
    }

    const elapsedMs = Math.max(performance.now() - startedAt, 1);
    const tokenCount = reportedPredicted || chunkCount;
    const tokensPerSecond =
      reportedTokPerSec || Number((tokenCount / (elapsedMs / 1000)).toFixed(2));
    const parsed = parseThinkOutput(rawContent, rawReasoning);
    const finalized = finalizeAssistantOutput(parsed, { enableThinking });
    const thinkingTokenCount =
      reportedReasoningTokens ||
      reasoningChunkCount ||
      estimateTokenCount(finalized.thinking);

    return {
      text: finalized.text,
      thinking: finalized.thinking,
      tokenCount,
      thinkingTokenCount,
      tokensPerSecond: Number(tokensPerSecond.toFixed(2)),
      elapsedMs: Math.round(elapsedMs),
      aborted,
    };
  }
}

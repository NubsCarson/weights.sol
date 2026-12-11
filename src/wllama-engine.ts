import { Wllama } from "@wllama/wllama";
import { DEFAULT_N_CTX, DEFAULT_N_THREADS } from "./config.ts";
import { downloadAndVerifyGgufBlob, verifyGgufHeader } from "./gguf-verify.ts";

export interface LoadProgressEvent {
  readonly phase: "probing" | "verifying" | "downloading" | "initializing" | "ready";
  readonly loaded: number;
  readonly total: number;
  readonly message: string;
}

export interface ChatTurnInput {
  readonly role: "system" | "user" | "assistant";
  readonly content: string;
}

export interface StreamCompletionResult {
  readonly text: string;
  readonly tokenCount: number;
  readonly tokensPerSecond: number;
  readonly elapsedMs: number;
}

function resolveRelativeAsset(relativePath: string): string {
  return new URL(relativePath, document.baseURI).href;
}

export class BrowserWeightEngine {
  private wllama: Wllama | null = null;
  private loadedModelKey: string | null = null;

  private ensureInstance(): Wllama {
    if (this.wllama) return this.wllama;
    const instance = new Wllama(
      {
        default: resolveRelativeAsset("./wasm/wllama.wasm"),
      },
      {
        suppressNativeLog: true,
        allowOffline: true,
      },
    );
    instance.setCompat({
      wasm: resolveRelativeAsset("./wasm/wllama-compat.wasm"),
    });
    this.wllama = instance;
    return instance;
  }

  public isLoaded(): boolean {
    return Boolean(this.wllama?.isModelLoaded());
  }

  public getLoadedKey(): string | null {
    return this.loadedModelKey;
  }

  public async unload(): Promise<void> {
    if (this.wllama) {
      await this.wllama.exit().catch(() => {});
      this.wllama = null;
    }
    this.loadedModelKey = null;
  }

  public async loadModel(options: {
    modelKey: string;
    url: string;
    expectedSha256?: string;
    strictSha256: boolean;
    onProgress?: (event: LoadProgressEvent) => void;
    signal?: AbortSignal;
  }): Promise<{ verifiedSha256: string | null; rangeSupported: boolean }> {
    const resolvedUrl = new URL(options.url, document.baseURI).href;

    options.onProgress?.({
      phase: "probing",
      loaded: 0,
      total: 0,
      message: "Probing HTTP 206 byte range and GGUF header...",
    });

    const header = await verifyGgufHeader(resolvedUrl, options.signal);
    if (!header.valid) {
      throw new Error(
        `Invalid model header: expected "GGUF" magic bytes, got "${header.magic || "empty"}".`,
      );
    }

    await this.unload();
    const instance = this.ensureInstance();

    if (options.strictSha256 && options.expectedSha256) {
      options.onProgress?.({
        phase: "verifying",
        loaded: 0,
        total: header.totalBytes ?? 0,
        message: "Streaming weights for strict SHA-256 verification...",
      });

      const verified = await downloadAndVerifyGgufBlob(
        resolvedUrl,
        options.expectedSha256,
        (loaded, total) => {
          options.onProgress?.({
            phase: "verifying",
            loaded,
            total,
            message: "Verifying SHA-256 checksum before loading into WASM...",
          });
        },
        options.signal,
      );

      options.onProgress?.({
        phase: "initializing",
        loaded: verified.bytes,
        total: verified.bytes,
        message: "SHA-256 matched. Initializing single-threaded wllama runtime...",
      });

      await instance.loadModel([verified.blob], {
        n_threads: DEFAULT_N_THREADS,
        n_ctx: DEFAULT_N_CTX,
      });

      this.loadedModelKey = options.modelKey;
      options.onProgress?.({
        phase: "ready",
        loaded: verified.bytes,
        total: verified.bytes,
        message: "Model verified and ready for local inference.",
      });
      return { verifiedSha256: verified.sha256, rangeSupported: header.rangeSupported };
    }

    options.onProgress?.({
      phase: "downloading",
      loaded: 0,
      total: header.totalBytes ?? 0,
      message: header.rangeSupported
        ? "Streaming GGUF over HTTP 206 byte ranges..."
        : "Downloading GGUF weights into local browser cache...",
    });

    await instance.loadModelFromUrl(resolvedUrl, {
      useCache: true,
      n_threads: DEFAULT_N_THREADS,
      n_ctx: DEFAULT_N_CTX,
      signal: options.signal,
      progressCallback: ({ loaded, total }) => {
        options.onProgress?.({
          phase: loaded >= total && total > 0 ? "initializing" : "downloading",
          loaded,
          total,
          message:
            loaded >= total && total > 0
              ? "Weights cached. Initializing single-threaded wllama runtime..."
              : "Streaming GGUF over HTTP 206 byte ranges...",
        });
      },
    });

    this.loadedModelKey = options.modelKey;
    options.onProgress?.({
      phase: "ready",
      loaded: header.totalBytes ?? 1,
      total: header.totalBytes ?? 1,
      message: "Model ready for local inference.",
    });

    return { verifiedSha256: null, rangeSupported: header.rangeSupported };
  }

  public async generateReply(options: {
    messages: readonly ChatTurnInput[];
    maxTokens?: number;
    temperature?: number;
    abortSignal?: AbortSignal;
    onToken: (partialText: string, liveTokPerSec: number) => void;
  }): Promise<StreamCompletionResult> {
    if (!this.wllama || !this.wllama.isModelLoaded()) {
      throw new Error("Load a GGUF model before sending a prompt.");
    }

    const startedAt = performance.now();
    let accumulated = "";
    let chunkCount = 0;
    let reportedTokPerSec = 0;
    let reportedPredicted = 0;

    await this.wllama.createChatCompletion({
      messages: options.messages.map((msg) => ({
        role: msg.role,
        content: msg.content,
      })),
      stream: true,
      max_tokens: options.maxTokens ?? 256,
      temperature: options.temperature ?? 0.65,
      timings_per_token: true,
      abortSignal: options.abortSignal,
      onData: (chunk) => {
        const delta = chunk.choices?.[0]?.delta?.content;
        if (typeof delta === "string" && delta.length > 0) {
          accumulated += delta;
          chunkCount += 1;
        }
        if (chunk.timings?.predicted_per_second) {
          reportedTokPerSec = chunk.timings.predicted_per_second;
        }
        if (chunk.timings?.predicted_n) {
          reportedPredicted = chunk.timings.predicted_n;
        }
        const elapsedSec = Math.max((performance.now() - startedAt) / 1000, 0.001);
        const liveTokPerSec = reportedTokPerSec || chunkCount / elapsedSec;
        options.onToken(accumulated, liveTokPerSec);
      },
    });

    const elapsedMs = Math.max(performance.now() - startedAt, 1);
    const tokenCount = reportedPredicted || chunkCount;
    const tokensPerSecond =
      reportedTokPerSec || Number((tokenCount / (elapsedMs / 1000)).toFixed(2));

    return {
      text: accumulated.trim(),
      tokenCount,
      tokensPerSecond: Number(tokensPerSecond.toFixed(2)),
      elapsedMs: Math.round(elapsedMs),
    };
  }
}

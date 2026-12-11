import { Wllama } from "@wllama/wllama";
import {
  DEFAULT_MAX_TOKENS_FAST,
  DEFAULT_MAX_TOKENS_THINKING,
  DEFAULT_N_CTX,
  DEFAULT_N_THREADS,
} from "./config.ts";
import { downloadAndVerifyGgufBlob, verifyGgufHeader } from "./gguf-verify.ts";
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

export interface ChatTurnInput {
  readonly role: "system" | "user" | "assistant";
  readonly content: string;
}

export interface StreamTokenUpdate {
  readonly text: string;
  readonly thinking: string;
  readonly isThinkingOpen: boolean;
  readonly tokenCount: number;
  readonly thinkingTokenCount: number;
  readonly liveTokPerSec: number;
}

export interface StreamCompletionResult {
  readonly text: string;
  readonly thinking: string;
  readonly tokenCount: number;
  readonly thinkingTokenCount: number;
  readonly tokensPerSecond: number;
  readonly elapsedMs: number;
  readonly aborted: boolean;
}

interface ReasoningCapableDelta {
  readonly content?: string | null;
  readonly reasoning_content?: string | null;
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
    nCtx?: number;
    onProgress?: (event: LoadProgressEvent) => void;
    signal?: AbortSignal;
  }): Promise<{ verifiedSha256: string | null; rangeSupported: boolean }> {
    const resolvedUrl = new URL(options.url, document.baseURI).href;
    const nCtx = options.nCtx ?? DEFAULT_N_CTX;

    options.onProgress?.({
      phase: "probing",
      loaded: 0,
      total: 0,
      message: "Probing GGUF header and HTTP byte ranges...",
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
        message: "SHA-256 verified. Initializing WebAssembly runtime...",
      });

      await instance.loadModel([verified.blob], {
        n_threads: DEFAULT_N_THREADS,
        n_ctx: nCtx,
        reasoning_format: "deepseek",
      });

      this.loadedModelKey = options.modelKey;
      options.onProgress?.({
        phase: "ready",
        loaded: verified.bytes,
        total: verified.bytes,
        message: "Model verified and ready.",
      });
      return { verifiedSha256: verified.sha256, rangeSupported: header.rangeSupported };
    }

    options.onProgress?.({
      phase: "downloading",
      loaded: 0,
      total: header.totalBytes ?? 0,
      message: header.rangeSupported
        ? "Streaming GGUF weights..."
        : "Downloading GGUF weights...",
    });

    const loadParams = {
      n_threads: DEFAULT_N_THREADS,
      n_ctx: nCtx,
      reasoning_format: "deepseek" as const,
      signal: options.signal,
      progressCallback: ({ loaded, total }: { loaded: number; total: number }) => {
        options.onProgress?.({
          phase: loaded >= total && total > 0 ? "initializing" : "downloading",
          loaded,
          total,
          message:
            loaded >= total && total > 0
              ? "Weights cached. Initializing WebAssembly runtime..."
              : "Streaming GGUF weights...",
        });
      },
    };

    try {
      await instance.loadModelFromUrl(resolvedUrl, {
        ...loadParams,
        useCache: true,
      });
    } catch (error) {
      if (options.signal?.aborted) throw error;
      const msg = error instanceof Error ? error.message : String(error);
      if (/no space|quota|storage/i.test(msg)) {
        await instance.cacheManager.clear().catch(() => {});
        await instance.loadModelFromUrl(resolvedUrl, {
          ...loadParams,
          useCache: true,
        });
      } else {
        throw error;
      }
    }

    this.loadedModelKey = options.modelKey;
    options.onProgress?.({
      phase: "ready",
      loaded: header.totalBytes ?? 1,
      total: header.totalBytes ?? 1,
      message: "Model ready.",
    });

    return { verifiedSha256: null, rangeSupported: header.rangeSupported };
  }

  public async generateReply(options: {
    messages: readonly ChatTurnInput[];
    enableThinking?: boolean;
    maxTokens?: number;
    temperature?: number;
    abortSignal?: AbortSignal;
    onToken: (update: StreamTokenUpdate) => void;
  }): Promise<StreamCompletionResult> {
    if (!this.wllama || !this.wllama.isModelLoaded()) {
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
      await this.wllama.createChatCompletion({
        messages: options.messages.map((msg) => ({
          role: msg.role,
          content: msg.content,
        })),
        stream: true,
        max_tokens: maxTokens,
        temperature: options.temperature ?? (enableThinking ? 0.6 : 0.55),
        timings_per_token: true,
        chat_template_kwargs: {
          enable_thinking: enableThinking,
        },
        abortSignal: options.abortSignal,
        onData: (chunk) => {
          const delta = chunk.choices?.[0]?.delta as ReasoningCapableDelta | undefined;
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
      const isAbort =
        options.abortSignal?.aborted ||
        (error instanceof Error && error.name === "AbortError");
      if (isAbort) {
        aborted = true;
      } else {
        throw error;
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

import { describe, expect, it, vi } from "vitest";
import { WllamaError, WllamaRuntimeError } from "@wllama/wllama";
import { computeSha256Hex, downloadAndVerifyGgufBlob } from "../src/gguf-verify.ts";
import {
  BrowserWeightEngine,
  MOBILE_INITIAL_MAX_THREADS,
  SAFE_MODE_N_CTX,
  buildWllamaLoadParams,
  formatWasmAbortMessage,
  isLocalModelRuntimeError,
  isMobileRuntime,
  isOpfsStorageError,
  isWasmRuntimeAbortError,
} from "../src/wllama-engine.ts";

const GGUF_SAMPLE = new Uint8Array([
  0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0x10, 0x20, 0x30, 0x40,
]);
const MODEL_URL =
  "https://gateway.solanainternet.com/media/2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6";

function stubBrowserGlobals(fetchImpl: typeof fetch) {
  vi.stubGlobal("document", { baseURI: "https://weights.sol.site/" });
  vi.stubGlobal("window", { location: { hostname: "weights.sol.site" }, innerWidth: 1440 });
  vi.stubGlobal("fetch", fetchImpl);
}

function makeRangeAndBodyFetch(bytes: Uint8Array<ArrayBuffer> = GGUF_SAMPLE) {
  let fullDownloads = 0;
  let rangeProbes = 0;
  const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
    const headers = new Headers(init?.headers);
    if (headers.get("Range") === "bytes=0-3") {
      rangeProbes += 1;
      return new Response(bytes.slice(0, 4), {
        status: 206,
        headers: {
          "content-range": `bytes 0-3/${bytes.byteLength}`,
        },
      });
    }
    fullDownloads += 1;
    return new Response(bytes, {
      status: 200,
      headers: {
        "content-length": String(bytes.byteLength),
      },
    });
  });
  return {
    fetchMock,
    getFullDownloads: () => fullDownloads,
    getRangeProbes: () => rangeProbes,
  };
}

describe("wllama WASM (ABORT) classification, mobile defaults, and safe-mode recovery", () => {
  it("detects mobile runtimes accurately without penalizing desktop touchscreen laptops", () => {
    expect(
      isMobileRuntime({
        userAgent:
          "Mozilla/5.0 (iPhone; CPU iPhone OS 18_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Mobile/15E148 Safari/604.1",
        innerWidth: 390,
        maxTouchPoints: 5,
      }),
    ).toBe(true);

    expect(
      isMobileRuntime({
        userAgent:
          "Mozilla/5.0 (Linux; Android 14; Pixel 8) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
        innerWidth: 412,
        maxTouchPoints: 5,
      }),
    ).toBe(true);

    // iPadOS desktop-mode UA reports Macintosh with maxTouchPoints > 1.
    expect(
      isMobileRuntime({
        userAgent:
          "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.0 Safari/605.1.15",
        innerWidth: 1024,
        maxTouchPoints: 5,
      }),
    ).toBe(true);

    // Desktop Windows touchscreen laptop at 1440px stays desktop (keeps WebGPU enabled).
    expect(
      isMobileRuntime({
        userAgent:
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        innerWidth: 1440,
        maxTouchPoints: 10,
      }),
    ).toBe(false);

    // Narrow mobile viewport is mobile even with generic UA.
    expect(
      isMobileRuntime({
        userAgent: "Mozilla/5.0",
        innerWidth: 768,
        maxTouchPoints: 0,
      }),
    ).toBe(true);
  });

  it("builds desktop WebGPU defaults, mobile CPU-only defaults, and safe-mode CPU params", () => {
    const desktop = buildWllamaLoadParams({
      nCtx: 2048,
      safeMode: false,
      isMobile: false,
      defaultThreads: 4,
    });
    expect(desktop.n_gpu_layers).toBeUndefined();
    expect(desktop.token_embd_on_gpu).toBeUndefined();
    expect(desktop.n_threads).toBe(4);
    expect(desktop.n_ctx).toBe(2048);

    const mobile = buildWllamaLoadParams({
      nCtx: 2048,
      safeMode: false,
      isMobile: true,
      defaultThreads: 4,
    });
    expect(mobile.n_gpu_layers).toBe(0);
    expect(mobile.token_embd_on_gpu).toBe(false);
    expect(mobile.n_threads).toBe(MOBILE_INITIAL_MAX_THREADS);
    expect(mobile.n_ctx).toBe(2048);

    const safeFrom2048 = buildWllamaLoadParams({
      nCtx: 2048,
      safeMode: true,
      isMobile: false,
      defaultThreads: 6,
    });
    expect(safeFrom2048.n_gpu_layers).toBe(0);
    expect(safeFrom2048.token_embd_on_gpu).toBe(false);
    expect(safeFrom2048.n_threads).toBe(1);
    expect(safeFrom2048.n_ctx).toBe(SAFE_MODE_N_CTX);

    // Respects smaller context windows without enlarging them.
    const safeFrom512 = buildWllamaLoadParams({
      nCtx: 512,
      safeMode: true,
      isMobile: true,
      defaultThreads: 4,
    });
    expect(safeFrom512.n_ctx).toBe(512);
  });

  it("classifies WASM aborts without misclassifying Safari Private OPFS UnknownError", () => {
    expect(isWasmRuntimeAbortError(new WllamaRuntimeError("(ABORT) ", "stack"))).toBe(true);
    expect(isWasmRuntimeAbortError(new WllamaRuntimeError("(ABORT) exit(1)", "stack"))).toBe(true);
    expect(isWasmRuntimeAbortError(new Error("(ABORT) invalid state: 2"))).toBe(true);
    expect(isWasmRuntimeAbortError(new WllamaError("Failed to load model", "load_error"))).toBe(
      true,
    );
    expect(isWasmRuntimeAbortError(new Error("Cannot allocate WebAssembly.Memory"))).toBe(true);

    // WebKit Private OPFS error contains "(e.g. out of memory)" and MUST stay an OPFS error.
    const safariOpfsErr = new DOMException(
      "The operation failed for an unknown transient reason (e.g. out of memory).",
      "UnknownError",
    );
    expect(isOpfsStorageError(safariOpfsErr)).toBe(true);
    expect(isWasmRuntimeAbortError(safariOpfsErr)).toBe(false);

    // Plain network or checksum failures are NOT WASM runtime aborts.
    expect(isWasmRuntimeAbortError(new TypeError("Failed to fetch"))).toBe(false);
    expect(isWasmRuntimeAbortError(new Error("SHA-256 verification failed!"))).toBe(false);

    // Human-readable formatting NEVER leaks raw "(ABORT)".
    const formattedLoad = formatWasmAbortMessage(new WllamaRuntimeError("(ABORT) ", ""), "load");
    const formattedGen = formatWasmAbortMessage(
      new WllamaRuntimeError("(ABORT) exit(1)", ""),
      "generate",
    );
    expect(formattedLoad).not.toContain("(ABORT)");
    expect(formattedLoad).not.toContain("exit(");
    expect(formattedLoad).toMatch(/LFM2 350M/i);
    expect(formattedGen).not.toContain("(ABORT)");
    expect(formattedGen).not.toContain("exit(");
    expect(formattedGen).toMatch(/LFM2 350M/i);
  });

  it("recovers from (ABORT) on memory-blob load in safe CPU mode without re-downloading the blob", async () => {
    const { fetchMock, getFullDownloads, getRangeProbes } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    const seenParams: Array<Record<string, unknown>> = [];
    const seenBlobs: Blob[] = [];
    const exitCalls: number[] = [];
    let instanceCounter = 0;

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => false,
        isMobile: () => false,
        createInstance: () => {
          const id = ++instanceCounter;
          let loaded = false;
          return {
            isModelLoaded: () => loaded,
            exit: vi.fn(async () => {
              exitCalls.push(id);
              loaded = false;
            }),
            cacheManager: { clear: vi.fn(async () => {}) },
            loadModelFromUrl: vi.fn(async () => {
              throw new Error("should not call loadModelFromUrl when OPFS is unavailable");
            }),
            loadModel: vi.fn(async (blobs: Blob[], params: Record<string, unknown>) => {
              seenBlobs.push(blobs[0]);
              seenParams.push(params);
              if (id === 1) {
                throw new WllamaRuntimeError("(ABORT) ", "ggml_webgpu_init");
              }
              loaded = true;
            }),
          } as unknown as import("@wllama/wllama").Wllama;
        },
      });

      const messages: string[] = [];
      const res = await engine.loadModel({
        modelKey: "lfm2-350m-q4-k-m",
        url: MODEL_URL,
        strictSha256: false,
        nCtx: 2048,
        onProgress: (ev) => messages.push(ev.message),
      });

      expect(res.rangeSupported).toBe(true);
      expect(engine.isLoaded()).toBe(true);
      expect(engine.getActiveContextSize()).toBe(SAFE_MODE_N_CTX);

      // Downloaded ONCE (1 range probe + 1 full download) and reused exact same Blob instance!
      expect(getRangeProbes()).toBe(1);
      expect(getFullDownloads()).toBe(1);
      expect(seenBlobs).toHaveLength(2);
      expect(seenBlobs[1]).toBe(seenBlobs[0]);

      // Crashed worker #1 was unloaded before creating fresh worker #2.
      expect(exitCalls).toContain(1);
      expect(instanceCounter).toBe(2);

      // Attempt 1 used desktop defaults; Attempt 2 used CPU-only single-thread safe mode.
      expect(seenParams[0].n_gpu_layers).toBeUndefined();
      expect(seenParams[0].n_ctx).toBe(2048);
      expect(seenParams[1].n_gpu_layers).toBe(0);
      expect(seenParams[1].token_embd_on_gpu).toBe(false);
      expect(seenParams[1].n_threads).toBe(1);
      expect(seenParams[1].n_ctx).toBe(1024);
      expect(messages.some((m) => /safe CPU mode/i.test(m))).toBe(true);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("recovers from WebGPU (ABORT) on OPFS path in safe CPU mode without clearing healthy cache", async () => {
    const { fetchMock } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    const seenParams: Array<Record<string, unknown>> = [];
    const clearSpy = vi.fn(async () => {});
    const exitSpy = vi.fn(async () => {});
    let attempt = 0;

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => false,
        createInstance: () => {
          let loaded = false;
          return {
            isModelLoaded: () => loaded,
            exit: async () => {
              loaded = false;
              await exitSpy();
            },
            cacheManager: { clear: clearSpy },
            loadModelFromUrl: vi.fn(async (_url: string, params: Record<string, unknown>) => {
              attempt += 1;
              seenParams.push(params);
              if (params.n_gpu_layers !== 0) {
                throw new WllamaRuntimeError("(ABORT) ", "ggml_webgpu_device_lost");
              }
              loaded = true;
            }),
            loadModel: vi.fn(async () => {}),
          } as unknown as import("@wllama/wllama").Wllama;
        },
      });

      await engine.loadModel({
        modelKey: "lfm2-350m-q4-k-m",
        url: MODEL_URL,
        strictSha256: false,
        nCtx: 2048,
      });

      expect(attempt).toBe(2);
      expect(engine.isLoaded()).toBe(true);
      expect(engine.getActiveContextSize()).toBe(1024);
      // Crashed worker unloaded before retry, and healthy OPFS cache was preserved (no re-download).
      expect(exitSpy).toHaveBeenCalledTimes(1);
      expect(clearSpy).not.toHaveBeenCalled();
      expect(seenParams[0].n_gpu_layers).toBeUndefined();
      expect(seenParams[1].n_gpu_layers).toBe(0);
      expect(seenParams[1].n_threads).toBe(1);
      expect(seenParams[1].n_ctx).toBe(1024);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("clears corrupted OPFS cache after worker unload and recovers in safe CPU mode", async () => {
    const { fetchMock } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    let cacheCorrupted = true;
    const events: string[] = [];
    const seenParams: Array<Record<string, unknown>> = [];

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => false,
        createInstance: () => {
          let loaded = false;
          return {
            isModelLoaded: () => loaded,
            exit: vi.fn(async () => {
              events.push("exit");
              loaded = false;
            }),
            cacheManager: {
              clear: vi.fn(async () => {
                events.push("clear");
                cacheCorrupted = false;
              }),
            },
            loadModelFromUrl: vi.fn(async (_url: string, params: Record<string, unknown>) => {
              events.push("loadUrl");
              seenParams.push(params);
              if (cacheCorrupted) {
                throw new WllamaRuntimeError("(ABORT) ", "gguf_corrupt_tensor");
              }
              loaded = true;
            }),
            loadModel: vi.fn(async () => {}),
          } as unknown as import("@wllama/wllama").Wllama;
        },
      });

      await engine.loadModel({
        modelKey: "lfm2-350m-q4-k-m",
        url: MODEL_URL,
        strictSha256: false,
        nCtx: 2048,
      });

      expect(cacheCorrupted).toBe(false);
      expect(engine.isLoaded()).toBe(true);
      // Attempt 1 (normal) -> exit -> Attempt 2 (safe, still corrupt) -> exit -> clear -> Attempt 3 (safe, clean)
      expect(events).toEqual(["loadUrl", "exit", "loadUrl", "exit", "clear", "loadUrl"]);
      expect(seenParams[2].n_gpu_layers).toBe(0);
      expect(seenParams[2].n_threads).toBe(1);
      expect(seenParams[2].n_ctx).toBe(1024);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("clears OPFS cache immediately when a cache File read failed error occurs", async () => {
    const { fetchMock } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    let cacheBroken = true;
    const events: string[] = [];

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => false,
        createInstance: () => {
          let loaded = false;
          return {
            isModelLoaded: () => loaded,
            exit: vi.fn(async () => {
              events.push("exit");
              loaded = false;
            }),
            cacheManager: {
              clear: vi.fn(async () => {
                events.push("clear");
                cacheBroken = false;
              }),
            },
            loadModelFromUrl: vi.fn(async () => {
              events.push("loadUrl");
              if (cacheBroken) {
                throw new WllamaRuntimeError("File read failed: NotReadableError", "");
              }
              loaded = true;
            }),
            loadModel: vi.fn(async () => {}),
          } as unknown as import("@wllama/wllama").Wllama;
        },
      });

      await engine.loadModel({
        modelKey: "lfm2-350m-q4-k-m",
        url: MODEL_URL,
        strictSha256: false,
      });

      expect(engine.isLoaded()).toBe(true);
      // Skipped redundant cached safe retry and cleared broken OPFS entry immediately after exit.
      expect(events).toEqual(["loadUrl", "exit", "clear", "loadUrl"]);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("formats unrecoverable (ABORT) into a clean user-facing message without raw (ABORT)", async () => {
    const { fetchMock, getFullDownloads } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    try {
      // Unrecoverable on OPFS path
      const clearSpy = vi.fn(async () => {});
      const engineOpfs = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => false,
        createInstance: () =>
          ({
            isModelLoaded: () => false,
            exit: vi.fn(async () => {}),
            cacheManager: { clear: clearSpy },
            loadModelFromUrl: vi.fn(async () => {
              throw new WllamaRuntimeError("(ABORT) exit(1)", "wasm_oom");
            }),
            loadModel: vi.fn(async () => {}),
          }) as unknown as import("@wllama/wllama").Wllama,
      });

      let caughtOpfs: unknown = null;
      try {
        await engineOpfs.loadModel({
          modelKey: "huihui-qwen3.5-2b-abliterated-q4-k-m",
          url: MODEL_URL,
          strictSha256: false,
        });
      } catch (err) {
        caughtOpfs = err;
      }

      expect(isLocalModelRuntimeError(caughtOpfs)).toBe(true);
      expect((caughtOpfs as Error).message).not.toContain("(ABORT)");
      expect((caughtOpfs as Error).message).not.toContain("exit(1)");
      expect((caughtOpfs as Error).message).toMatch(/safe CPU mode/i);
      expect((caughtOpfs as Error).message).toMatch(/LFM2 350M/i);
      expect(clearSpy).toHaveBeenCalledTimes(1);
      expect(engineOpfs.isLoaded()).toBe(false);

      // Unrecoverable on memory-blob path (strictSha256 or no OPFS) downloads blob only ONCE.
      const engineBlob = new BrowserWeightEngine({
        checkOpfsAvailable: async () => false,
        isMobile: () => false,
        createInstance: () =>
          ({
            isModelLoaded: () => false,
            exit: vi.fn(async () => {}),
            cacheManager: { clear: vi.fn(async () => {}) },
            loadModelFromUrl: vi.fn(async () => {}),
            loadModel: vi.fn(async () => {
              throw new WllamaRuntimeError("(ABORT) Out of memory", "wasm_oom");
            }),
          }) as unknown as import("@wllama/wllama").Wllama,
      });

      let caughtBlob: unknown = null;
      try {
        await engineBlob.loadModel({
          modelKey: "huihui-qwen3.5-2b-abliterated-q4-k-m",
          url: MODEL_URL,
          strictSha256: false,
        });
      } catch (err) {
        caughtBlob = err;
      }

      expect(isLocalModelRuntimeError(caughtBlob)).toBe(true);
      expect((caughtBlob as Error).message).not.toContain("(ABORT)");
      expect((caughtBlob as Error).message).toMatch(/out of memory/i);
      expect((caughtBlob as Error).message).toMatch(/LFM2 350M/i);
      expect(getFullDownloads()).toBe(1);
      expect(engineBlob.isLoaded()).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("unloads crashed worker on generateReply (ABORT), shows clean message, and reloads in safe mode", async () => {
    const { fetchMock } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    const loadParamsHistory: Array<Record<string, unknown>> = [];
    const exitSpy = vi.fn(async () => {});
    let shouldCrashInference = true;

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => false,
        createInstance: () => {
          let loaded = false;
          return {
            isModelLoaded: () => loaded,
            exit: async () => {
              loaded = false;
              await exitSpy();
            },
            cacheManager: { clear: vi.fn(async () => {}) },
            loadModelFromUrl: vi.fn(async (_url: string, params: Record<string, unknown>) => {
              loadParamsHistory.push(params);
              loaded = true;
            }),
            loadModel: vi.fn(async () => {
              loaded = true;
            }),
            createChatCompletion: vi.fn(async (opts: { onData?: (chunk: unknown) => void }) => {
              if (shouldCrashInference) {
                shouldCrashInference = false;
                throw new WllamaRuntimeError("(ABORT) ", "ggml_webgpu_compute_abort");
              }
              opts.onData?.({
                choices: [{ delta: { content: "Recovered reply" } }],
                timings: { predicted_n: 2, predicted_per_second: 25 },
              });
            }),
          } as unknown as import("@wllama/wllama").Wllama;
        },
      });

      // Initial load on desktop uses default WebGPU params.
      await engine.loadModel({
        modelKey: "lfm2-350m-q4-k-m",
        url: MODEL_URL,
        strictSha256: false,
        nCtx: 2048,
      });
      expect(loadParamsHistory[0].n_gpu_layers).toBeUndefined();

      // Inference hits (ABORT) -> cleanly unloaded, clean human message with no "(ABORT)".
      let genErr: unknown = null;
      try {
        await engine.generateReply({
          messages: [{ role: "user", content: "hi" }],
          onToken: () => {},
        });
      } catch (err) {
        genErr = err;
      }

      expect(genErr).toBeInstanceOf(Error);
      expect((genErr as Error).message).not.toContain("(ABORT)");
      expect((genErr as Error).message).toMatch(/safe CPU mode/i);
      expect(engine.isLoaded()).toBe(false);
      expect(exitSpy).toHaveBeenCalledTimes(1);

      // Reloading the same model automatically boots straight into safe CPU mode!
      await engine.loadModel({
        modelKey: "lfm2-350m-q4-k-m",
        url: MODEL_URL,
        strictSha256: false,
        nCtx: 2048,
      });
      expect(loadParamsHistory[1].n_gpu_layers).toBe(0);
      expect(loadParamsHistory[1].n_threads).toBe(1);
      expect(loadParamsHistory[1].n_ctx).toBe(1024);

      const reply = await engine.generateReply({
        messages: [{ role: "user", content: "hi again" }],
        onToken: () => {},
      });
      expect(reply.text).toBe("Recovered reply");
      expect(reply.aborted).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("handles strict SHA-256 downloadAndVerifyGgufBlob with preallocated buffer and overflow fallback", async () => {
    const payload = new Uint8Array([
      0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0xaa, 0xbb, 0xcc, 0xdd, 0xee, 0xff,
    ]);
    const expectedSha = await computeSha256Hex(payload);

    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        const makeStream = () =>
          new ReadableStream<Uint8Array>({
            start(controller) {
              controller.enqueue(payload.slice(0, 3));
              controller.enqueue(payload.slice(3, 9));
              controller.enqueue(payload.slice(9));
              controller.close();
            },
          });
        if (url.includes("exact")) {
          return new Response(makeStream(), {
            status: 200,
            headers: { "content-length": String(payload.byteLength) },
          });
        }
        // Under-reported content-length triggers prealloc -> overflow chunks fallback cleanly.
        return new Response(makeStream(), {
          status: 200,
          headers: { "content-length": "6" },
        });
      }),
    );

    try {
      const exact = await downloadAndVerifyGgufBlob(
        "https://gateway.solanainternet.com/media/exact",
        expectedSha,
      );
      expect(exact.sha256).toBe(expectedSha);
      expect(exact.bytes).toBe(payload.byteLength);
      expect(new Uint8Array(await exact.blob.arrayBuffer())).toEqual(payload);

      const overflow = await downloadAndVerifyGgufBlob(
        "https://gateway.solanainternet.com/media/overflow",
        expectedSha,
      );
      expect(overflow.sha256).toBe(expectedSha);
      expect(overflow.bytes).toBe(payload.byteLength);
      expect(new Uint8Array(await overflow.blob.arrayBuffer())).toEqual(payload);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("uses CPU-only mobile defaults and steps down to 1 thread + 1024 ctx on mobile abort", async () => {
    const { fetchMock } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    const seenParams: Array<Record<string, unknown>> = [];
    let attempt = 0;

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => true,
        createInstance: () => {
          let loaded = false;
          return {
            isModelLoaded: () => loaded,
            exit: vi.fn(async () => {
              loaded = false;
            }),
            cacheManager: { clear: vi.fn(async () => {}) },
            loadModelFromUrl: vi.fn(async (_url: string, params: Record<string, unknown>) => {
              attempt += 1;
              seenParams.push(params);
              if (attempt === 1) {
                throw new WllamaRuntimeError("(ABORT) ", "ios_pthread_oom");
              }
              loaded = true;
            }),
            loadModel: vi.fn(async () => {}),
          } as unknown as import("@wllama/wllama").Wllama;
        },
      });

      await engine.loadModel({
        modelKey: "lfm2-350m-q4-k-m",
        url: MODEL_URL,
        strictSha256: false,
        nCtx: 2048,
      });

      expect(attempt).toBe(2);
      expect(engine.isLoaded()).toBe(true);
      expect(engine.getActiveContextSize()).toBe(1024);
      // Attempt 1 on mobile already skips WebGPU (n_gpu_layers: 0) and caps threads at 2.
      expect(seenParams[0].n_gpu_layers).toBe(0);
      expect(seenParams[0].token_embd_on_gpu).toBe(false);
      expect(seenParams[0].n_threads).toBeLessThanOrEqual(MOBILE_INITIAL_MAX_THREADS);
      // Attempt 2 drops to single-thread + 1024 ctx.
      expect(seenParams[1].n_gpu_layers).toBe(0);
      expect(seenParams[1].n_threads).toBe(1);
      expect(seenParams[1].n_ctx).toBe(1024);
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("reuses verified Blob on strictSha256 safe-mode retry without re-downloading or re-hashing", async () => {
    const expectedSha = await computeSha256Hex(GGUF_SAMPLE);
    const { fetchMock, getFullDownloads } = makeRangeAndBodyFetch(GGUF_SAMPLE);
    const digestSpy = vi.spyOn(crypto.subtle, "digest");
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    const seenBlobs: Blob[] = [];
    const seenParams: Array<Record<string, unknown>> = [];
    let attempt = 0;

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => false,
        createInstance: () => {
          let loaded = false;
          return {
            isModelLoaded: () => loaded,
            exit: vi.fn(async () => {
              loaded = false;
            }),
            cacheManager: { clear: vi.fn(async () => {}) },
            loadModelFromUrl: vi.fn(async () => {}),
            loadModel: vi.fn(async (blobs: Blob[], params: Record<string, unknown>) => {
              attempt += 1;
              seenBlobs.push(blobs[0]);
              seenParams.push(params);
              if (attempt === 1) {
                throw new WllamaRuntimeError("(ABORT) ", "webgpu_init_abort");
              }
              loaded = true;
            }),
          } as unknown as import("@wllama/wllama").Wllama;
        },
      });

      const res = await engine.loadModel({
        modelKey: "lfm2-350m-q4-k-m",
        url: MODEL_URL,
        expectedSha256: expectedSha,
        strictSha256: true,
        nCtx: 2048,
      });

      expect(res.verifiedSha256).toBe(expectedSha);
      expect(attempt).toBe(2);
      expect(getFullDownloads()).toBe(1);
      expect(digestSpy).toHaveBeenCalledTimes(1);
      expect(seenBlobs[1]).toBe(seenBlobs[0]);
      expect(seenParams[1].n_gpu_layers).toBe(0);
      expect(seenParams[1].n_threads).toBe(1);
      expect(seenParams[1].n_ctx).toBe(1024);
    } finally {
      digestSpy.mockRestore();
      vi.unstubAllGlobals();
    }
  });

  it("does not trigger safe-mode retry or clear OPFS cache when user cancels via AbortSignal", async () => {
    const { fetchMock } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    const controller = new AbortController();
    const clearSpy = vi.fn(async () => {});
    const exitSpy = vi.fn(async () => {});
    let loadCalls = 0;

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => false,
        createInstance: () =>
          ({
            isModelLoaded: () => false,
            exit: exitSpy,
            cacheManager: { clear: clearSpy },
            loadModelFromUrl: vi.fn(async () => {
              loadCalls += 1;
              controller.abort(new DOMException("User cancelled", "AbortError"));
              throw new WllamaRuntimeError("(ABORT) ", "cancelled_worker");
            }),
            loadModel: vi.fn(async () => {}),
          }) as unknown as import("@wllama/wllama").Wllama,
      });

      await expect(
        engine.loadModel({
          modelKey: "lfm2-350m-q4-k-m",
          url: MODEL_URL,
          strictSha256: false,
          signal: controller.signal,
        }),
      ).rejects.toThrow();

      expect(loadCalls).toBe(1);
      expect(clearSpy).not.toHaveBeenCalled();
      expect(exitSpy).toHaveBeenCalled();
    } finally {
      vi.unstubAllGlobals();
    }
  });

  it("does not unload a concurrent replacement load when cancelled during OPFS clearOpfsCache", async () => {
    const { fetchMock } = makeRangeAndBodyFetch();
    stubBrowserGlobals(fetchMock as unknown as typeof fetch);

    let releaseClear!: () => void;
    let clearStarted!: () => void;
    const clearStartedPromise = new Promise<void>((resolve) => {
      clearStarted = resolve;
    });
    const clearGate = new Promise<void>((resolve) => {
      releaseClear = resolve;
    });

    const controllerA = new AbortController();
    const progressA: string[] = [];
    let created = 0;
    const modelBExitSpy = vi.fn(async () => {});
    let modelBLoaded = false;

    try {
      const engine = new BrowserWeightEngine({
        checkOpfsAvailable: async () => true,
        isMobile: () => false,
        createInstance: () => {
          const idx = ++created;
          if (idx === 1) {
            // Model A: throws cache read abort so it goes straight into clearOpfsCache.
            return {
              isModelLoaded: () => false,
              exit: vi.fn(async () => {}),
              cacheManager: {
                clear: vi.fn(async () => {
                  clearStarted();
                  await clearGate;
                }),
              },
              loadModelFromUrl: vi.fn(async () => {
                throw new WllamaRuntimeError("File read failed: NotReadableError", "");
              }),
              loadModel: vi.fn(async () => {}),
            } as unknown as import("@wllama/wllama").Wllama;
          }
          // Model B (concurrent replacement load while Model A is awaiting clearOpfsCache).
          return {
            isModelLoaded: () => modelBLoaded,
            exit: async () => {
              modelBLoaded = false;
              await modelBExitSpy();
            },
            cacheManager: { clear: vi.fn(async () => {}) },
            loadModelFromUrl: vi.fn(async () => {
              modelBLoaded = true;
            }),
            loadModel: vi.fn(async () => {
              modelBLoaded = true;
            }),
          } as unknown as import("@wllama/wllama").Wllama;
        },
      });

      const loadAPromise = engine.loadModel({
        modelKey: "model-a",
        url: MODEL_URL,
        strictSha256: false,
        signal: controllerA.signal,
        onProgress: (ev) => progressA.push(ev.message),
      });

      // Wait until Load A is suspended inside await clearOpfsCache().
      await clearStartedPromise;

      // User cancels Load A and immediately loads Model B.
      controllerA.abort(new DOMException("Switched model", "AbortError"));
      await engine.loadModel({
        modelKey: "model-b",
        url: MODEL_URL,
        strictSha256: false,
      });

      expect(engine.isLoaded()).toBe(true);
      expect(modelBExitSpy).not.toHaveBeenCalled();

      // Resume Load A's pending clearOpfsCache and verify Load A aborts without touching Model B!
      releaseClear();
      await expect(loadAPromise).rejects.toThrow(/Switched model|Aborted/i);

      expect(engine.isLoaded()).toBe(true);
      expect(modelBExitSpy).not.toHaveBeenCalled();
      expect(progressA.some((m) => /Cache reset/i.test(m))).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

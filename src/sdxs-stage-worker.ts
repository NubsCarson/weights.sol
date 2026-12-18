// Dedicated Web Worker for low-RAM mobile SDXS-512 execution:
// 1. "stage-asset": 4 MiB HTTP Range download -> incremental SHA-256 -> OPFS SyncAccessHandle
//    (+ on-the-fly ONNX protobuf external-data splitting and JIT QCast/QMul reordering).
// 2. "run-stage": Ephemeral 1-stage ORT inference (CLIP, UNet, or VAE) reading split OPFS
//    files via externalData, returning only the small output tensor via transferable before
//    the main thread terminates the worker to reclaim 100% of WebAssembly.Memory.

import { pickCandidateError } from "./candidate-error.ts";
import { IncrementalSha256, OnnxStreamSplitter } from "./onnx-stream-split.ts";
import type { ImageBackend } from "./types.ts";

export type OrtWasmVariant = "jspi" | "basic" | "asyncify";

export interface SplitAssetMeta {
  readonly formatVersion: number;
  readonly sourceSha256: string;
  readonly sourceBytes: number;
  readonly sha256Verified: boolean;
  readonly jitBytes: number;
  readonly dataBytes: number;
  readonly dataFilename: string;
  readonly movedCastMulPairs: number;
}

export interface StageAssetRequest {
  readonly type: "stage-asset";
  readonly urls: readonly string[];
  readonly expectedBytes: number;
  readonly expectedSha256: string;
  readonly strictSha256: boolean;
  readonly opfsDirName: string;
  readonly targetFilename: string;
  readonly splitOnnx: boolean;
  readonly jitFilename?: string;
  readonly dataFilename?: string;
  readonly metaFilename?: string;
  readonly legacyRawFilename?: string;
  readonly chunkSizeBytes?: number;
}

export interface SerializedStageFeed {
  readonly type: "int64" | "float32";
  readonly buffer: ArrayBuffer;
  readonly dims: readonly number[];
}

export interface RunStageRequest {
  readonly type: "run-stage";
  readonly stage: "clip" | "unet" | "vae";
  readonly backend: ImageBackend;
  readonly ortVariant: OrtWasmVariant;
  readonly mjsUrl: string;
  readonly wasmUrl?: string;
  readonly wasmOpfsFileName?: string;
  readonly opfsDirName: string;
  readonly modelOpfsName: string;
  readonly extDataPath?: string;
  readonly extDataOpfsName?: string;
  readonly graphOpt: "disabled" | "basic" | "all";
  readonly preferredOutputName?: string;
  readonly feeds: Readonly<Record<string, SerializedStageFeed>>;
}

export type SdxsWorkerRequest = StageAssetRequest | RunStageRequest;

export type SdxsWorkerMessage =
  | {
      readonly type: "progress";
      readonly phase: "downloading" | "verifying";
      readonly loaded: number;
      readonly total: number;
    }
  | {
      readonly type: "stage-asset-done";
      readonly ok: true;
      readonly fromCache: boolean;
      readonly bytes: number;
    }
  | {
      readonly type: "stage-asset-done";
      readonly ok: false;
      readonly error: string;
    }
  | {
      readonly type: "run-stage-done";
      readonly ok: true;
      readonly stage: "clip" | "unet" | "vae";
      readonly dims: readonly number[];
      readonly buffer: ArrayBuffer;
    }
  | {
      readonly type: "run-stage-done";
      readonly ok: false;
      readonly stage: "clip" | "unet" | "vae";
      readonly error: string;
    };

interface OpfsSyncAccessHandle {
  read(buffer: ArrayBufferView, options?: { readonly at?: number }): number;
  write(buffer: ArrayBufferView, options?: { readonly at?: number }): number;
  truncate(newSize: number): void;
  flush(): void;
  getSize(): number;
  close(): void;
}

interface OpfsFileHandleWithSync extends FileSystemFileHandle {
  createSyncAccessHandle?: () => Promise<OpfsSyncAccessHandle>;
}

interface WorkerScopeLike {
  onmessage: ((event: MessageEvent<SdxsWorkerRequest>) => void) | null;
  postMessage(message: SdxsWorkerMessage, transfer?: Transferable[]): void;
}

type OrtModuleLike = typeof import("onnxruntime-web/webgpu");

const DEFAULT_RANGE_CHUNK_BYTES = 4 * 1024 * 1024;
const SPLIT_FORMAT_VERSION = 1;
export const STAGE_POST_CREATE_YIELD_MS = 600;
const utf8Encoder = new TextEncoder();

const workerSelf = globalThis as unknown as WorkerScopeLike;

function parseContentRangeTotal(header: string | null): number | null {
  if (!header) return null;
  const match = /\/(\d+)$/.exec(header.trim());
  if (!match) return null;
  const total = Number(match[1]);
  return Number.isSafeInteger(total) && total > 0 ? total : null;
}

function writeAllSync(handle: OpfsSyncAccessHandle, data: Uint8Array, at: number): void {
  let written = 0;
  while (written < data.byteLength) {
    const view = written === 0 ? data : data.subarray(written);
    const n = handle.write(view, { at: at + written });
    if (n <= 0) {
      throw new Error(`OPFS SyncAccessHandle short write at offset ${at + written}.`);
    }
    written += n;
  }
}

async function openSyncHandle(
  dir: FileSystemDirectoryHandle,
  filename: string,
  create: boolean,
): Promise<OpfsSyncAccessHandle> {
  const fh = (await dir.getFileHandle(filename, { create })) as OpfsFileHandleWithSync;
  if (typeof fh.createSyncAccessHandle !== "function") {
    throw new Error("OPFS createSyncAccessHandle() is not available in this Web Worker.");
  }
  return fh.createSyncAccessHandle();
}

async function writeSmallFileOpfs(
  dir: FileSystemDirectoryHandle,
  filename: string,
  bytes: Uint8Array,
): Promise<void> {
  const handle = await openSyncHandle(dir, filename, true);
  try {
    handle.truncate(0);
    writeAllSync(handle, bytes, 0);
    handle.flush();
  } finally {
    handle.close();
  }
}

async function hashOpfsFileStreaming(
  dir: FileSystemDirectoryHandle,
  filename: string,
  chunkSizeBytes: number,
): Promise<{ readonly hex: string; readonly size: number }> {
  const handle = await openSyncHandle(dir, filename, false);
  try {
    const size = handle.getSize();
    const hasher = new IncrementalSha256();
    const buf = new Uint8Array(Math.min(chunkSizeBytes, Math.max(65536, size)));
    let off = 0;
    while (off < size) {
      const toRead = Math.min(buf.byteLength, size - off);
      const view = toRead === buf.byteLength ? buf : buf.subarray(0, toRead);
      const n = handle.read(view, { at: off });
      if (n <= 0) break;
      hasher.update(n === toRead ? view : view.subarray(0, n));
      off += n;
    }
    return { hex: hasher.digestHex(), size };
  } finally {
    handle.close();
  }
}

async function isSplitCacheValid(
  dir: FileSystemDirectoryHandle,
  req: StageAssetRequest,
): Promise<boolean> {
  if (!req.metaFilename || !req.jitFilename || !req.dataFilename) {
    return false;
  }
  try {
    const metaFile = await (await dir.getFileHandle(req.metaFilename)).getFile();
    const meta = JSON.parse(await metaFile.text()) as Partial<SplitAssetMeta>;
    if (meta.formatVersion !== SPLIT_FORMAT_VERSION) return false;
    if (req.expectedBytes > 0 && meta.sourceBytes !== req.expectedBytes) return false;
    if (
      req.expectedSha256 &&
      meta.sourceSha256?.toLowerCase() !== req.expectedSha256.toLowerCase()
    ) {
      return false;
    }
    if (req.strictSha256 && req.expectedSha256 && !meta.sha256Verified) {
      return false;
    }
    if (meta.dataFilename !== req.dataFilename) return false;

    const jitFile = await (await dir.getFileHandle(req.jitFilename)).getFile();
    const dataFile = await (await dir.getFileHandle(req.dataFilename)).getFile();
    if (jitFile.size !== meta.jitBytes || dataFile.size !== meta.dataBytes) {
      return false;
    }
    return jitFile.size > 0;
  } catch {
    return false;
  }
}

async function tryMigrateLegacyOpfsOnnx(
  dir: FileSystemDirectoryHandle,
  req: StageAssetRequest,
  chunkSizeBytes: number,
): Promise<boolean> {
  if (!req.legacyRawFilename || !req.jitFilename || !req.dataFilename || !req.metaFilename) {
    return false;
  }
  let legacySize = 0;
  try {
    const legacyFile = await (await dir.getFileHandle(req.legacyRawFilename)).getFile();
    legacySize = legacyFile.size;
    if (req.expectedBytes > 0 && legacySize !== req.expectedBytes) {
      await dir.removeEntry(req.legacyRawFilename).catch(() => {});
      return false;
    }
  } catch {
    return false;
  }

  let srcHandle: OpfsSyncAccessHandle | null = null;
  let dataHandle: OpfsSyncAccessHandle | null = null;
  try {
    srcHandle = await openSyncHandle(dir, req.legacyRawFilename, false);
    dataHandle = await openSyncHandle(dir, req.dataFilename, true);
    dataHandle.truncate(0);

    const hasher = req.strictSha256 && req.expectedSha256 ? new IncrementalSha256() : null;
    const splitter = new OnnxStreamSplitter({
      externalDataLocation: req.dataFilename,
      onExternalDataChunk: (slice, offset) => {
        if (dataHandle) {
          writeAllSync(dataHandle, slice, offset);
        }
      },
    });

    const buf = new Uint8Array(Math.min(chunkSizeBytes, Math.max(65536, legacySize)));
    let off = 0;
    let lastProgressAt = 0;
    while (off < legacySize) {
      const toRead = Math.min(buf.byteLength, legacySize - off);
      const view = toRead === buf.byteLength ? buf : buf.subarray(0, toRead);
      const n = srcHandle.read(view, { at: off });
      if (n <= 0) {
        throw new Error(`Unexpected EOF migrating cached ${req.legacyRawFilename}.`);
      }
      const chunk = n === toRead ? view : view.subarray(0, n);
      hasher?.update(chunk);
      splitter.push(chunk);
      off += n;
      const now = performance.now();
      if (now - lastProgressAt >= 80 || off >= legacySize) {
        lastProgressAt = now;
        workerSelf.postMessage({
          type: "progress",
          phase: "verifying",
          loaded: off,
          total: legacySize,
        });
      }
    }

    dataHandle.flush();
    dataHandle.close();
    dataHandle = null;
    srcHandle.close();
    srcHandle = null;

    if (hasher && req.expectedSha256) {
      const actualHex = hasher.digestHex();
      if (actualHex !== req.expectedSha256.toLowerCase()) {
        await dir.removeEntry(req.dataFilename).catch(() => {});
        await dir.removeEntry(req.legacyRawFilename).catch(() => {});
        return false;
      }
    }

    const result = splitter.finish();
    await writeSmallFileOpfs(dir, req.jitFilename, result.jitOnnxBytes);
    const meta: SplitAssetMeta = {
      formatVersion: SPLIT_FORMAT_VERSION,
      sourceSha256: req.expectedSha256.toLowerCase(),
      sourceBytes: off,
      sha256Verified: Boolean(hasher && req.expectedSha256),
      jitBytes: result.jitOnnxBytes.byteLength,
      dataBytes: result.externalDataBytes,
      dataFilename: req.dataFilename,
      movedCastMulPairs: result.movedCastMulPairs,
    };
    await writeSmallFileOpfs(dir, req.metaFilename, utf8Encoder.encode(JSON.stringify(meta)));
    await dir.removeEntry(req.legacyRawFilename).catch(() => {});
    return true;
  } catch {
    try {
      dataHandle?.close();
    } catch {
      // Ignore close error during cleanup
    }
    try {
      srcHandle?.close();
    } catch {
      // Ignore close error during cleanup
    }
    await dir.removeEntry(req.dataFilename).catch(() => {});
    await dir.removeEntry(req.jitFilename).catch(() => {});
    await dir.removeEntry(req.metaFilename).catch(() => {});
    return false;
  }
}

async function streamUrlWithRangeFallback(
  url: string,
  expectedBytes: number,
  chunkSizeBytes: number,
  onChunk: (chunk: Uint8Array, totalLoaded: number, totalBytes: number) => void,
): Promise<number> {
  const firstEnd = expectedBytes > 0 ? Math.min(chunkSizeBytes - 1, expectedBytes - 1) : chunkSizeBytes - 1;
  const firstResp = await fetch(url, {
    credentials: "omit",
    cache: "no-store",
    headers: { Range: `bytes=0-${firstEnd}` },
  });

  if (firstResp.status === 206) {
    const contentRangeTotal = parseContentRangeTotal(firstResp.headers.get("content-range"));
    const totalBytes = contentRangeTotal ?? expectedBytes;
    const firstChunk = new Uint8Array(await firstResp.arrayBuffer());
    if (firstChunk.byteLength === 0) {
      throw new Error(`Empty HTTP 206 response chunk from ${url}`);
    }
    let offset = firstChunk.byteLength;
    onChunk(firstChunk, offset, totalBytes || offset);

    while (totalBytes > 0 ? offset < totalBytes : firstChunk.byteLength === chunkSizeBytes) {
      const end =
        totalBytes > 0 ? Math.min(offset + chunkSizeBytes - 1, totalBytes - 1) : offset + chunkSizeBytes - 1;
      const resp = await fetch(url, {
        credentials: "omit",
        cache: "no-store",
        headers: { Range: `bytes=${offset}-${end}` },
      });
      if (resp.status === 416 && totalBytes === 0) {
        break;
      }
      if (resp.status !== 206) {
        throw new Error(`Expected HTTP 206 for range ${offset}-${end}, got ${resp.status} (${url})`);
      }
      const chunk = new Uint8Array(await resp.arrayBuffer());
      if (chunk.byteLength === 0) {
        throw new Error(`Empty HTTP 206 response chunk at offset ${offset} (${url})`);
      }
      offset += chunk.byteLength;
      onChunk(chunk, offset, totalBytes || offset);
      if (totalBytes === 0 && chunk.byteLength < chunkSizeBytes) {
        break;
      }
    }
    return offset;
  }

  if (!firstResp.ok) {
    throw new Error(`HTTP ${firstResp.status} downloading ${url}`);
  }

  // Fallback when server ignores Range and responds with HTTP 200.
  const headerLength = Number(firstResp.headers.get("content-length") || 0);
  const totalBytes = headerLength || expectedBytes || 0;
  if (!firstResp.body) {
    const bytes = new Uint8Array(await firstResp.arrayBuffer());
    onChunk(bytes, bytes.byteLength, totalBytes || bytes.byteLength);
    return bytes.byteLength;
  }

  const reader = firstResp.body.getReader();
  let offset = 0;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value && value.byteLength > 0) {
        offset += value.byteLength;
        onChunk(value, offset, totalBytes || offset);
      }
    }
  } catch (error) {
    await reader.cancel().catch(() => {});
    throw error;
  }
  return offset;
}

async function handleStageAsset(req: StageAssetRequest): Promise<void> {
  const chunkSizeBytes = req.chunkSizeBytes ?? DEFAULT_RANGE_CHUNK_BYTES;
  const root = await navigator.storage.getDirectory();
  const dir = await root.getDirectoryHandle(req.opfsDirName, { create: true });

  if (req.splitOnnx) {
    if (await isSplitCacheValid(dir, req)) {
      workerSelf.postMessage({
        type: "stage-asset-done",
        ok: true,
        fromCache: true,
        bytes: req.expectedBytes,
      });
      return;
    }
    if (await tryMigrateLegacyOpfsOnnx(dir, req, chunkSizeBytes)) {
      workerSelf.postMessage({
        type: "stage-asset-done",
        ok: true,
        fromCache: true,
        bytes: req.expectedBytes,
      });
      return;
    }
  } else {
    try {
      const existingFile = await (await dir.getFileHandle(req.targetFilename)).getFile();
      const sizeValid =
        req.expectedBytes > 0 ? existingFile.size === req.expectedBytes : existingFile.size > 0;
      if (sizeValid) {
        if (req.strictSha256 && req.expectedSha256) {
          workerSelf.postMessage({
            type: "progress",
            phase: "verifying",
            loaded: existingFile.size,
            total: req.expectedBytes || existingFile.size,
          });
          const hashed = await hashOpfsFileStreaming(dir, req.targetFilename, chunkSizeBytes);
          if (hashed.hex === req.expectedSha256.toLowerCase()) {
            workerSelf.postMessage({
              type: "stage-asset-done",
              ok: true,
              fromCache: true,
              bytes: existingFile.size,
            });
            return;
          }
          await dir.removeEntry(req.targetFilename).catch(() => {});
        } else {
          workerSelf.postMessage({
            type: "stage-asset-done",
            ok: true,
            fromCache: true,
            bytes: existingFile.size,
          });
          return;
        }
      } else {
        await dir.removeEntry(req.targetFilename).catch(() => {});
      }
    } catch {
      // Cache miss
    }
  }

  let lastError: unknown = null;
  for (const url of req.urls) {
    let syncHandle: OpfsSyncAccessHandle | null = null;
    try {
      const targetWriteName = req.splitOnnx ? req.dataFilename! : req.targetFilename;
      if (req.splitOnnx) {
        // Ensure no stale metadata survives while streaming a fresh split asset.
        if (req.metaFilename) await dir.removeEntry(req.metaFilename).catch(() => {});
        if (req.jitFilename) await dir.removeEntry(req.jitFilename).catch(() => {});
      }

      syncHandle = await openSyncHandle(dir, targetWriteName, true);
      syncHandle.truncate(0);

      const hasher = req.strictSha256 && req.expectedSha256 ? new IncrementalSha256() : null;
      const splitter = req.splitOnnx
        ? new OnnxStreamSplitter({
            externalDataLocation: req.dataFilename!,
            onExternalDataChunk: (slice, offset) => {
              if (syncHandle) {
                writeAllSync(syncHandle, slice, offset);
              }
            },
          })
        : null;

      let rawOffset = 0;
      let lastEmitAt = 0;

      const bytesRead = await streamUrlWithRangeFallback(
        url,
        req.expectedBytes,
        chunkSizeBytes,
        (chunk, totalLoaded, totalBytes) => {
          hasher?.update(chunk);
          if (splitter) {
            splitter.push(chunk);
          } else if (syncHandle) {
            writeAllSync(syncHandle, chunk, rawOffset);
            rawOffset += chunk.byteLength;
          }
          const now = performance.now();
          if (now - lastEmitAt >= 60 || (totalBytes > 0 && totalLoaded >= totalBytes)) {
            lastEmitAt = now;
            workerSelf.postMessage({
              type: "progress",
              phase: "downloading",
              loaded: totalLoaded,
              total: totalBytes,
            });
          }
        },
      );

      syncHandle.flush();
      syncHandle.close();
      syncHandle = null;

      if (req.expectedBytes > 0 && bytesRead !== req.expectedBytes) {
        throw new Error(
          `Size mismatch downloading ${req.targetFilename}: expected ${req.expectedBytes} B, got ${bytesRead} B.`,
        );
      }

      if (hasher && req.expectedSha256) {
        workerSelf.postMessage({
          type: "progress",
          phase: "verifying",
          loaded: bytesRead,
          total: req.expectedBytes || bytesRead,
        });
        const actualSha = hasher.digestHex();
        if (actualSha !== req.expectedSha256.toLowerCase()) {
          throw new Error(
            `SHA-256 mismatch for ${req.targetFilename}: expected ${req.expectedSha256.slice(0, 12)}..., got ${actualSha.slice(0, 12)}...`,
          );
        }
      }

      if (splitter && req.jitFilename && req.dataFilename && req.metaFilename) {
        const result = splitter.finish();
        await writeSmallFileOpfs(dir, req.jitFilename, result.jitOnnxBytes);
        const meta: SplitAssetMeta = {
          formatVersion: SPLIT_FORMAT_VERSION,
          sourceSha256: req.expectedSha256.toLowerCase(),
          sourceBytes: bytesRead,
          sha256Verified: Boolean(hasher && req.expectedSha256),
          jitBytes: result.jitOnnxBytes.byteLength,
          dataBytes: result.externalDataBytes,
          dataFilename: req.dataFilename,
          movedCastMulPairs: result.movedCastMulPairs,
        };
        await writeSmallFileOpfs(dir, req.metaFilename, utf8Encoder.encode(JSON.stringify(meta)));
      }

      workerSelf.postMessage({
        type: "stage-asset-done",
        ok: true,
        fromCache: false,
        bytes: bytesRead,
      });
      return;
    } catch (error) {
      try {
        syncHandle?.close();
      } catch {
        // Ignore close failure during rollback
      }
      if (req.splitOnnx) {
        if (req.metaFilename) await dir.removeEntry(req.metaFilename).catch(() => {});
        if (req.jitFilename) await dir.removeEntry(req.jitFilename).catch(() => {});
        if (req.dataFilename) await dir.removeEntry(req.dataFilename).catch(() => {});
      } else {
        await dir.removeEntry(req.targetFilename).catch(() => {});
      }
      lastError = pickCandidateError(lastError, error);
    }
  }

  workerSelf.postMessage({
    type: "stage-asset-done",
    ok: false,
    error:
      lastError instanceof Error
        ? lastError.message
        : `Failed to download ${req.targetFilename}.`,
  });
}

async function importOrtVariant(variant: OrtWasmVariant): Promise<OrtModuleLike> {
  if (variant === "jspi") {
    return (await import("onnxruntime-web/jspi")) as unknown as OrtModuleLike;
  }
  if (variant === "basic") {
    return (await import("onnxruntime-web/wasm")) as unknown as OrtModuleLike;
  }
  return await import("onnxruntime-web/webgpu");
}

async function handleRunStage(req: RunStageRequest): Promise<void> {
  try {
    const ort = await importOrtVariant(req.ortVariant);
    ort.env.wasm.simd = true;
    ort.env.wasm.numThreads = 1;
    ort.env.logLevel = "error";

    const root = await navigator.storage.getDirectory();
    const dir = await root.getDirectoryHandle(req.opfsDirName);

    if (req.wasmOpfsFileName) {
      const wasmFile = await (await dir.getFileHandle(req.wasmOpfsFileName)).getFile();
      ort.env.wasm.wasmPaths = { mjs: req.mjsUrl };
      ort.env.wasm.wasmBinary = await wasmFile.arrayBuffer();
    } else {
      ort.env.wasm.wasmPaths = req.wasmUrl
        ? { mjs: req.mjsUrl, wasm: req.wasmUrl }
        : { mjs: req.mjsUrl };
    }

    // IMPORTANT: Never use storageBufferCacheMode: "disabled" on WebKit WebGPU (throws 1-byte alignment error).
    // Always use "lazyRelease" on mobile WebGPU.
    const executionProvider =
      req.backend === "webgpu"
        ? ({ name: "webgpu", storageBufferCacheMode: "lazyRelease" } as const)
        : "wasm";

    const sessionOptions: import("onnxruntime-web/webgpu").InferenceSession.SessionOptions = {
      executionProviders: [executionProvider],
      graphOptimizationLevel: req.graphOpt,
      enableCpuMemArena: false,
      enableMemPattern: true,
      logSeverityLevel: 3,
    };

    if (req.stage === "clip" || req.stage === "unet") {
      sessionOptions.extra = {
        session:
          req.backend === "webgpu"
            ? {
                use_device_allocator_for_initializers: "1",
                disable_prepacking: "1",
              }
            : {
                disable_prepacking: "1",
              },
      };
    }

    let modelBytes: Uint8Array<ArrayBuffer> | null = null;
    {
      const modelFile = await (await dir.getFileHandle(req.modelOpfsName)).getFile();
      modelBytes = new Uint8Array(await modelFile.arrayBuffer());
    }

    if (req.extDataPath && req.extDataOpfsName) {
      const dataFile = await (await dir.getFileHandle(req.extDataOpfsName)).getFile();
      sessionOptions.externalData = [{ path: req.extDataPath, data: dataFile }];
    }

    const session = await ort.InferenceSession.create(modelBytes, sessionOptions);
    modelBytes = null;
    sessionOptions.externalData = undefined;
    // Drop wasmBinary reference once WASM module is instantiated.
    ort.env.wasm.wasmBinary = undefined;

    if (req.stage === "clip" || req.stage === "unet") {
      // Yield briefly after session creation so WebKit's allocator scavenger reclaims
      // protobuf/graph initialization temporaries before run() allocates execution buffers.
      await new Promise<void>((resolve) => {
        setTimeout(resolve, STAGE_POST_CREATE_YIELD_MS);
      });
    }

    const ortFeeds: Record<string, import("onnxruntime-web/webgpu").Tensor> = {};
    let outMap: Record<string, import("onnxruntime-web/webgpu").Tensor> | null = null;
    try {
      for (const [key, feed] of Object.entries(req.feeds)) {
        if (feed.type === "int64") {
          ortFeeds[key] = new ort.Tensor("int64", new BigInt64Array(feed.buffer), feed.dims);
        } else {
          ortFeeds[key] = new ort.Tensor("float32", new Float32Array(feed.buffer), feed.dims);
        }
      }

      outMap = await session.run(ortFeeds, { logSeverityLevel: 3 });
      const outName =
        req.preferredOutputName && req.preferredOutputName in outMap
          ? req.preferredOutputName
          : Object.keys(outMap)[0];
      const outTensor = outMap[outName];
      const copied = new Float32Array(outTensor.data as Float32Array);
      const dims = [...outTensor.dims];

      for (const tensor of Object.values(ortFeeds)) {
        try {
          tensor.dispose?.();
        } catch {
          // Ignore already disposed tensor
        }
      }
      for (const tensor of Object.values(outMap)) {
        try {
          tensor.dispose?.();
        } catch {
          // Ignore already disposed tensor
        }
      }
      outMap = null;

      await session.release().catch(() => {});
      try {
        (ort.env.webgpu as { device?: { destroy?: () => void } } | undefined)?.device?.destroy?.();
      } catch {
        // Ignore WebGPU device destroy errors
      }

      workerSelf.postMessage(
        {
          type: "run-stage-done",
          ok: true,
          stage: req.stage,
          dims,
          buffer: copied.buffer,
        },
        [copied.buffer],
      );
    } catch (runError) {
      for (const tensor of Object.values(ortFeeds)) {
        try {
          tensor.dispose?.();
        } catch {
          // Ignore cleanup errors
        }
      }
      if (outMap) {
        for (const tensor of Object.values(outMap)) {
          try {
            tensor.dispose?.();
          } catch {
            // Ignore cleanup errors
          }
        }
      }
      await session.release().catch(() => {});
      throw runError;
    }
  } catch (error) {
    workerSelf.postMessage({
      type: "run-stage-done",
      ok: false,
      stage: req.stage,
      error: error instanceof Error ? error.message : String(error),
    });
  }
}

workerSelf.onmessage = (event: MessageEvent<SdxsWorkerRequest>) => {
  const req = event.data;
  if (req.type === "stage-asset") {
    void handleStageAsset(req);
  } else if (req.type === "run-stage") {
    void handleRunStage(req);
  }
};

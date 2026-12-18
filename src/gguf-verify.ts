export class ModelProbeHttpError extends Error {
  public readonly status: number;
  public readonly url: string;

  public constructor(status: number, url: string) {
    super(`Model header probe failed with HTTP ${status}.`);
    this.name = "ModelProbeHttpError";
    this.status = status;
    this.url = url;
  }
}

export class ModelInvalidHeaderError extends Error {
  public readonly magic: string;

  public constructor(magic: string) {
    super(`Invalid model header: expected "GGUF" magic bytes, got "${magic || "empty"}".`);
    this.name = "ModelInvalidHeaderError";
    this.magic = magic;
  }
}

export function isGgufMagic(bytes: Uint8Array): boolean {
  return (
    bytes.byteLength >= 4 &&
    bytes[0] === 0x47 &&
    bytes[1] === 0x47 &&
    bytes[2] === 0x55 &&
    bytes[3] === 0x46
  );
}

export function parseContentRangeTotal(header: string | null): number | null {
  if (!header) return null;
  const match = /bytes\s+\d+-\d+\/(\d+)/i.exec(header.trim());
  if (!match) return null;
  const total = Number(match[1]);
  return Number.isSafeInteger(total) && total > 0 ? total : null;
}

export async function verifyGgufHeader(
  url: string,
  signal?: AbortSignal,
): Promise<{
  readonly valid: boolean;
  readonly rangeSupported: boolean;
  readonly totalBytes: number | null;
  readonly magic: string;
}> {
  const response = await fetch(url, {
    method: "GET",
    headers: { Range: "bytes=0-3" },
    signal,
  });

  if (!response.ok && response.status !== 206) {
    throw new ModelProbeHttpError(response.status, url);
  }

  const rangeSupported =
    response.status === 206 ||
    response.headers.get("accept-ranges")?.toLowerCase().includes("bytes") === true;

  let headerBytes: Uint8Array;
  if (response.status === 206) {
    headerBytes = new Uint8Array(await response.arrayBuffer());
  } else if (response.body) {
    const reader = response.body.getReader();
    const collected = new Uint8Array(4);
    let offset = 0;
    try {
      while (offset < 4) {
        const { done, value } = await reader.read();
        if (done || !value) break;
        const take = Math.min(4 - offset, value.byteLength);
        collected.set(value.subarray(0, take), offset);
        offset += take;
      }
    } finally {
      await reader.cancel().catch(() => {});
    }
    headerBytes = collected.subarray(0, offset);
  } else {
    headerBytes = new Uint8Array(await response.arrayBuffer()).subarray(0, 4);
  }

  const magic = new TextDecoder("ascii").decode(headerBytes.subarray(0, 4));
  const totalBytes =
    parseContentRangeTotal(response.headers.get("content-range")) ??
    (response.headers.get("content-length") ? Number(response.headers.get("content-length")) : null);

  return {
    valid: isGgufMagic(headerBytes),
    rangeSupported,
    totalBytes: totalBytes && Number.isSafeInteger(totalBytes) ? totalBytes : null,
    magic,
  };
}

const BLOB_BATCH_FLUSH_BYTES = 16 * 1024 * 1024;
const MAX_PREALLOC_VERIFY_BYTES = 2 * 1024 * 1024 * 1024;
const EMPTY_UINT8 = new Uint8Array(0);

export async function computeSha256Hex(
  buffer: ArrayBuffer | Uint8Array<ArrayBuffer>,
): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", buffer);
  return Array.from(new Uint8Array(digest))
    .map((byte) => byte.toString(16).padStart(2, "0"))
    .join("");
}

export async function downloadAndVerifyGgufBlob(
  url: string,
  expectedSha256: string,
  onProgress?: (loaded: number, total: number) => void,
  signal?: AbortSignal,
): Promise<{ blob: Blob; sha256: string; bytes: number }> {
  const response = await fetch(url, { signal });
  if (!response.ok) {
    throw new Error(`Model download failed with HTTP ${response.status}.`);
  }

  const contentLength = Number(response.headers.get("content-length") || 0);
  const total = Number.isSafeInteger(contentLength) && contentLength > 0 ? contentLength : 0;
  const normalizedExpected = expectedSha256.trim().toLowerCase();
  const headerBytes = new Uint8Array(4);
  let headerOffset = 0;

  const captureHeaderAndVerify = (chunk: Uint8Array) => {
    if (headerOffset < 4) {
      const take = Math.min(4 - headerOffset, chunk.byteLength);
      headerBytes.set(chunk.subarray(0, take), headerOffset);
      headerOffset += take;
      if (headerOffset === 4 && !isGgufMagic(headerBytes)) {
        throw new Error("Downloaded payload does not start with valid GGUF magic bytes.");
      }
    }
  };

  if (!normalizedExpected) {
    // Flush incoming chunks into 16 MiB sub-Blobs as they arrive so JS heap does
    // not keep the full raw chunks array alive alongside the final Blob.
    const blobParts: Blob[] = [];
    const batch: Uint8Array<ArrayBuffer>[] = [];
    let batchBytes = 0;
    let loaded = 0;

    const flushBatch = () => {
      if (batch.length === 0) return;
      blobParts.push(new Blob(batch as unknown as BlobPart[], { type: "application/octet-stream" }));
      batch.length = 0;
      batchBytes = 0;
    };

    if (response.body) {
      const reader = response.body.getReader();
      try {
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          if (!value || value.byteLength === 0) continue;
          captureHeaderAndVerify(value);
          batch.push(value as Uint8Array<ArrayBuffer>);
          batchBytes += value.byteLength;
          loaded += value.byteLength;
          if (batchBytes >= BLOB_BATCH_FLUSH_BYTES) {
            flushBatch();
          }
          onProgress?.(loaded, total);
        }
      } catch (err) {
        await reader.cancel().catch(() => {});
        throw err;
      } finally {
        reader.releaseLock();
      }
    } else {
      let bytes: Uint8Array<ArrayBuffer> | null = new Uint8Array(await response.arrayBuffer());
      captureHeaderAndVerify(bytes);
      loaded = bytes.byteLength;
      onProgress?.(loaded, total || loaded);
      blobParts.push(new Blob([bytes], { type: "application/octet-stream" }));
      bytes = null;
    }

    if (headerOffset < 4 || !isGgufMagic(headerBytes)) {
      throw new Error("Downloaded payload does not start with valid GGUF magic bytes.");
    }

    flushBatch();
    const blob =
      blobParts.length === 1
        ? blobParts[0]
        : new Blob(blobParts, { type: "application/octet-stream" });
    blobParts.length = 0;

    return {
      blob,
      sha256: "",
      bytes: loaded,
    };
  }

  let prealloc: Uint8Array<ArrayBuffer> | null = null;
  let chunks: Uint8Array[] = [];
  let loaded = 0;

  if (response.body) {
    if (total > 0 && total <= MAX_PREALLOC_VERIFY_BYTES) {
      try {
        prealloc = new Uint8Array(total);
      } catch {
        prealloc = null;
      }
    }
    const reader = response.body.getReader();
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        if (!value || value.byteLength === 0) continue;
        captureHeaderAndVerify(value);
        if (prealloc) {
          if (loaded + value.byteLength <= prealloc.byteLength) {
            prealloc.set(value, loaded);
          } else {
            chunks.push(prealloc.slice(0, loaded), value);
            prealloc = null;
          }
        } else {
          chunks.push(value);
        }
        loaded += value.byteLength;
        onProgress?.(loaded, total);
      }
    } catch (err) {
      prealloc = null;
      chunks.length = 0;
      await reader.cancel().catch(() => {});
      throw err;
    } finally {
      reader.releaseLock();
    }
  } else {
    prealloc = new Uint8Array(await response.arrayBuffer());
    captureHeaderAndVerify(prealloc);
    loaded = prealloc.byteLength;
    onProgress?.(loaded, total || loaded);
  }

  if (headerOffset < 4 || !isGgufMagic(headerBytes)) {
    prealloc = null;
    chunks.length = 0;
    throw new Error("Downloaded payload does not start with valid GGUF magic bytes.");
  }

  let merged: Uint8Array<ArrayBuffer> | null;
  if (prealloc) {
    merged = loaded === prealloc.byteLength ? prealloc : prealloc.subarray(0, loaded);
    prealloc = null;
  } else {
    merged = new Uint8Array(loaded);
    let offset = 0;
    for (let i = 0; i < chunks.length; i += 1) {
      const chunk = chunks[i];
      merged.set(chunk, offset);
      offset += chunk.byteLength;
      chunks[i] = EMPTY_UINT8;
    }
    chunks.length = 0;
  }

  const actualSha256 = await computeSha256Hex(merged);
  if (actualSha256 !== normalizedExpected) {
    merged = null;
    throw new Error(
      `SHA-256 verification failed! Expected ${normalizedExpected.slice(0, 16)}... but got ${actualSha256.slice(0, 16)}...`,
    );
  }

  const blob = new Blob([merged], { type: "application/octet-stream" });
  merged = null;

  return {
    blob,
    sha256: actualSha256,
    bytes: loaded,
  };
}

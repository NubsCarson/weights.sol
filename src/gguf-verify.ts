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
    throw new Error(`Model header probe failed with HTTP ${response.status}.`);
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

export async function computeSha256Hex(buffer: ArrayBuffer): Promise<string> {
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

  const total = Number(response.headers.get("content-length") || 0);
  const chunks: Uint8Array[] = [];
  let loaded = 0;

  if (response.body) {
    const reader = response.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (value) {
        chunks.push(value);
        loaded += value.byteLength;
        onProgress?.(loaded, total);
      }
    }
  } else {
    const bytes = new Uint8Array(await response.arrayBuffer());
    chunks.push(bytes);
    loaded = bytes.byteLength;
    onProgress?.(loaded, total || loaded);
  }

  const merged = new Uint8Array(loaded);
  let offset = 0;
  for (const chunk of chunks) {
    merged.set(chunk, offset);
    offset += chunk.byteLength;
  }

  if (!isGgufMagic(merged)) {
    throw new Error("Downloaded payload does not start with valid GGUF magic bytes.");
  }

  const actualSha256 = await computeSha256Hex(merged.buffer);
  const normalizedExpected = expectedSha256.trim().toLowerCase();
  if (normalizedExpected && actualSha256 !== normalizedExpected) {
    throw new Error(
      `SHA-256 verification failed! Expected ${normalizedExpected.slice(0, 16)}... but got ${actualSha256.slice(0, 16)}...`,
    );
  }

  return {
    blob: new Blob([merged], { type: "application/octet-stream" }),
    sha256: actualSha256,
    bytes: loaded,
  };
}

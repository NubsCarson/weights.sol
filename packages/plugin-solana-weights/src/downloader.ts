import crypto from "node:crypto";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import type { VerifiedDownloadResult } from "./types.js";

export const DEFAULT_SOLANA_GATEWAY = "https://gateway.solanainternet.com";
export const FALLBACK_SOLANA_GATEWAY = "https://gateway.iqlabs.dev";
export const DEFAULT_BOARD_PDA = "H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4";

const SHA256_RE = /^[a-f0-9]{64}$/i;
const DEFAULT_CHUNK_BYTES = 4 * 1024 * 1024;

export class Sha256MismatchError extends Error {
  public readonly expected: string;
  public readonly actual: string;

  constructor(expected: string, actual: string) {
    super(
      `SHA-256 verification failed: expected ${expected}, got ${actual}. Unverified file was removed.`,
    );
    this.name = "Sha256MismatchError";
    this.expected = expected;
    this.actual = actual;
  }
}

export interface DownloadSolanaModelOptions {
  readonly modelSig?: string;
  readonly infoHash?: string;
  readonly gatewayUrl?: string;
  readonly fallbackGatewayUrl?: string;
  readonly boardPda?: string;
  readonly expectedSha256?: string;
  readonly cacheDir?: string;
  readonly fileName?: string;
  readonly chunkBytes?: number;
  readonly signal?: AbortSignal;
}

export interface ResolvedManifestModel {
  readonly sourceSig: string;
  readonly manifestSig: string;
  readonly name: string;
  readonly sha256: string;
  readonly bytes: number;
  readonly gatewayUsed: string;
}

function normalizeGateway(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

function buildGatewayList(primary?: string, fallback?: string): string[] {
  const list = [
    primary ? normalizeGateway(primary) : DEFAULT_SOLANA_GATEWAY,
    fallback ? normalizeGateway(fallback) : FALLBACK_SOLANA_GATEWAY,
  ].filter(Boolean);
  return [...new Set(list)];
}

function isGgufMagic(buf: Uint8Array): boolean {
  return (
    buf.byteLength >= 4 &&
    buf[0] === 0x47 &&
    buf[1] === 0x47 &&
    buf[2] === 0x55 &&
    buf[3] === 0x46
  );
}

function parseContentRangeTotal(header: string | null): number | null {
  if (!header) return null;
  const match = /bytes\s+\d+-\d+\/(\d+)/i.exec(header.trim());
  if (!match) return null;
  const total = Number(match[1]);
  return Number.isSafeInteger(total) && total > 0 ? total : null;
}

async function hashFileSha256(filePath: string): Promise<string> {
  return new Promise((resolve, reject) => {
    const hash = crypto.createHash("sha256");
    const stream = fs.createReadStream(filePath);
    stream.on("data", (chunk) => hash.update(chunk));
    stream.on("error", reject);
    stream.on("end", () => resolve(hash.digest("hex")));
  });
}

async function fetchManifestBySig(
  gateway: string,
  sig: string,
  signal?: AbortSignal,
): Promise<Record<string, unknown> | null> {
  const dataRes = await fetch(`${gateway}/data/${encodeURIComponent(sig)}`, { signal });
  if (dataRes.ok) {
    const json = (await dataRes.json()) as { data?: unknown };
    if (typeof json.data === "string") {
      const decoded = Buffer.from(json.data, "base64").toString("utf8");
      const parsed = JSON.parse(decoded) as unknown;
      if (parsed && typeof parsed === "object") {
        return parsed as Record<string, unknown>;
      }
    }
  }
  const viewRes = await fetch(`${gateway}/view/${encodeURIComponent(sig)}`, { signal });
  if (viewRes.ok) {
    const parsed = (await viewRes.json()) as unknown;
    if (parsed && typeof parsed === "object") {
      return parsed as Record<string, unknown>;
    }
  }
  return null;
}

export async function resolveSolanaModelFromInfoHash(options: {
  readonly infoHash: string;
  readonly gatewayUrl?: string;
  readonly fallbackGatewayUrl?: string;
  readonly boardPda?: string;
  readonly signal?: AbortSignal;
}): Promise<ResolvedManifestModel> {
  const targetHash = options.infoHash.trim().toLowerCase();
  const boardPda = options.boardPda ?? DEFAULT_BOARD_PDA;
  const gateways = buildGatewayList(options.gatewayUrl, options.fallbackGatewayUrl);

  let lastError: unknown = null;
  for (const gateway of gateways) {
    try {
      const indexRes = await fetch(
        `${gateway}/table/${encodeURIComponent(boardPda)}/index`,
        { signal: options.signal },
      );
      if (!indexRes.ok) {
        lastError = new Error(`Gateway ${gateway} returned HTTP ${indexRes.status} for board index.`);
        continue;
      }
      const indexJson = (await indexRes.json()) as { signatures?: unknown };
      const signatures = Array.isArray(indexJson.signatures)
        ? indexJson.signatures.filter((s): s is string => typeof s === "string")
        : [];

      for (const sig of signatures) {
        const manifest = await fetchManifestBySig(gateway, sig, options.signal);
        if (!manifest) continue;
        const name = typeof manifest.name === "string" ? manifest.name : "";
        const sha256 = typeof manifest.sha256 === "string" ? manifest.sha256.toLowerCase() : "";
        const torrent =
          manifest.torrent && typeof manifest.torrent === "object"
            ? (manifest.torrent as Record<string, unknown>)
            : null;
        const manifestInfoHash =
          typeof torrent?.info_hash === "string"
            ? torrent.info_hash.toLowerCase()
            : sha256.slice(0, 40);

        if (manifestInfoHash === targetHash && name.toLowerCase().endsWith(".gguf")) {
          const sourceSig =
            typeof manifest.sourceSig === "string" && manifest.sourceSig.trim()
              ? manifest.sourceSig.trim()
              : sig;
          const bytes = typeof manifest.bytes === "number" ? manifest.bytes : 0;
          return {
            sourceSig,
            manifestSig: sig,
            name,
            sha256,
            bytes,
            gatewayUsed: gateway,
          };
        }
      }
    } catch (error) {
      lastError = error;
    }
  }

  throw new Error(
    `Could not locate Forever Magnet GGUF manifest for infoHash ${targetHash}. ${lastError instanceof Error ? lastError.message : ""}`.trim(),
  );
}

async function downloadFromSingleGateway(params: {
  readonly gateway: string;
  readonly sourceSig: string;
  readonly destPath: string;
  readonly expectedSha256?: string;
  readonly chunkBytes: number;
  readonly signal?: AbortSignal;
}): Promise<VerifiedDownloadResult> {
  const encodedSig = encodeURIComponent(params.sourceSig);
  const candidateUrls = [
    `${params.gateway}/media/${encodedSig}`,
    `${params.gateway}/view/${encodedSig}`,
  ];

  // 1. Probe first 4 bytes via HTTP 206 Range request to verify GGUF magic header.
  let url = candidateUrls[0];
  let probeRes: Response | null = null;
  for (let i = 0; i < candidateUrls.length; i += 1) {
    url = candidateUrls[i];
    const res = await fetch(url, {
      method: "GET",
      headers: { Range: "bytes=0-3" },
      signal: params.signal,
    });
    if (res.ok || res.status === 206) {
      probeRes = res;
      break;
    }
    if ((res.status === 404 || res.status === 405) && i < candidateUrls.length - 1) {
      await res.body?.cancel().catch(() => {});
      continue;
    }
    throw new Error(`Gateway ${params.gateway} returned HTTP ${res.status} for ${params.sourceSig}.`);
  }
  if (!probeRes) {
    throw new Error(`Gateway ${params.gateway} returned no valid payload for ${params.sourceSig}.`);
  }

  const rangeSupported = probeRes.status === 206;
  const probeBytes = new Uint8Array(await probeRes.arrayBuffer());
  if (!isGgufMagic(probeBytes)) {
    throw new Error(
      `Payload at ${params.sourceSig} is not a valid GGUF binary (missing GGUF magic header).`,
    );
  }

  const totalBytes = parseContentRangeTotal(probeRes.headers.get("content-range"));
  const tempPath = `${params.destPath}.${crypto.randomBytes(6).toString("hex")}.part`;
  fs.mkdirSync(path.dirname(params.destPath), { recursive: true });

  const hash = crypto.createHash("sha256");
  const out = fs.createWriteStream(tempPath);
  let written = 0;
  let rangeRequestsUsed = rangeSupported ? 1 : 0;

  try {
    if (rangeSupported && totalBytes && totalBytes > 0) {
      let offset = 0;
      while (offset < totalBytes) {
        const end = Math.min(offset + params.chunkBytes - 1, totalBytes - 1);
        const chunkRes = await fetch(url, {
          method: "GET",
          headers: { Range: `bytes=${offset}-${end}` },
          signal: params.signal,
        });
        if (chunkRes.status !== 206 && chunkRes.status !== 200) {
          throw new Error(
            `Range request bytes=${offset}-${end} failed with HTTP ${chunkRes.status}.`,
          );
        }
        rangeRequestsUsed += 1;
        const chunkBuf = Buffer.from(await chunkRes.arrayBuffer());
        if (chunkBuf.byteLength === 0) {
          throw new Error("Received empty range chunk before end of GGUF file.");
        }
        hash.update(chunkBuf);
        await new Promise<void>((resolve, reject) => {
          out.write(chunkBuf, (err) => (err ? reject(err) : resolve()));
        });
        written += chunkBuf.byteLength;
        offset += chunkBuf.byteLength;
      }
    } else {
      // Single-stream fallback when gateway does not advertise total size via Content-Range.
      const fullRes = await fetch(url, { method: "GET", signal: params.signal });
      if (!fullRes.ok) {
        throw new Error(`Full stream download failed with HTTP ${fullRes.status}.`);
      }
      if (!fullRes.body) {
        const buf = Buffer.from(await fullRes.arrayBuffer());
        hash.update(buf);
        await new Promise<void>((resolve, reject) => {
          out.write(buf, (err) => (err ? reject(err) : resolve()));
        });
        written += buf.byteLength;
      } else {
        const reader = fullRes.body.getReader();
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          if (value && value.byteLength > 0) {
            const buf = Buffer.from(value);
            hash.update(buf);
            await new Promise<void>((resolve, reject) => {
              out.write(buf, (err) => (err ? reject(err) : resolve()));
            });
            written += buf.byteLength;
          }
        }
      }
    }

    await new Promise<void>((resolve, reject) => {
      out.end((err?: Error | null) => (err ? reject(err) : resolve()));
    });

    const actualSha256 = hash.digest("hex");
    if (params.expectedSha256) {
      const expected = params.expectedSha256.trim().toLowerCase();
      if (!SHA256_RE.test(expected)) {
        throw new Error(`Invalid expectedSha256 format: "${params.expectedSha256}".`);
      }
      if (actualSha256 !== expected) {
        fs.rmSync(tempPath, { force: true });
        throw new Sha256MismatchError(expected, actualSha256);
      }
    }

    fs.renameSync(tempPath, params.destPath);
    return {
      filePath: params.destPath,
      sha256: actualSha256,
      bytes: written,
      fromCache: false,
      gatewayUsed: params.gateway,
      sourceSig: params.sourceSig,
      rangeRequestsUsed,
    };
  } catch (error) {
    out.destroy();
    fs.rmSync(tempPath, { force: true });
    throw error;
  }
}

export async function downloadVerifiedSolanaModel(
  options: DownloadSolanaModelOptions,
): Promise<VerifiedDownloadResult> {
  let sourceSig = options.modelSig?.trim() || "";
  let expectedSha256 = options.expectedSha256?.trim().toLowerCase() || "";
  let resolvedName = options.fileName?.trim() || "";

  if (!sourceSig && options.infoHash) {
    const resolved = await resolveSolanaModelFromInfoHash({
      infoHash: options.infoHash,
      gatewayUrl: options.gatewayUrl,
      fallbackGatewayUrl: options.fallbackGatewayUrl,
      boardPda: options.boardPda,
      signal: options.signal,
    });
    sourceSig = resolved.sourceSig;
    if (!expectedSha256 && resolved.sha256) {
      expectedSha256 = resolved.sha256;
    }
    if (!resolvedName) {
      resolvedName = resolved.name;
    }
  }

  if (!sourceSig) {
    throw new Error("Provide either modelSig (SOLANA_MODEL_SIG) or infoHash (SOLANA_MODEL_INFOHASH).");
  }

  const cacheDir =
    options.cacheDir || path.join(os.homedir(), ".cache", "solana-weights");
  const safeFile =
    resolvedName && /^[A-Za-z0-9._-]+\.gguf$/i.test(resolvedName)
      ? resolvedName
      : `${sourceSig.slice(0, 24)}.gguf`;
  const destPath = path.join(cacheDir, safeFile);

  if (fs.existsSync(destPath)) {
    const cachedSha = await hashFileSha256(destPath);
    const stat = fs.statSync(destPath);
    if (!expectedSha256 || cachedSha === expectedSha256) {
      return {
        filePath: destPath,
        sha256: cachedSha,
        bytes: stat.size,
        fromCache: true,
        gatewayUsed: "local-cache",
        sourceSig,
        rangeRequestsUsed: 0,
      };
    }
    // Cached copy failed verification; remove and re-download cleanly.
    fs.rmSync(destPath, { force: true });
  }

  const gateways = buildGatewayList(options.gatewayUrl, options.fallbackGatewayUrl);
  const chunkBytes = options.chunkBytes ?? DEFAULT_CHUNK_BYTES;
  let lastError: unknown = null;

  for (const gateway of gateways) {
    try {
      return await downloadFromSingleGateway({
        gateway,
        sourceSig,
        destPath,
        expectedSha256: expectedSha256 || undefined,
        chunkBytes,
        signal: options.signal,
      });
    } catch (error) {
      // Fail-closed immediately on checksum mismatch or invalid GGUF magic.
      if (
        error instanceof Sha256MismatchError ||
        (error instanceof Error && error.message.includes("not a valid GGUF binary"))
      ) {
        throw error;
      }
      lastError = error;
    }
  }

  throw lastError instanceof Error
    ? lastError
    : new Error(`Failed to download verified GGUF ${sourceSig} from all configured IQ gateways.`);
}

import {
  BOARD_PDA,
  DEFAULT_GATEWAY,
  FALLBACK_GATEWAY,
  FOREVER_MAGNET_URL,
  MOBILE_SAFE_MAX_BYTES,
  VERIFIED_MODELS,
} from "./config.ts";
export { getHttpStatusFromError, pickCandidateError } from "./candidate-error.ts";
import type { ModelEntry } from "./types.ts";

const SOLANA_SIG_RE = /^[1-9A-HJ-NP-Za-km-z]{64,96}$/;
const SHA256_HEX_RE = /^[a-f0-9]{64}$/i;
const INFOHASH_HEX_RE = /^[a-f0-9]{40}$/i;
const SAFE_LOCAL_NAME_RE = /^[A-Za-z0-9._-]+\.gguf$/i;
const UNSUPPORTED_BINARY_MEDIA_HOSTS = new Set(["gateway.iqlabs.dev"]);
const MAX_MANIFEST_JSON_BYTES = 2 * 1024 * 1024;

export function isValidSignature(value: unknown): value is string {
  return typeof value === "string" && SOLANA_SIG_RE.test(value.trim());
}

export function isValidSha256(value: unknown): value is string {
  return typeof value === "string" && SHA256_HEX_RE.test(value.trim());
}

export function isValidInfoHash(value: unknown): value is string {
  return typeof value === "string" && INFOHASH_HEX_RE.test(value.trim());
}

export function normalizeBaseUrl(url: string): string {
  return url.trim().replace(/\/+$/, "");
}

export function supportsBinaryMediaGateway(gatewayUrl: string): boolean {
  const normalized = normalizeBaseUrl(gatewayUrl);
  if (!normalized) return false;
  try {
    const parsed = new URL(normalized);
    return !UNSUPPORTED_BINARY_MEDIA_HOSTS.has(parsed.hostname.toLowerCase());
  } catch {
    return !/(^|\/\/)gateway\.iqlabs\.dev(\/|:|$)/i.test(normalized);
  }
}

export function getDeviceCompatibility(bytes: number): "phone-desktop" | "desktop-recommended" {
  if (bytes > 0 && bytes <= MOBILE_SAFE_MAX_BYTES) {
    return "phone-desktop";
  }
  return "desktop-recommended";
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "Unknown size";
  if (bytes < 1024) {
    return `${Math.round(bytes)} B`;
  }
  if (bytes < 1024 * 1024) {
    const kib = bytes / 1024;
    return `${Number.isInteger(kib) ? kib : kib.toFixed(1)} KiB`;
  }
  const mib = bytes / (1024 * 1024);
  if (mib >= 1024) {
    return `${(mib / 1024).toFixed(2)} GiB`;
  }
  return `${mib.toFixed(1)} MiB`;
}

export function getModelShortName(model: ModelEntry): string {
  if (model.shortName) return model.shortName;
  return model.displayName.replace(/\s*\([^)]*\)\s*$/, "").trim() || model.displayName;
}

export function isLoopbackHost(hostname: string): boolean {
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "[::1]";
}

export function resolveModelUrl(
  model: ModelEntry,
  gateway = DEFAULT_GATEWAY,
  preferLocal = false,
): string | null {
  const cleanGateway = normalizeBaseUrl(gateway);
  if (preferLocal && model.localPath) {
    return model.localPath;
  }
  if (model.sourceSig && isValidSignature(model.sourceSig)) {
    return `${cleanGateway}/media/${encodeURIComponent(model.sourceSig.trim())}`;
  }
  if (model.localPath) {
    return model.localPath;
  }
  return null;
}

export function getForeverMagnetLink(model: ModelEntry): string {
  const base = normalizeBaseUrl(FOREVER_MAGNET_URL);
  if (model.manifestSig && isValidSignature(model.manifestSig)) {
    return `${base}/?id=${encodeURIComponent(model.manifestSig.trim())}`;
  }
  if (model.sourceSig && isValidSignature(model.sourceSig)) {
    return `${base}/?id=${encodeURIComponent(model.sourceSig.trim())}`;
  }
  if (model.infoHash && isValidInfoHash(model.infoHash)) {
    return `${base}/?id=${encodeURIComponent(model.infoHash.trim().toLowerCase())}`;
  }
  return `${base}/`;
}

export function inferQuantization(name: string): string {
  const match = /(IQ[1-4]_[A-Z0-9]+|Q[2-8]_[A-Z0-9_]+|F16|BF16|F32)/i.exec(name);
  return match ? match[1].toUpperCase() : "GGUF";
}

export function inferModelFamily(name: string): string {
  const stem = name.replace(/\.gguf$/i, "");
  const parts = stem.split(/[-_]+/).filter(Boolean);
  return parts.slice(0, 2).join(" ") || "On-Chain GGUF";
}

function decodeBase64Utf8(encoded: string): string {
  if (typeof Buffer !== "undefined") {
    return Buffer.from(encoded, "base64").toString("utf8");
  }
  const binary = atob(encoded);
  const bytes = Uint8Array.from(binary, (ch) => ch.charCodeAt(0));
  return new TextDecoder("utf-8", { fatal: true }).decode(bytes);
}

export function parseForeverMagnetGgufManifest(
  manifestSig: string,
  raw: unknown,
): ModelEntry | null {
  if (!raw || typeof raw !== "object") return null;
  const record = raw as {
    readonly version?: unknown;
    readonly name?: unknown;
    readonly bytes?: unknown;
    readonly sha256?: unknown;
    readonly sourceSig?: unknown;
    readonly summary?: unknown;
    readonly torrent?: {
      readonly info_hash?: unknown;
    };
  };
  if (typeof record.name !== "string" || !record.name.toLowerCase().endsWith(".gguf")) {
    return null;
  }
  const bytes =
    typeof record.bytes === "number" && Number.isSafeInteger(record.bytes) && record.bytes > 0
      ? record.bytes
      : 0;
  const sha256 = isValidSha256(record.sha256) ? record.sha256.toLowerCase() : "";
  const sourceSig = isValidSignature(record.sourceSig) ? record.sourceSig.trim() : manifestSig;
  const infoHash =
    record.torrent && typeof record.torrent.info_hash === "string"
      ? record.torrent.info_hash.toLowerCase()
      : sha256
        ? sha256.slice(0, 40)
        : undefined;

  const curated = sha256
    ? VERIFIED_MODELS.find((item) => item.sha256.toLowerCase() === sha256)
    : undefined;

  return {
    id: curated?.id ?? `chain-${manifestSig.slice(0, 12)}`,
    name: record.name,
    displayName: curated?.displayName ?? record.name.replace(/\.gguf$/i, ""),
    shortName: curated?.shortName ?? record.name.replace(/\.gguf$/i, ""),
    family: curated?.family ?? inferModelFamily(record.name),
    quantization: curated?.quantization ?? inferQuantization(record.name),
    bytes: bytes || curated?.bytes || 0,
    sha256,
    verified: Boolean(curated),
    origin: curated ? "verified" : "community",
    summary:
      typeof record.summary === "string" && record.summary.trim()
        ? record.summary.trim()
        : curated?.summary ?? "Permissionless GGUF archive discovered on the Forever Magnet board.",
    sourceSig,
    manifestSig,
    infoHash,
    localPath: curated?.localPath,
  };
}

function tryParseJsonString(value: unknown): unknown | null {
  if (typeof value !== "string") return null;
  const trimmed = value.trim();
  if (!trimmed) return null;
  if (trimmed.startsWith("{")) {
    try {
      return JSON.parse(trimmed);
    } catch {
      return null;
    }
  }
  try {
    const decoded = decodeBase64Utf8(trimmed);
    if (decoded.trim().startsWith("{")) {
      return JSON.parse(decoded);
    }
  } catch {
    return null;
  }
  return null;
}

export function extractBoardRows(payload: unknown): {
  models: ModelEntry[];
  pendingSignatures: string[];
  totalCount: number;
} | null {
  let rows: unknown[] | null = null;
  if (Array.isArray(payload)) {
    rows = payload;
  } else if (payload && typeof payload === "object") {
    const obj = payload as { rows?: unknown; items?: unknown; data?: unknown };
    if (Array.isArray(obj.rows)) rows = obj.rows;
    else if (Array.isArray(obj.items)) rows = obj.items;
    else if (Array.isArray(obj.data)) rows = obj.data;
  }
  if (!rows) return null;

  const models: ModelEntry[] = [];
  const pendingSignatures: string[] = [];

  for (const row of rows) {
    if (typeof row === "string") {
      if (isValidSignature(row)) {
        pendingSignatures.push(row.trim());
      }
      continue;
    }
    if (!row || typeof row !== "object") continue;
    const rec = row as Record<string, unknown>;
    const rowSig =
      (isValidSignature(rec.__txSignature) && rec.__txSignature.trim()) ||
      (isValidSignature(rec.signature) && rec.signature.trim()) ||
      (isValidSignature(rec.sig) && rec.sig.trim()) ||
      (isValidSignature(rec.txid) && rec.txid.trim()) ||
      (isValidSignature(rec.manifestSig) && rec.manifestSig.trim()) ||
      (isValidSignature(rec.sourceSig) && rec.sourceSig.trim()) ||
      "";

    const candidatePayload =
      (typeof rec.name === "string" ? rec : null) ??
      (rec.json && typeof rec.json === "object" ? rec.json : null) ??
      (rec.payload && typeof rec.payload === "object" ? rec.payload : null) ??
      (rec.value && typeof rec.value === "object" ? rec.value : null) ??
      tryParseJsonString(rec.body) ??
      tryParseJsonString(rec.data) ??
      tryParseJsonString(rec.payload) ??
      tryParseJsonString(rec.value) ??
      tryParseJsonString(rec.content);

    if (candidatePayload && rowSig) {
      const parsed = parseForeverMagnetGgufManifest(rowSig, candidatePayload);
      if (parsed) {
        models.push(parsed);
        continue;
      }
      if (
        typeof candidatePayload === "object" &&
        typeof (candidatePayload as { readonly name?: unknown }).name === "string"
      ) {
        // Strictly exclude decoded non-.gguf manifests (e.g. .onnx, .mp4, .iso) without re-fetching.
        continue;
      }
    }

    if (rowSig) {
      pendingSignatures.push(rowSig);
    }
  }

  return {
    models,
    pendingSignatures,
    totalCount: rows.length,
  };
}

async function fetchJsonWithTimeout(
  url: string,
  timeoutMs: number,
  signal?: AbortSignal,
  maxBytes?: number,
): Promise<unknown | null> {
  const timeout = AbortSignal.timeout(timeoutMs);
  const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
  const response = await fetch(url, {
    credentials: "omit",
    signal: combined,
  });
  if (!response.ok) return null;
  if (maxBytes && maxBytes > 0) {
    const contentLength = Number(response.headers.get("content-length") || 0);
    if (Number.isFinite(contentLength) && contentLength > maxBytes) {
      await response.body?.cancel().catch(() => {});
      return null;
    }
  }
  return response.json();
}

async function fetchBoardSource(
  gateways: readonly string[],
  boardPda: string,
  signal?: AbortSignal,
): Promise<{
  gateway: string;
  models: ModelEntry[];
  signatures: string[];
  totalCount: number;
} | null> {
  for (const rawGateway of gateways) {
    const gateway = normalizeBaseUrl(rawGateway);

    // Primary endpoint: /table/<boardPda>/rows
    try {
      const rowsPayload = await fetchJsonWithTimeout(
        `${gateway}/table/${encodeURIComponent(boardPda)}/rows`,
        4_500,
        signal,
      );
      const extracted = extractBoardRows(rowsPayload);
      if (extracted) {
        return {
          gateway,
          models: extracted.models,
          signatures: extracted.pendingSignatures,
          totalCount: extracted.totalCount,
        };
      }
    } catch {
      if (signal?.aborted) throw signal.reason;
    }

    // Fallback endpoint: /table/<boardPda>/index
    try {
      const indexPayload = await fetchJsonWithTimeout(
        `${gateway}/table/${encodeURIComponent(boardPda)}/index`,
        4_500,
        signal,
      );
      if (
        indexPayload &&
        typeof indexPayload === "object" &&
        Array.isArray((indexPayload as { signatures?: unknown }).signatures)
      ) {
        const signatures = (indexPayload as { signatures: unknown[] }).signatures.filter(
          isValidSignature,
        );
        return {
          gateway,
          models: [],
          signatures,
          totalCount: signatures.length,
        };
      }
    } catch {
      if (signal?.aborted) throw signal.reason;
    }
  }
  return null;
}

export async function fetchManifestPayload(
  gateway: string,
  signature: string,
  signal?: AbortSignal,
): Promise<unknown | null> {
  const cleanGateway = normalizeBaseUrl(gateway);
  if (!cleanGateway) return null;
  try {
    const dataObj = await fetchJsonWithTimeout(
      `${cleanGateway}/data/${encodeURIComponent(signature)}`,
      4_000,
      signal,
      MAX_MANIFEST_JSON_BYTES,
    );
    if (
      dataObj &&
      typeof dataObj === "object" &&
      typeof (dataObj as { data?: unknown }).data === "string"
    ) {
      const text = decodeBase64Utf8((dataObj as { data: string }).data);
      return JSON.parse(text);
    }
  } catch {
    if (signal?.aborted) throw signal.reason;
  }

  try {
    const direct = await fetchJsonWithTimeout(
      `${cleanGateway}/view/${encodeURIComponent(signature)}`,
      4_000,
      signal,
      MAX_MANIFEST_JSON_BYTES,
    );
    return direct;
  } catch {
    if (signal?.aborted) throw signal.reason;
    return null;
  }
}

export async function resolveDirectManifestModel(
  model: ModelEntry,
  gateways: readonly string[],
  signal?: AbortSignal,
): Promise<ModelEntry | null> {
  if (model.origin !== "direct") return null;
  const sig = (model.manifestSig || model.sourceSig || "").trim();
  if (!isValidSignature(sig)) return null;

  const uniqueGateways: string[] = [];
  for (const raw of gateways) {
    const clean = normalizeBaseUrl(raw);
    if (clean && !uniqueGateways.includes(clean)) {
      uniqueGateways.push(clean);
    }
  }

  for (const gateway of uniqueGateways) {
    const payload = await fetchManifestPayload(gateway, sig, signal);
    const parsed = parseForeverMagnetGgufManifest(sig, payload);
    if (parsed && parsed.sourceSig && parsed.sourceSig !== sig) {
      return parsed;
    }
  }
  return null;
}

export async function syncForeverMagnetBoard(options?: {
  gateways?: readonly string[];
  boardPda?: string;
  limit?: number;
  signal?: AbortSignal;
}): Promise<{
  readonly models: readonly ModelEntry[];
  readonly gatewayUsed: string;
  readonly totalSignatures: number;
  readonly error?: string;
}> {
  const gateways = options?.gateways ?? [DEFAULT_GATEWAY, FALLBACK_GATEWAY];
  const boardPda = options?.boardPda ?? BOARD_PDA;
  const limit = options?.limit ?? 30;
  const signal = options?.signal;

  const boardResult = await fetchBoardSource(gateways, boardPda, signal);
  if (!boardResult) {
    return {
      models: [],
      gatewayUsed: gateways[0] ?? DEFAULT_GATEWAY,
      totalSignatures: 0,
      error: "Board sync offline. Verified catalog ready.",
    };
  }

  const discovered: ModelEntry[] = [...boardResult.models];
  const seenSigs = new Set<string>(
    discovered.map((m) => m.manifestSig).filter((s): s is string => Boolean(s)),
  );
  const targets = boardResult.signatures.slice(0, limit);

  await Promise.all(
    targets.map(async (sig) => {
      if (seenSigs.has(sig)) return;
      seenSigs.add(sig);
      const manifest = await fetchManifestPayload(boardResult.gateway, sig, signal);
      const parsed = parseForeverMagnetGgufManifest(sig, manifest);
      if (parsed) {
        discovered.push(parsed);
      }
    }),
  );

  return {
    models: discovered,
    gatewayUsed: boardResult.gateway,
    totalSignatures: boardResult.totalCount,
  };
}

export function mergeCatalogWithBoard(
  curated: readonly ModelEntry[],
  boardModels: readonly ModelEntry[],
): { verified: readonly ModelEntry[]; community: readonly ModelEntry[] } {
  const byHash = new Map<string, ModelEntry>();
  for (const item of boardModels) {
    if (item.sha256) {
      const key = item.sha256.toLowerCase();
      if (!byHash.has(key)) {
        byHash.set(key, item);
      }
    }
  }

  const verified = curated.map((entry) => {
    const match = entry.sha256 ? byHash.get(entry.sha256.toLowerCase()) : undefined;
    if (!match) return entry;
    return {
      ...entry,
      sourceSig: match.sourceSig ?? entry.sourceSig,
      manifestSig: match.manifestSig ?? entry.manifestSig,
      infoHash: match.infoHash ?? entry.infoHash,
    };
  });

  const curatedHashes = new Set(curated.map((item) => item.sha256.toLowerCase()).filter(Boolean));
  const community = boardModels.filter(
    (item) => !item.sha256 || !curatedHashes.has(item.sha256.toLowerCase()),
  );

  return { verified, community };
}

export function createDirectSigModel(signature: string): ModelEntry {
  const clean = signature.trim();
  return {
    id: `direct-${clean.slice(0, 12)}`,
    name: `${clean.slice(0, 10)}.gguf`,
    displayName: `On-Chain (${clean.slice(0, 8)}...${clean.slice(-6)})`,
    shortName: `Sig ${clean.slice(0, 6)}...`,
    family: "Direct Solana Signature",
    quantization: "GGUF",
    bytes: 0,
    sha256: "",
    verified: false,
    origin: "direct",
    summary: "Loaded directly from Solana transaction signature.",
    sourceSig: clean,
    manifestSig: clean,
  };
}

export function parseDeepLinkModel(
  search: string,
  curated: readonly ModelEntry[],
): ModelEntry | null {
  const params = new URLSearchParams(search);
  const sig = params.get("sig")?.trim();
  if (sig && isValidSignature(sig)) {
    const matched = curated.find(
      (item) => item.manifestSig?.trim() === sig || item.sourceSig?.trim() === sig,
    );
    if (matched) return matched;
    return createDirectSigModel(sig);
  }

  const localName = params.get("local")?.trim();
  if (localName && !localName.includes("..") && SAFE_LOCAL_NAME_RE.test(localName)) {
    const matched = curated.find((item) => item.name.toLowerCase() === localName.toLowerCase());
    if (matched) return matched;
    return {
      id: `local-${localName}`,
      name: localName,
      displayName: localName.replace(/\.gguf$/i, ""),
      shortName: localName.replace(/\.gguf$/i, ""),
      family: "Local Preview GGUF",
      quantization: inferQuantization(localName),
      bytes: 0,
      sha256: "",
      verified: false,
      origin: "direct",
      summary: "Loaded via ?local= preview parameter.",
      localPath: `./local-models/${encodeURIComponent(localName)}`,
    };
  }

  return null;
}

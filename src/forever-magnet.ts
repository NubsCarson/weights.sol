import {
  BOARD_PDA,
  DEFAULT_GATEWAY,
  FALLBACK_GATEWAY,
  FOREVER_MAGNET_URL,
  MOBILE_SAFE_MAX_BYTES,
  VERIFIED_MODELS,
} from "./config.ts";
import type { BoardSyncResult, DeviceCompatibility, ModelEntry } from "./types.ts";

const SOLANA_SIG_RE = /^[1-9A-HJ-NP-Za-km-z]{64,96}$/;
const SHA256_HEX_RE = /^[a-f0-9]{64}$/i;
const SAFE_LOCAL_NAME_RE = /^[A-Za-z0-9._-]+\.gguf$/i;

export function isValidSignature(value: unknown): value is string {
  return typeof value === "string" && SOLANA_SIG_RE.test(value.trim());
}

export function isValidSha256(value: unknown): value is string {
  return typeof value === "string" && SHA256_HEX_RE.test(value.trim());
}

export function getDeviceCompatibility(bytes: number): DeviceCompatibility {
  if (bytes > 0 && bytes <= MOBILE_SAFE_MAX_BYTES) {
    return "phone-desktop";
  }
  return "desktop-recommended";
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "Unknown size";
  const mib = bytes / (1024 * 1024);
  if (mib >= 1024) {
    return `${(mib / 1024).toFixed(2)} GiB`;
  }
  return `${mib.toFixed(1)} MiB`;
}

export function isLoopbackHost(hostname: string): boolean {
  return hostname === "localhost" || hostname === "127.0.0.1" || hostname === "[::1]";
}

export function resolveModelUrl(
  model: ModelEntry,
  gateway = DEFAULT_GATEWAY,
  preferLocal = false,
): string | null {
  const cleanGateway = gateway.replace(/\/+$/, "");
  if (preferLocal && model.localPath) {
    return model.localPath;
  }
  if (model.sourceSig && isValidSignature(model.sourceSig)) {
    return `${cleanGateway}/view/${encodeURIComponent(model.sourceSig)}`;
  }
  if (model.localPath) {
    return model.localPath;
  }
  return null;
}

export function getForeverMagnetLink(model: ModelEntry): string {
  const base = FOREVER_MAGNET_URL.replace(/\/+$/, "");
  if (model.manifestSig && isValidSignature(model.manifestSig)) {
    return `${base}/?archive=${encodeURIComponent(model.manifestSig)}`;
  }
  if (model.sourceSig && isValidSignature(model.sourceSig)) {
    return `${base}/?archive=${encodeURIComponent(model.sourceSig)}`;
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

interface RawManifestCandidate {
  readonly version?: unknown;
  readonly name?: unknown;
  readonly bytes?: unknown;
  readonly sha256?: unknown;
  readonly sourceSig?: unknown;
  readonly summary?: unknown;
  readonly torrent?: {
    readonly info_hash?: unknown;
  };
}

export function parseForeverMagnetGgufManifest(
  manifestSig: string,
  raw: unknown,
): ModelEntry | null {
  if (!raw || typeof raw !== "object") return null;
  const record = raw as RawManifestCandidate;
  if (typeof record.name !== "string" || !record.name.toLowerCase().endsWith(".gguf")) {
    return null;
  }
  const bytes = typeof record.bytes === "number" && Number.isSafeInteger(record.bytes) && record.bytes > 0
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

async function fetchJsonWithTimeout(
  url: string,
  timeoutMs: number,
  signal?: AbortSignal,
): Promise<unknown | null> {
  const timeout = AbortSignal.timeout(timeoutMs);
  const combined = signal ? AbortSignal.any([signal, timeout]) : timeout;
  const response = await fetch(url, {
    credentials: "omit",
    signal: combined,
  });
  if (!response.ok) return null;
  return response.json();
}

async function fetchBoardIndex(
  gateways: readonly string[],
  boardPda: string,
  signal?: AbortSignal,
): Promise<{ gateway: string; signatures: string[] } | null> {
  for (const rawGateway of gateways) {
    const gateway = rawGateway.replace(/\/+$/, "");
    try {
      const payload = await fetchJsonWithTimeout(
        `${gateway}/table/${encodeURIComponent(boardPda)}/index`,
        5_000,
        signal,
      );
      if (
        payload &&
        typeof payload === "object" &&
        Array.isArray((payload as { signatures?: unknown }).signatures)
      ) {
        const signatures = ((payload as { signatures: unknown[] }).signatures).filter(isValidSignature);
        return { gateway, signatures };
      }
    } catch {
      if (signal?.aborted) throw signal.reason;
    }
  }
  return null;
}

async function fetchManifestPayload(
  gateway: string,
  signature: string,
  signal?: AbortSignal,
): Promise<unknown | null> {
  try {
    const dataObj = await fetchJsonWithTimeout(
      `${gateway}/data/${encodeURIComponent(signature)}`,
      4_500,
      signal,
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
      `${gateway}/view/${encodeURIComponent(signature)}`,
      4_500,
      signal,
    );
    return direct;
  } catch {
    if (signal?.aborted) throw signal.reason;
    return null;
  }
}

export async function syncForeverMagnetBoard(options?: {
  gateways?: readonly string[];
  boardPda?: string;
  limit?: number;
  signal?: AbortSignal;
}): Promise<BoardSyncResult> {
  const gateways = options?.gateways ?? [DEFAULT_GATEWAY, FALLBACK_GATEWAY];
  const boardPda = options?.boardPda ?? BOARD_PDA;
  const limit = options?.limit ?? 30;
  const signal = options?.signal;

  const indexResult = await fetchBoardIndex(gateways, boardPda, signal);
  if (!indexResult) {
    return {
      models: [],
      gatewayUsed: gateways[0] ?? DEFAULT_GATEWAY,
      totalSignatures: 0,
      error: "Could not reach IQ gateway board index. Showing verified catalog.",
    };
  }

  const targets = indexResult.signatures.slice(0, limit);
  const discovered: ModelEntry[] = [];
  const seenSigs = new Set<string>();

  await Promise.all(
    targets.map(async (sig) => {
      if (seenSigs.has(sig)) return;
      seenSigs.add(sig);
      const manifest = await fetchManifestPayload(indexResult.gateway, sig, signal);
      const parsed = parseForeverMagnetGgufManifest(sig, manifest);
      if (parsed) {
        discovered.push(parsed);
      }
    }),
  );

  return {
    models: discovered,
    gatewayUsed: indexResult.gateway,
    totalSignatures: indexResult.signatures.length,
  };
}

export function mergeCatalogWithBoard(
  curated: readonly ModelEntry[],
  boardModels: readonly ModelEntry[],
): { verified: readonly ModelEntry[]; community: readonly ModelEntry[] } {
  const byHash = new Map<string, ModelEntry>();
  for (const item of boardModels) {
    if (item.sha256) {
      byHash.set(item.sha256.toLowerCase(), item);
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

export function parseDeepLinkModel(
  search: string,
  curated: readonly ModelEntry[],
): ModelEntry | null {
  const params = new URLSearchParams(search);
  const sig = params.get("sig")?.trim();
  if (sig && isValidSignature(sig)) {
    return {
      id: `direct-${sig.slice(0, 12)}`,
      name: `${sig.slice(0, 10)}.gguf`,
      displayName: `On-Chain Model (${sig.slice(0, 8)}...${sig.slice(-6)})`,
      family: "Direct Solana Signature",
      quantization: "GGUF",
      bytes: 0,
      sha256: "",
      verified: false,
      origin: "direct",
      summary: "Deep-linked directly via ?sig= query parameter from Forever Magnet or IQ Gateway.",
      sourceSig: sig,
      manifestSig: sig,
    };
  }

  const localName = params.get("local")?.trim();
  if (localName && SAFE_LOCAL_NAME_RE.test(localName)) {
    const matched = curated.find((item) => item.name.toLowerCase() === localName.toLowerCase());
    if (matched) return matched;
    return {
      id: `local-${localName}`,
      name: localName,
      displayName: localName.replace(/\.gguf$/i, ""),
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

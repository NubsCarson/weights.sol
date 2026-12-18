// Lazy-loaded IQ Labs profile inscription engine (Model B burner + writer.writeRow).
// @solana/web3.js, @iqlabs-official/solana-sdk, and buffer are ONLY imported via
// dynamic import() inside loadSolanaDeps() after globalThis.Buffer is ensured,
// keeping initial Chat and Image Studio bundles at +0 KB.

import type { Connection, Keypair, PublicKey, Transaction } from "@solana/web3.js";
import { DEFAULT_GATEWAY } from "./config.ts";
import { DEFAULT_SOLANA_RPC, sanitizeHttpUrl } from "./settings.ts";
import { encodeBase58, formatSol, type SolanaWalletAdapter } from "./solana-wallets.ts";

export const IQ_PROGRAM_ID = "9KLLchQVJpGkw4jPuUmnvqESdR7mtNCYr3qS4iQLabs";
export const IQ_DB_ROOT_LABEL = "iq6900-codein-feed-v1";
export const IQ_FEED_TABLE_LABEL = "global-feed";
export const IQ_FEED_TABLE_PDA = "3p1BeC2h2YeR51n4yGp4shv21P6QQ6q6phev2JDN54gA";
export const APP_FEE_RECIPIENT = "USA8NNstrV9SpjqhGXpnPJNhEJsRF835LbFCZtbb5u7";
export const APP_FEE_LAMPORTS = 2_000_000;
export const WEIGHTS_TOKEN_MINT = "9vv3fTog9tHyUV14QyxoRf1zT8WaerH7pLfCbYj6pump";
export const WEIGHTS_TOKEN_PROGRAM_ID = "TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb";
export const ASSOCIATED_TOKEN_PROGRAM_ID = "ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL";
export const WEIGHTS_TOKEN_DECIMALS = 6;
export const WEIGHTS_TIER_HALF_TOKENS = 100_000;
export const WEIGHTS_TIER_FREE_TOKENS = 1_000_000;
export const WEIGHTS_TIER_HALF_RAW = BigInt(WEIGHTS_TIER_HALF_TOKENS) * 1_000_000n;
export const WEIGHTS_TIER_FREE_RAW = BigInt(WEIGHTS_TIER_FREE_TOKENS) * 1_000_000n;
export const IQ_BURNER_DERIVE_MESSAGE =
  "IQ6900 code-in burner v1. Sign to unlock your inscription wallet. This costs nothing and never leaves your browser.";
export const TPU_BLAST_URL = `${DEFAULT_GATEWAY}/tpu/blast`;
export const TPU_BLAST_BATCH_SIZE = 50;
export const TPU_BLAST_COALESCE_MS = 40;
export const TPU_BLAST_TIMEOUT_MS = 10_000;
export const TPU_BLAST_FALLBACK_CONCURRENCY = 4;
export const TPU_BLAST_SESSION_SPEED = {
  maxRps: 200,
  maxConcurrency: 5,
  maxConcurrencyUpload: 50,
} as const;
export const GATEWAY_NOTIFY_URLS = [
  `https://gateway.iqlabs.dev/table/${IQ_FEED_TABLE_PDA}/notify`,
  `${DEFAULT_GATEWAY}/table/${IQ_FEED_TABLE_PDA}/notify`,
] as const;

const V1_TX_VERSION_BYTE = 0x81;

const TX_FEE = 5_000;
const CHUNK_BYTES = 3_600;
const INLINE_MAX_BYTES = 3_000;
const LINKED_LIST_THRESHOLD = 10;
const SESSION_SPACE = 94;
const ACCOUNT_OVERHEAD = 128;
const CODE_ACCOUNT_SPACE = 4_215;
const USER_INVENTORY_SPACE = 4_213;
const USER_STATE_SPACE = 8 + 32 + 4 + 1000 + 4 + 90 + 8;
const INIT_RENT_BYTES =
  CODE_ACCOUNT_SPACE + USER_INVENTORY_SPACE + USER_STATE_SPACE + 3 * ACCOUNT_OVERHEAD;
const FALLBACK_LAMPORTS_PER_BYTE = 6_960;
const DEFAULT_RENT_MIN = ACCOUNT_OVERHEAD * FALLBACK_LAMPORTS_PER_BYTE;
const DEFAULT_SESSION_RENT = (SESSION_SPACE + ACCOUNT_OVERHEAD) * FALLBACK_LAMPORTS_PER_BYTE;
const DEFAULT_INIT_RENT = INIT_RENT_BYTES * FALLBACK_LAMPORTS_PER_BYTE;
const FUNDING_MARGIN = 10_000_000;
const RENT_RPC_TIMEOUT_MS = 6_000;
const RPC_RETRY_WAITS_MS = [500, 1500, 3000] as const;
const PLACEHOLDER_OWNER = "1".repeat(44);

export interface EncodedInscriptionImage {
  readonly dataUrl: string;
  readonly mime: "image/webp" | "image/png" | "audio/wav";
  readonly filename: string;
  readonly imageBytes: number;
  readonly quality: number | null;
  readonly rowByteLength: number;
  readonly chunks: number;
}

export type WeightsFeeDiscountPercent = 0 | 50 | 100;

export interface WeightsFeeDiscount {
  readonly checked: boolean;
  readonly rawBalance: bigint;
  readonly uiBalance: number;
  readonly discountPercent: WeightsFeeDiscountPercent;
}

export interface InscriptionCostEstimate {
  readonly chunks: number;
  readonly method: "inline" | "linked-list" | "session";
  readonly networkLamports: number;
  readonly protocolFeeLamports: number;
  readonly baseAppFeeLamports: number;
  readonly appFeeLamports: number;
  readonly feeDiscountPercent: WeightsFeeDiscountPercent;
  readonly sessionRentLamports: number;
  readonly initRentLamports: number;
  readonly estimatedSpentLamports: number;
  readonly cushionLamports: number;
  readonly totalFundingLamports: number;
}

export interface InscriptionQuote {
  readonly cost: InscriptionCostEstimate;
  readonly weightsDiscount: WeightsFeeDiscount;
  readonly burnerChecked: boolean;
  readonly isReturningUser: boolean | null;
  readonly burnerBalanceLamports: number;
  readonly topUpShortfallLamports: number;
}

export interface InscriptionLinks {
  readonly profileUrl: string;
  readonly boardUrl: string;
  readonly imageUrl: string;
  readonly nftUrl: string;
  readonly solscanUrl: string;
}

export interface InscribeProgressEvent {
  readonly stage:
    | "deriving"
    | "quoting"
    | "funding"
    | "writing"
    | "retrying"
    | "sweeping"
    | "notifying";
  readonly label: string;
  readonly percent: number;
  readonly chunksCompleted?: number;
  readonly totalChunks?: number;
}

type SolanaDeps = {
  readonly web3: typeof import("@solana/web3.js");
  readonly iqSdk: typeof import("@iqlabs-official/solana-sdk");
};

type RentBaseline = {
  readonly rentMin: number;
  readonly sessionRent: number;
  readonly initRent: number;
  readonly isLive: boolean;
};

let solanaDepsPromise: Promise<SolanaDeps> | null = null;
const burnerCache = new Map<string, Keypair>();
const rentCache = new Map<string, RentBaseline>();
const rentInflight = new Map<string, Promise<RentBaseline>>();

async function loadSolanaDeps(): Promise<SolanaDeps> {
  if (!solanaDepsPromise) {
    solanaDepsPromise = (async () => {
      if (typeof (globalThis as Record<string, unknown>).Buffer === "undefined") {
        const bufferMod = await import("buffer");
        const BufferImpl =
          bufferMod.Buffer ??
          (bufferMod as unknown as { default?: { Buffer?: typeof bufferMod.Buffer } }).default?.Buffer;
        if (BufferImpl) {
          (globalThis as Record<string, unknown>).Buffer = BufferImpl;
        }
      }
      const [web3, rawIqSdk] = await Promise.all([
        import("@solana/web3.js"),
        import("@iqlabs-official/solana-sdk"),
      ]);
      const iqSdk =
        rawIqSdk.writer && rawIqSdk.contract
          ? rawIqSdk
          : ((rawIqSdk as unknown as { default?: typeof rawIqSdk }).default ?? rawIqSdk);
      return { web3, iqSdk };
    })().catch((error) => {
      solanaDepsPromise = null;
      throw error;
    });
  }
  return solanaDepsPromise;
}

function bytesToBase64(bytes: Uint8Array): string {
  if (typeof btoa === "function") {
    let binary = "";
    const step = 0x8000;
    for (let i = 0; i < bytes.length; i += step) {
      binary += String.fromCharCode(...bytes.subarray(i, i + step));
    }
    return btoa(binary);
  }
  const BufferCtor = (globalThis as { Buffer?: { from(data: Uint8Array): { toString(enc: string): string } } }).Buffer;
  if (BufferCtor) {
    return BufferCtor.from(bytes).toString("base64");
  }
  throw new Error("Base64 encoding is not supported in this environment.");
}

export function countInscriptionChunks(byteLength: number): number {
  return Math.max(1, Math.ceil(Math.max(0, byteLength) / CHUNK_BYTES));
}

export function buildImageDataUrl(
  bytes: Uint8Array,
  mime: "image/webp" | "image/png",
  seed: number,
): string {
  const ext = mime === "image/webp" ? "webp" : "png";
  const filename = `weights-sdxs-${seed}.${ext}`;
  return `data:${mime};name=${filename};base64,${bytesToBase64(bytes)}`;
}

export function buildFeedImageRow(
  dataUrl: string,
  owner: string,
): {
  readonly row: { readonly kind: "image" | "audio"; readonly body: string; readonly who: string };
  readonly json: string;
  readonly byteLength: number;
} {
  const kind = dataUrl.startsWith("data:audio/") ? ("audio" as const) : ("image" as const);
  const row = { kind, body: dataUrl, who: owner };
  const json = JSON.stringify(row);
  const byteLength = new TextEncoder().encode(json).length;
  return { row, json, byteLength };
}

export function resolveWeightsFeeDiscount(rawBalance: bigint, checked = true): WeightsFeeDiscount {
  const safeRaw = rawBalance > 0n ? rawBalance : 0n;
  const discountPercent: WeightsFeeDiscountPercent =
    safeRaw >= WEIGHTS_TIER_FREE_RAW ? 100 : safeRaw >= WEIGHTS_TIER_HALF_RAW ? 50 : 0;
  return {
    checked,
    rawBalance: safeRaw,
    uiBalance: Number(safeRaw) / 10 ** WEIGHTS_TOKEN_DECIMALS,
    discountPercent,
  };
}

export function applyWeightsFeeDiscount(
  baseLamports: number,
  discountPercent: WeightsFeeDiscountPercent,
): number {
  const safeBase = Math.max(0, Math.floor(baseLamports));
  if (discountPercent === 100) return 0;
  if (discountPercent === 50) return Math.floor(safeBase / 2);
  return safeBase;
}

export function parseWeightsAtaAccount(
  account: { readonly owner: PublicKey; readonly data: Uint8Array } | null | undefined,
  ownerPubkey: PublicKey,
  deps: Pick<SolanaDeps, "web3">,
): bigint {
  if (!account) return 0n;
  const tokenProgram = new deps.web3.PublicKey(WEIGHTS_TOKEN_PROGRAM_ID);
  if (!account.owner.equals(tokenProgram)) return 0n;
  const data = account.data;
  if (!data || data.byteLength < 165 || data[108] === 0) return 0n;
  const mintBytes = new deps.web3.PublicKey(WEIGHTS_TOKEN_MINT).toBytes();
  const ownerBytes = ownerPubkey.toBytes();
  for (let i = 0; i < 32; i += 1) {
    if (data[i] !== mintBytes[i] || data[32 + i] !== ownerBytes[i]) return 0n;
  }
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength);
  return view.getBigUint64(64, true);
}

async function readWeightsFeeDiscount(
  connection: Connection,
  ownerPubkey: PublicKey,
  deps: Pick<SolanaDeps, "web3">,
): Promise<WeightsFeeDiscount> {
  try {
    const mint = new deps.web3.PublicKey(WEIGHTS_TOKEN_MINT);
    const tokenProgram = new deps.web3.PublicKey(WEIGHTS_TOKEN_PROGRAM_ID);
    const associatedProgram = new deps.web3.PublicKey(ASSOCIATED_TOKEN_PROGRAM_ID);
    const [ata] = deps.web3.PublicKey.findProgramAddressSync(
      [ownerPubkey.toBuffer(), tokenProgram.toBuffer(), mint.toBuffer()],
      associatedProgram,
    );
    const info = await connection.getAccountInfo(ata, "confirmed");
    return resolveWeightsFeeDiscount(parseWeightsAtaAccount(info, ownerPubkey, deps), true);
  } catch {
    return resolveWeightsFeeDiscount(0n, false);
  }
}

export function estimateInscriptionCost(
  byteLength: number,
  options?: {
    readonly accountRent?: number;
    readonly sessionRent?: number;
    readonly rentMin?: number;
    readonly appFeeLamports?: number;
    readonly feeDiscountPercent?: WeightsFeeDiscountPercent;
  },
): InscriptionCostEstimate {
  const chunks = countInscriptionChunks(byteLength);
  let method: InscriptionCostEstimate["method"];
  let protocolFeeLamports: number;
  if (chunks >= LINKED_LIST_THRESHOLD) {
    method = "session";
    protocolFeeLamports = 5_000_000;
  } else if (chunks === 1 && byteLength <= INLINE_MAX_BYTES) {
    method = "inline";
    protocolFeeLamports = 1_000_000;
  } else {
    method = "linked-list";
    protocolFeeLamports = 3_000_000;
  }
  const feeDiscountPercent = options?.feeDiscountPercent ?? 0;
  const baseAppFeeLamports = Math.max(0, options?.appFeeLamports ?? APP_FEE_LAMPORTS);
  const appFeeLamports = applyWeightsFeeDiscount(baseAppFeeLamports, feeDiscountPercent);
  const resolvedRentMin = options?.rentMin ?? DEFAULT_RENT_MIN;
  const resolvedSessionRent = options?.sessionRent ?? DEFAULT_SESSION_RENT;
  const sessionRentLamports = chunks >= LINKED_LIST_THRESHOLD ? resolvedSessionRent : 0;
  const initRentLamports = Math.max(0, options?.accountRent ?? DEFAULT_INIT_RENT);
  const networkLamports = (chunks + 2) * TX_FEE;
  const estimatedSpentLamports =
    networkLamports + protocolFeeLamports + appFeeLamports + sessionRentLamports + initRentLamports;
  const cushionLamports = resolvedRentMin + FUNDING_MARGIN;
  const totalFundingLamports = estimatedSpentLamports + cushionLamports;
  return {
    chunks,
    method,
    networkLamports,
    protocolFeeLamports,
    baseAppFeeLamports,
    appFeeLamports,
    feeDiscountPercent,
    sessionRentLamports,
    initRentLamports,
    estimatedSpentLamports,
    cushionLamports,
    totalFundingLamports,
  };
}

export function buildInscriptionLinks(
  sig: string,
  owner: string,
  gatewayUrl = DEFAULT_GATEWAY,
): InscriptionLinks {
  const cleanSig = encodeURIComponent(sig.trim());
  const cleanOwner = encodeURIComponent(owner.trim());
  const baseGateway = sanitizeHttpUrl(gatewayUrl, DEFAULT_GATEWAY);
  return {
    profileUrl: `https://browser.iqlabs.dev/${cleanOwner}`,
    boardUrl: `https://iqlabs.dev/?menu=codein&post=${cleanSig}`,
    imageUrl: `${baseGateway}/media/${cleanSig}`,
    nftUrl: `https://inscribe.codes/?view=nft&single=${cleanSig}`,
    solscanUrl: `https://solscan.io/tx/${cleanSig}`,
  };
}

export interface TpuBlastResult {
  readonly ok: boolean;
  readonly acceptedIndices?: ReadonlySet<number>;
  readonly error?: string;
}

export interface TpuBlastConnectionOptions {
  readonly batchSize?: number;
  readonly coalesceMs?: number;
  readonly fallbackConcurrency?: number;
  readonly signal?: AbortSignal;
  readonly fetchImpl?: typeof fetch;
}

function isPlainRecord(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value));
}

export function resolveTpuBlastUrl(rpcUrl?: string): string {
  const resolvedRpc = sanitizeHttpUrl(rpcUrl, DEFAULT_SOLANA_RPC);
  try {
    const host = new URL(resolvedRpc).hostname.toLowerCase();
    if (
      host === "localhost" ||
      host === "127.0.0.1" ||
      host === "::1" ||
      host === "[::1]" ||
      host.includes("devnet") ||
      host.includes("testnet")
    ) {
      return "";
    }
  } catch {
    return "";
  }
  return TPU_BLAST_URL;
}

export function extractRawTxSignature(raw: Uint8Array): string {
  if (raw.byteLength < 65) {
    throw new Error("Serialized transaction is too short.");
  }
  if (raw[0] === V1_TX_VERSION_BYTE) {
    const numSigs = raw[1] ?? 0;
    const sigOffset = raw.byteLength - numSigs * 64;
    if (numSigs < 1 || sigOffset < 4) {
      throw new Error("Invalid v1 transaction signature layout.");
    }
    return encodeBase58(raw.subarray(sigOffset, sigOffset + 64));
  }
  if (raw[0] >= 0x80 || raw[0] < 1) {
    throw new Error("Unsupported serialized transaction signature count.");
  }
  return encodeBase58(raw.subarray(1, 65));
}

export async function postTpuBlast(
  tpuRelayUrl: string,
  rawTransactions: readonly Uint8Array[],
  options?: {
    readonly signal?: AbortSignal;
    readonly fetchImpl?: typeof fetch;
    readonly timeoutMs?: number;
  },
): Promise<TpuBlastResult> {
  if (!tpuRelayUrl || rawTransactions.length === 0) {
    return { ok: false, error: "TPU relay URL or transaction list is empty." };
  }
  const signal = options?.signal;
  if (signal?.aborted) {
    throw signal.reason ?? new Error("Aborted");
  }
  const fetchFn = options?.fetchImpl ?? fetch;
  const timeoutMs = Math.max(1_000, options?.timeoutMs ?? TPU_BLAST_TIMEOUT_MS);
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(new Error("TPU blast timed out")), timeoutMs);
  const onParentAbort = () => controller.abort(signal?.reason);
  signal?.addEventListener("abort", onParentAbort, { once: true });

  const payload = JSON.stringify({
    txs: rawTransactions.map((tx) => bytesToBase64(tx)),
  });

  try {
    const response = await fetchFn(tpuRelayUrl, {
      method: "POST",
      credentials: "omit",
      redirect: "error",
      headers: { "Content-Type": "application/json" },
      body: payload,
      signal: controller.signal,
    });
    const text = await response.text().catch(() => "");
    if (!response.ok) {
      return { ok: false, error: `TPU relay returned HTTP ${response.status}` };
    }
    if (!text.trim()) {
      return { ok: true };
    }
    let parsed: unknown;
    try {
      parsed = JSON.parse(text);
    } catch {
      return { ok: true };
    }
    if (!isPlainRecord(parsed)) {
      return { ok: true };
    }
    if (parsed.ok === false || parsed.error) {
      return {
        ok: false,
        error: typeof parsed.error === "string" ? parsed.error : "TPU relay rejected batch.",
      };
    }
    if (parsed.mode === "mainnet-dry-run" || parsed.mode === "local-mock") {
      return { ok: false, error: `TPU relay is in ${parsed.mode} mode; falling back to RPC.` };
    }
    if (typeof parsed.txs_blasted === "number") {
      if (parsed.txs_blasted === 0) {
        return { ok: false, error: "TPU relay dispatched 0 transactions; falling back to RPC." };
      }
      if (typeof parsed.streams_ok === "number" && parsed.streams_ok === 0) {
        return { ok: false, error: "TPU relay delivered 0 QUIC streams; falling back to RPC." };
      }
      const deduped = typeof parsed.txs_deduped === "number" ? parsed.txs_deduped : 0;
      if (parsed.txs_blasted + deduped < rawTransactions.length) {
        return { ok: false, error: "TPU relay blasted fewer transactions than submitted." };
      }
    }
    const rejectedCount =
      typeof parsed.rejected === "number"
        ? parsed.rejected
        : typeof parsed.failed === "number"
          ? parsed.failed
          : 0;
    const acceptedCount = typeof parsed.accepted === "number" ? parsed.accepted : undefined;
    if (Array.isArray(parsed.results) && parsed.results.length === rawTransactions.length) {
      const acceptedIndices = new Set<number>();
      for (let i = 0; i < parsed.results.length; i += 1) {
        const entry: unknown = parsed.results[i];
        const entryOk = isPlainRecord(entry)
          ? entry.ok !== false &&
            entry.accepted !== false &&
            entry.status !== "rejected" &&
            entry.status !== "error" &&
            !entry.error
          : Boolean(entry);
        if (entryOk) acceptedIndices.add(i);
      }
      if (acceptedIndices.size === rawTransactions.length) return { ok: true };
      return { ok: false, acceptedIndices, error: "TPU relay partially rejected batch." };
    }
    if (
      rejectedCount > 0 ||
      (acceptedCount !== undefined && acceptedCount < rawTransactions.length) ||
      (Array.isArray(parsed.errors) && parsed.errors.length > 0)
    ) {
      return { ok: false, error: "TPU relay reported partial rejection." };
    }
    return { ok: true };
  } catch (error) {
    if (signal?.aborted) {
      throw signal.reason ?? error;
    }
    return { ok: false, error: error instanceof Error ? error.message : String(error) };
  } finally {
    clearTimeout(timeoutId);
    signal?.removeEventListener("abort", onParentAbort);
  }
}

export function wrapConnectionWithTpuBlast(
  connection: Connection,
  tpuRelayUrl: string,
  options: TpuBlastConnectionOptions = {},
): Connection {
  if (!tpuRelayUrl) return connection;
  const batchSize = Math.max(1, Math.min(512, options.batchSize ?? TPU_BLAST_BATCH_SIZE));
  const coalesceMs = Math.max(0, options.coalesceMs ?? TPU_BLAST_COALESCE_MS);
  const fallbackConcurrency = Math.max(1, options.fallbackConcurrency ?? TPU_BLAST_FALLBACK_CONCURRENCY);
  const signal = options.signal;
  const fetchImpl = options.fetchImpl;

  type SendOptions = Parameters<Connection["sendRawTransaction"]>[1];
  type QueuedBlastItem = {
    readonly bytes: Uint8Array;
    readonly signature: string;
    readonly sendOptions: SendOptions;
    readonly resolve: (sig: string) => void;
    readonly reject: (err: unknown) => void;
  };

  const blastedSignatures = new Set<string>();
  let pendingBatch: QueuedBlastItem[] = [];
  let flushTimer: ReturnType<typeof setTimeout> | null = null;

  const fallbackQueue: Array<() => Promise<void>> = [];
  let activeFallbacks = 0;

  const pumpFallbackQueue = () => {
    while (activeFallbacks < fallbackConcurrency && fallbackQueue.length > 0) {
      const task = fallbackQueue.shift();
      if (!task) break;
      activeFallbacks += 1;
      void task().finally(() => {
        activeFallbacks -= 1;
        pumpFallbackQueue();
      });
    }
  };

  const enqueueRpcFallback = (item: QueuedBlastItem) => {
    fallbackQueue.push(async () => {
      try {
        const sig = await connection.sendRawTransaction(item.bytes, item.sendOptions);
        item.resolve(sig);
      } catch (error) {
        item.reject(error);
      }
    });
    pumpFallbackQueue();
  };

  const dispatchBatch = async (batch: readonly QueuedBlastItem[]) => {
    if (batch.length === 0) return;
    let result: TpuBlastResult;
    try {
      result = await postTpuBlast(
        tpuRelayUrl,
        batch.map((item) => item.bytes),
        { signal, fetchImpl },
      );
    } catch (error) {
      if (signal?.aborted) {
        for (const item of batch) item.reject(error);
        return;
      }
      result = { ok: false, error: error instanceof Error ? error.message : String(error) };
    }

    if (result.ok) {
      for (const item of batch) {
        blastedSignatures.add(item.signature);
        item.resolve(item.signature);
      }
      return;
    }

    const accepted = result.acceptedIndices;
    for (let i = 0; i < batch.length; i += 1) {
      const item = batch[i];
      if (accepted?.has(i)) {
        blastedSignatures.add(item.signature);
        item.resolve(item.signature);
      } else {
        enqueueRpcFallback(item);
      }
    }
  };

  const flushPending = () => {
    if (flushTimer !== null) {
      clearTimeout(flushTimer);
      flushTimer = null;
    }
    if (pendingBatch.length === 0) return;
    const batch = pendingBatch;
    pendingBatch = [];
    void dispatchBatch(batch);
  };

  return new Proxy(connection, {
    get(target, property) {
      if (property === "sendRawTransaction") {
        return (
          raw: Uint8Array | Array<number>,
          sendOptions?: SendOptions,
        ): Promise<string> => {
          const bytes =
            raw instanceof Uint8Array
              ? new Uint8Array(raw.buffer, raw.byteOffset, raw.byteLength)
              : Uint8Array.from(raw);
          let signature: string;
          try {
            signature = extractRawTxSignature(bytes);
          } catch {
            return target.sendRawTransaction(bytes, sendOptions);
          }

          return new Promise<string>((resolve, reject) => {
            const item: QueuedBlastItem = { bytes, signature, sendOptions, resolve, reject };
            // If this exact signed transaction was already accepted by /tpu/blast,
            // its signature is in the gateway dedup cache so rebroadcast via RPC.
            if (blastedSignatures.has(signature)) {
              enqueueRpcFallback(item);
              return;
            }
            if (sendOptions?.skipPreflight === true && coalesceMs > 0 && batchSize > 1) {
              pendingBatch.push(item);
              if (pendingBatch.length >= batchSize) {
                flushPending();
              } else if (flushTimer === null) {
                flushTimer = setTimeout(flushPending, coalesceMs);
              }
              return;
            }
            void dispatchBatch([item]);
          });
        };
      }
      const value = Reflect.get(target, property, target);
      return typeof value === "function" ? value.bind(target) : value;
    },
  });
}

function canvasToBlob(canvas: HTMLCanvasElement, mime: string, quality?: number): Promise<Blob | null> {
  return new Promise((resolve) => {
    canvas.toBlob((blob) => resolve(blob), mime, quality);
  });
}

async function decodeImageToCanvas(blob: Blob): Promise<HTMLCanvasElement> {
  if (typeof document === "undefined") {
    throw new Error("Canvas encoding requires a browser environment.");
  }
  if (typeof createImageBitmap === "function") {
    const bitmap = await createImageBitmap(blob);
    try {
      const canvas = document.createElement("canvas");
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const ctx = canvas.getContext("2d");
      if (!ctx) throw new Error("Could not initialize 2D canvas context.");
      ctx.drawImage(bitmap, 0, 0);
      return canvas;
    } finally {
      bitmap.close();
    }
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error("Could not decode image for inscription."));
      el.src = url;
    });
    const canvas = document.createElement("canvas");
    canvas.width = img.naturalWidth || 512;
    canvas.height = img.naturalHeight || 512;
    const ctx = canvas.getContext("2d");
    if (!ctx) throw new Error("Could not initialize 2D canvas context.");
    ctx.drawImage(img, 0, 0);
    return canvas;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export async function encodeImageForInscription(
  blob: Blob,
  seed: number,
): Promise<EncodedInscriptionImage> {
  if (blob.type.startsWith("audio/")) {
    const audioBytes = new Uint8Array(await blob.arrayBuffer());
    const filename = `weights-music-${seed}.wav`;
    const dataUrl = `data:audio/wav;name=${filename};base64,${bytesToBase64(audioBytes)}`;
    const rowByteLength = buildFeedImageRow(dataUrl, PLACEHOLDER_OWNER).byteLength;
    return {
      dataUrl,
      mime: "audio/wav",
      filename,
      imageBytes: audioBytes.byteLength,
      quality: null,
      rowByteLength,
      chunks: countInscriptionChunks(rowByteLength),
    };
  }

  let chosenBlob: Blob = blob;
  let mime: "image/webp" | "image/png" = "image/png";
  let quality: number | null = null;

  try {
    const canvas = await decodeImageToCanvas(blob);
    const webp85 = await canvasToBlob(canvas, "image/webp", 0.85);
    if (webp85 && webp85.type === "image/webp" && webp85.size > 0) {
      chosenBlob = webp85;
      mime = "image/webp";
      quality = 0.85;

      const bytes85 = new Uint8Array(await webp85.arrayBuffer());
      const probeUrl85 = buildImageDataUrl(bytes85, "image/webp", seed);
      const rowByteLength85 = buildFeedImageRow(probeUrl85, PLACEHOLDER_OWNER).byteLength;
      const chunks85 = countInscriptionChunks(rowByteLength85);

      // Adaptive WebP quality: if 0.85 lands in 10-12 chunks (session tier),
      // try 0.75 and keep it when it drops into the <= 9 chunk linked-list tier.
      if (chunks85 >= 10 && chunks85 <= 12) {
        const webp75 = await canvasToBlob(canvas, "image/webp", 0.75);
        if (webp75 && webp75.type === "image/webp" && webp75.size > 0) {
          const bytes75 = new Uint8Array(await webp75.arrayBuffer());
          const probeUrl75 = buildImageDataUrl(bytes75, "image/webp", seed);
          const rowByteLength75 = buildFeedImageRow(probeUrl75, PLACEHOLDER_OWNER).byteLength;
          const chunks75 = countInscriptionChunks(rowByteLength75);
          if (chunks75 <= 9) {
            return {
              dataUrl: probeUrl75,
              mime: "image/webp",
              filename: `weights-sdxs-${seed}.webp`,
              imageBytes: bytes75.byteLength,
              quality: 0.75,
              rowByteLength: rowByteLength75,
              chunks: chunks75,
            };
          }
        }
      }

      return {
        dataUrl: probeUrl85,
        mime: "image/webp",
        filename: `weights-sdxs-${seed}.webp`,
        imageBytes: bytes85.byteLength,
        quality: 0.85,
        rowByteLength: rowByteLength85,
        chunks: chunks85,
      };
    }
  } catch {
    // Fall back to original PNG blob if browser canvas cannot encode WebP.
  }

  const fallbackBytes = new Uint8Array(await chosenBlob.arrayBuffer());
  const dataUrl = buildImageDataUrl(fallbackBytes, mime, seed);
  const rowByteLength = buildFeedImageRow(dataUrl, PLACEHOLDER_OWNER).byteLength;
  return {
    dataUrl,
    mime,
    filename: `weights-sdxs-${seed}.${mime === "image/webp" ? "webp" : "png"}`,
    imageBytes: fallbackBytes.byteLength,
    quality,
    rowByteLength,
    chunks: countInscriptionChunks(rowByteLength),
  };
}

function createRpcFetch(isCustomRpc: boolean): typeof fetch {
  return async (input, init) => {
    let response: Response | null = null;
    for (let attempt = 0; ; attempt += 1) {
      try {
        response = await fetch(input, init);
        break;
      } catch (error) {
        if (attempt >= RPC_RETRY_WAITS_MS.length) throw error;
        await new Promise((resolve) => setTimeout(resolve, RPC_RETRY_WAITS_MS[attempt]));
      }
    }
    if (isCustomRpc && (response.status === 401 || response.status === 403)) {
      throw new Error(
        `Custom Solana RPC rejected the request (HTTP ${response.status}). Clear Custom RPC to use the default public endpoint.`,
      );
    }
    return response;
  };
}

async function createConnection(rpcUrl?: string): Promise<{
  readonly connection: Connection;
  readonly resolvedRpc: string;
  readonly deps: SolanaDeps;
}> {
  const deps = await loadSolanaDeps();
  const resolvedRpc = sanitizeHttpUrl(rpcUrl, DEFAULT_SOLANA_RPC);
  deps.iqSdk.setRpcUrl(resolvedRpc);
  const connection = new deps.web3.Connection(resolvedRpc, {
    commitment: "confirmed",
    fetch: createRpcFetch(resolvedRpc !== DEFAULT_SOLANA_RPC),
  });
  return { connection, resolvedRpc, deps };
}

async function fetchRentExemptionRpc(
  rpcUrl: string,
  space: number,
  signal: AbortSignal,
): Promise<number> {
  const response = await fetch(rpcUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      jsonrpc: "2.0",
      id: 1,
      method: "getMinimumBalanceForRentExemption",
      params: [space],
    }),
    signal,
  });
  if (!response.ok) {
    throw new Error(`RPC HTTP ${response.status}`);
  }
  const payload = (await response.json()) as {
    readonly result?: unknown;
    readonly error?: unknown;
  };
  if (
    payload.error ||
    typeof payload.result !== "number" ||
    !Number.isFinite(payload.result) ||
    payload.result <= 0
  ) {
    throw new Error("Invalid rent exemption RPC response.");
  }
  return payload.result;
}

export async function fetchLiveRentBaseline(rpcUrl?: string): Promise<RentBaseline> {
  const resolvedRpc = sanitizeHttpUrl(rpcUrl, DEFAULT_SOLANA_RPC);
  const cached = rentCache.get(resolvedRpc);
  if (cached) return cached;

  const inflight = rentInflight.get(resolvedRpc);
  if (inflight) return inflight;

  const task = (async () => {
    const controller = new AbortController();
    const timeoutId = setTimeout(() => controller.abort(), RENT_RPC_TIMEOUT_MS);
    try {
      const [rentMin, sessionRent, codeRent, inventoryRent, userStateRent] = await Promise.all([
        fetchRentExemptionRpc(resolvedRpc, 0, controller.signal),
        fetchRentExemptionRpc(resolvedRpc, SESSION_SPACE, controller.signal),
        fetchRentExemptionRpc(resolvedRpc, CODE_ACCOUNT_SPACE, controller.signal),
        fetchRentExemptionRpc(resolvedRpc, USER_INVENTORY_SPACE, controller.signal),
        fetchRentExemptionRpc(resolvedRpc, USER_STATE_SPACE, controller.signal),
      ]);
      const entry = {
        rentMin,
        sessionRent,
        initRent: codeRent + inventoryRent + userStateRent,
        isLive: true,
      };
      rentCache.set(resolvedRpc, entry);
      return entry;
    } catch {
      return {
        rentMin: DEFAULT_RENT_MIN,
        sessionRent: DEFAULT_SESSION_RENT,
        initRent: DEFAULT_INIT_RENT,
        isLive: false,
      };
    } finally {
      clearTimeout(timeoutId);
      rentInflight.delete(resolvedRpc);
    }
  })();

  rentInflight.set(resolvedRpc, task);
  return task;
}

async function getLiveAccountRent(
  connection: Connection,
  burnerPubkey: PublicKey,
  deps: SolanaDeps,
): Promise<number> {
  const { contract, constants } = deps.iqSdk;
  const programId = contract.PROGRAM_ID;
  const accounts: ReadonlyArray<readonly [PublicKey, number]> = [
    [contract.getCodeAccountPda(burnerPubkey, programId), constants.CODE_ACCOUNT_SPACE],
    [contract.getUserInventoryPda(burnerPubkey, programId), constants.USER_INVENTORY_SPACE],
    [contract.getUserPda(burnerPubkey, programId), USER_STATE_SPACE],
  ];
  const existing = await connection.getMultipleAccountsInfo(accounts.map(([address]) => address));
  for (const account of existing) {
    if (account && !account.owner.equals(programId)) {
      throw new Error("Unexpected inscription account owner on burner address.");
    }
  }
  const rents = await Promise.all(
    accounts.map(async ([, size], idx) => {
      const account = existing[idx];
      if (account && account.data.length >= size) return 0;
      const rent = await connection.getMinimumBalanceForRentExemption(size);
      return Math.max(0, rent - (account?.lamports ?? 0));
    }),
  );
  return rents.reduce((sum, val) => sum + val, 0);
}

async function deriveBurnerForWallet(wallet: SolanaWalletAdapter, deps: SolanaDeps): Promise<Keypair> {
  const owner = wallet.publicKey;
  if (!owner) throw new Error("Connect your Solana wallet first.");
  const cached = burnerCache.get(owner);
  if (cached) return cached;

  const signature = await wallet.signMessage(new TextEncoder().encode(IQ_BURNER_DERIVE_MESSAGE));
  const sigCopy = new Uint8Array(signature.byteLength);
  sigCopy.set(signature);
  const digest = await crypto.subtle.digest("SHA-256", sigCopy);
  const seed = new Uint8Array(digest);
  if (wallet.publicKey !== owner) {
    throw new Error("Wallet account changed while unlocking your inscription wallet.");
  }
  const keypair = deps.web3.Keypair.fromSeed(seed);
  burnerCache.set(owner, keypair);
  return keypair;
}

export function hasCachedBurner(owner: string): boolean {
  return burnerCache.has(owner);
}

async function sendRawBytes(connection: Connection, rawTx: Uint8Array): Promise<string> {
  try {
    return await connection.sendRawTransaction(rawTx);
  } catch (error) {
    const err = error as Error & {
      logs?: string[];
      getLogs?: (conn: Connection) => Promise<string[]>;
    };
    let logs = err?.logs;
    if (!logs && typeof err?.getLogs === "function") {
      try {
        logs = await err.getLogs(connection);
      } catch {
        // Ignore secondary log lookup failures.
      }
    }
    if (logs && logs.length) {
      err.message = `${err.message || "Transaction send failed"} | logs: ${logs.join(" ; ")}`;
    }
    throw err;
  }
}

async function confirmOrCheck(
  connection: Connection,
  signature: string,
  blockhash: string,
  lastValidBlockHeight: number,
): Promise<boolean> {
  try {
    const result = await connection.confirmTransaction(
      { signature, blockhash, lastValidBlockHeight },
      "confirmed",
    );
    if (result.value.err) {
      throw new Error(`Transfer ${signature} failed: ${JSON.stringify(result.value.err)}`);
    }
    return true;
  } catch (error) {
    if (!error || (error as Error).name !== "TransactionExpiredBlockheightExceededError") {
      throw error;
    }
    for (let i = 0; i < 5; i += 1) {
      const status = (await connection.getSignatureStatuses([signature])).value[0];
      if (status && (status.confirmationStatus === "confirmed" || status.confirmationStatus === "finalized")) {
        if (status.err) {
          throw new Error(`Transfer ${signature} failed: ${JSON.stringify(status.err)}`);
        }
        return true;
      }
      await new Promise((resolve) => setTimeout(resolve, 2000));
    }
    return false;
  }
}

async function signFundingTransaction(
  wallet: SolanaWalletAdapter,
  tx: Transaction,
): Promise<Uint8Array> {
  if (wallet.signTransactionObject) {
    const signed = await wallet.signTransactionObject(tx);
    return new Uint8Array(signed.serialize());
  }
  const unsignedBytes = tx.serialize({ requireAllSignatures: false, verifySignatures: false });
  return wallet.signSerializedTransaction(new Uint8Array(unsignedBytes));
}

export async function topUpBurner(
  connection: Connection,
  wallet: SolanaWalletAdapter,
  ownerPubkey: PublicKey,
  burnerPubkey: PublicKey,
  targetLamports: number,
  rentMin: number,
  deps: Pick<SolanaDeps, "web3">,
  onProgress?: (event: InscribeProgressEvent) => void,
): Promise<boolean> {
  const initialHave = await connection.getBalance(burnerPubkey);
  const initialNeed = Math.max(0, targetLamports - initialHave);
  if (initialNeed === 0) return false;

  onProgress?.({
    stage: "funding",
    label: "Approve funding transfer in your wallet...",
    percent: 22,
  });
  const walletBalance = await connection.getBalance(ownerPubkey);
  const solNeed = initialNeed + TX_FEE + rentMin;
  if (walletBalance < solNeed) {
    throw new Error(
      `Insufficient SOL in connected wallet: need ~${formatSol(solNeed)} SOL (~${formatSol(rentMin)} SOL must stay in your wallet for rent), have ${formatSol(walletBalance)} SOL.`,
    );
  }

  const expiredTwice = () =>
    new Error(
      "Funding transfer expired twice (slow wallet approval or congested RPC). Nothing was spent; retry or set a Custom RPC.",
    );

  for (let attempt = 0; ; attempt += 1) {
    const shortfall = Math.max(0, targetLamports - (await connection.getBalance(burnerPubkey)));
    if (shortfall === 0) return true;

    const attemptSuffix = attempt > 0 ? ` (attempt ${attempt + 1}/2)` : "";
    if (attempt > 0) {
      onProgress?.({
        stage: "funding",
        label: `Blockhash expired. Approve funding transfer retry${attemptSuffix}...`,
        percent: 22,
      });
    }

    const { blockhash, lastValidBlockHeight } = await connection.getLatestBlockhash();
    const tx = new deps.web3.Transaction({
      recentBlockhash: blockhash,
      feePayer: ownerPubkey,
    }).add(
      deps.web3.SystemProgram.transfer({
        fromPubkey: ownerPubkey,
        toPubkey: burnerPubkey,
        lamports: shortfall,
      }),
    );

    const signedBytes = await signFundingTransaction(wallet, tx);
    onProgress?.({
      stage: "funding",
      label: `Sending funding transfer${attemptSuffix}...`,
      percent: 24,
    });

    let sig: string;
    try {
      sig = await sendRawBytes(connection, signedBytes);
    } catch (error) {
      if (!/blockhash not found/i.test(String((error as Error)?.message ?? error))) {
        throw error;
      }
      if (attempt >= 1) throw expiredTwice();
      continue;
    }

    onProgress?.({
      stage: "funding",
      label: `Confirming funding transfer on Solana${attemptSuffix}...`,
      percent: 26,
    });

    const landed = await confirmOrCheck(connection, sig, blockhash, lastValidBlockHeight);
    if (landed || (await connection.getBalance(burnerPubkey)) >= targetLamports) {
      return true;
    }
    if (attempt >= 1) throw expiredTwice();
  }
}

async function settleAndSweepBurnerInternal(
  connection: Connection,
  burner: Keypair,
  ownerPubkey: PublicKey,
  appFeeLamports: number,
  rentMin: number,
  deps: SolanaDeps,
): Promise<{ readonly refundedLamports: number; readonly appFeePaidLamports: number }> {
  const balance = await connection.getBalance(burner.publicKey);
  if (balance <= TX_FEE) return { refundedLamports: 0, appFeePaidLamports: 0 };

  const feeRecipient = new deps.web3.PublicKey(APP_FEE_RECIPIENT);
  let appFeeToSend = 0;
  if (
    appFeeLamports > 0 &&
    !ownerPubkey.equals(feeRecipient) &&
    !burner.publicKey.equals(feeRecipient) &&
    balance >= TX_FEE + appFeeLamports
  ) {
    try {
      const payeeInfo = await connection.getAccountInfo(feeRecipient, "confirmed");
      const validPayee =
        (!payeeInfo && appFeeLamports >= rentMin) ||
        Boolean(
          payeeInfo &&
            payeeInfo.owner.equals(deps.web3.SystemProgram.programId) &&
            payeeInfo.data.length === 0 &&
            payeeInfo.lamports + appFeeLamports >= rentMin,
        );
      if (validPayee) {
        appFeeToSend = appFeeLamports;
      }
    } catch {
      appFeeToSend = 0;
    }
  }

  const refundLamports = Math.max(0, balance - TX_FEE - appFeeToSend);
  if (appFeeToSend === 0 && refundLamports === 0) {
    return { refundedLamports: 0, appFeePaidLamports: 0 };
  }

  const { blockhash, lastValidBlockHeight } = await connection.getLatestBlockhash();
  const tx = new deps.web3.Transaction({
    recentBlockhash: blockhash,
    feePayer: burner.publicKey,
  });
  if (appFeeToSend > 0) {
    tx.add(
      deps.web3.SystemProgram.transfer({
        fromPubkey: burner.publicKey,
        toPubkey: feeRecipient,
        lamports: appFeeToSend,
      }),
    );
  }
  if (refundLamports > 0) {
    tx.add(
      deps.web3.SystemProgram.transfer({
        fromPubkey: burner.publicKey,
        toPubkey: ownerPubkey,
        lamports: refundLamports,
      }),
    );
  }
  tx.sign(burner);
  const sig = await sendRawBytes(connection, new Uint8Array(tx.serialize()));
  const confirmed = await confirmOrCheck(connection, sig, blockhash, lastValidBlockHeight);
  if (!confirmed) {
    throw new Error(`Settlement transfer ${sig} was not confirmed yet. Check Solscan before retrying.`);
  }
  return { refundedLamports: refundLamports, appFeePaidLamports: appFeeToSend };
}

async function sweepBurnerInternal(
  connection: Connection,
  burner: Keypair,
  ownerPubkey: PublicKey,
  deps: SolanaDeps,
): Promise<number> {
  const { refundedLamports } = await settleAndSweepBurnerInternal(
    connection,
    burner,
    ownerPubkey,
    0,
    DEFAULT_RENT_MIN,
    deps,
  );
  return refundedLamports;
}

async function notifyGateways(
  sig: string,
  owner: string,
  row: { readonly kind: "image" | "audio"; readonly body: string; readonly who: string },
): Promise<void> {
  const payload = JSON.stringify({ txSignature: sig, signer: owner, row });
  await Promise.allSettled(
    GATEWAY_NOTIFY_URLS.map(async (url) => {
      const controller = new AbortController();
      const timeoutId = setTimeout(() => controller.abort(), 5000);
      try {
        await fetch(url, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: payload,
          signal: controller.signal,
        });
      } finally {
        clearTimeout(timeoutId);
      }
    }),
  );
}

export async function quoteInscription({
  byteLength,
  owner,
  rpcUrl,
}: {
  readonly byteLength: number;
  readonly owner?: string | null;
  readonly rpcUrl?: string;
}): Promise<InscriptionQuote> {
  const resolvedRpc = sanitizeHttpUrl(rpcUrl, DEFAULT_SOLANA_RPC);
  const cachedBurner = owner ? burnerCache.get(owner) : undefined;

  if (!owner) {
    const baseline = await fetchLiveRentBaseline(resolvedRpc);
    const weightsDiscount = resolveWeightsFeeDiscount(0n, false);
    const cost = estimateInscriptionCost(byteLength, {
      accountRent: baseline.initRent,
      sessionRent: baseline.sessionRent,
      rentMin: baseline.rentMin,
      appFeeLamports: APP_FEE_LAMPORTS,
      feeDiscountPercent: weightsDiscount.discountPercent,
    });
    return {
      cost,
      weightsDiscount,
      burnerChecked: false,
      isReturningUser: null,
      burnerBalanceLamports: 0,
      topUpShortfallLamports: cost.totalFundingLamports,
    };
  }

  const [{ connection, deps }, baseline] = await Promise.all([
    createConnection(resolvedRpc),
    fetchLiveRentBaseline(resolvedRpc),
  ]);
  const ownerPubkey = new deps.web3.PublicKey(owner);
  const baseAppFee = ownerPubkey.toBase58() === APP_FEE_RECIPIENT ? 0 : APP_FEE_LAMPORTS;

  if (!cachedBurner) {
    const weightsDiscount = await readWeightsFeeDiscount(connection, ownerPubkey, deps);
    const cost = estimateInscriptionCost(byteLength, {
      accountRent: baseline.initRent,
      sessionRent: baseline.sessionRent,
      rentMin: baseline.rentMin,
      appFeeLamports: baseAppFee,
      feeDiscountPercent: weightsDiscount.discountPercent,
    });
    return {
      cost,
      weightsDiscount,
      burnerChecked: false,
      isReturningUser: null,
      burnerBalanceLamports: 0,
      topUpShortfallLamports: cost.totalFundingLamports,
    };
  }

  const [accountRent, burnerBalanceLamports, weightsDiscount] = await Promise.all([
    getLiveAccountRent(connection, cachedBurner.publicKey, deps),
    connection.getBalance(cachedBurner.publicKey),
    readWeightsFeeDiscount(connection, ownerPubkey, deps),
  ]);
  const cost = estimateInscriptionCost(byteLength, {
    accountRent,
    sessionRent: baseline.sessionRent,
    rentMin: baseline.rentMin,
    appFeeLamports: baseAppFee,
    feeDiscountPercent: weightsDiscount.discountPercent,
  });
  return {
    cost,
    weightsDiscount,
    burnerChecked: true,
    isReturningUser: accountRent === 0,
    burnerBalanceLamports,
    topUpShortfallLamports: Math.max(0, cost.totalFundingLamports - burnerBalanceLamports),
  };
}

export async function inscribeImageToProfile({
  wallet,
  encoded,
  rpcUrl,
  onProgress,
  onBurnerFunded,
}: {
  readonly wallet: SolanaWalletAdapter;
  readonly encoded: EncodedInscriptionImage;
  readonly rpcUrl?: string;
  readonly onProgress?: (event: InscribeProgressEvent) => void;
  readonly onBurnerFunded?: () => void;
}): Promise<{
  readonly sig: string;
  readonly owner: string;
  readonly refundedLamports: number;
  readonly chunks: number;
  readonly rowByteLength: number;
  readonly links: InscriptionLinks;
}> {
  const owner = wallet.publicKey;
  if (!owner) throw new Error("Connect your Solana wallet first.");

  onProgress?.({
    stage: "deriving",
    label: "Deriving inscription burner (free signature)...",
    percent: 5,
  });

  const { connection, resolvedRpc, deps } = await createConnection(rpcUrl);
  const ownerPubkey = new deps.web3.PublicKey(owner);
  const burner = await deriveBurnerForWallet(wallet, deps);

  onProgress?.({
    stage: "quoting",
    label: "Checking live Solana rent and burner status...",
    percent: 14,
  });

  const { row, json: rowJson, byteLength } = buildFeedImageRow(encoded.dataUrl, owner);
  const [baseline, accountRent, weightsDiscount] = await Promise.all([
    fetchLiveRentBaseline(resolvedRpc),
    getLiveAccountRent(connection, burner.publicKey, deps),
    readWeightsFeeDiscount(connection, ownerPubkey, deps),
  ]);
  const baseAppFee = ownerPubkey.toBase58() === APP_FEE_RECIPIENT ? 0 : APP_FEE_LAMPORTS;
  const cost = estimateInscriptionCost(byteLength, {
    accountRent,
    sessionRent: baseline.sessionRent,
    rentMin: baseline.rentMin,
    appFeeLamports: baseAppFee,
    feeDiscountPercent: weightsDiscount.discountPercent,
  });

  const funded = await topUpBurner(
    connection,
    wallet,
    ownerPubkey,
    burner.publicKey,
    cost.totalFundingLamports,
    baseline.rentMin,
    deps,
    onProgress,
  );
  if (funded || (await connection.getBalance(burner.publicKey)) > TX_FEE) {
    onBurnerFunded?.();
  }

  const { contract, writer, utils } = deps.iqSdk;
  const programId = contract.PROGRAM_ID;
  const dbRootSeed = utils.toSeedBytes(IQ_DB_ROOT_LABEL);
  const feedSeed = utils.toSeedBytes(IQ_FEED_TABLE_LABEL);
  const ownerUserInvPda = contract.getUserInventoryPda(ownerPubkey, programId);
  const tpuRelayUrl = resolveTpuBlastUrl(resolvedRpc);
  const writeConnection = tpuRelayUrl
    ? wrapConnectionWithTpuBlast(connection, tpuRelayUrl)
    : connection;
  const writeSpeed = tpuRelayUrl ? { ...TPU_BLAST_SESSION_SPEED } : "light";

  const emitPreparingSession = () => {
    onProgress?.({
      stage: "writing",
      label: "Preparing on-chain inscription session...",
      percent: 28,
      chunksCompleted: 0,
      totalChunks: cost.chunks,
    });
  };

  const reportChunks = (sdkPercent: number) => {
    const clamped = Math.max(0, Math.min(100, sdkPercent));
    if (clamped <= 0) {
      emitPreparingSession();
      return;
    }
    const chunksCompleted = Math.min(cost.chunks, Math.round((clamped / 100) * cost.chunks));
    const overallPercent = 28 + Math.round(clamped * 0.58);
    onProgress?.({
      stage: "writing",
      label: `Writing chunks ${chunksCompleted}/${cost.chunks}...`,
      percent: overallPercent,
      chunksCompleted,
      totalChunks: cost.chunks,
    });
  };

  emitPreparingSession();

  let sig = "";
  for (let attempt = 1; ; attempt += 1) {
    try {
      sig = await writer.writeRow(
        writeConnection,
        burner,
        dbRootSeed,
        feedSeed,
        rowJson,
        false,
        [ownerUserInvPda],
        {
          speed: writeSpeed,
          onProgress: reportChunks,
        },
      );
      break;
    } catch (error) {
      if (attempt >= 2) throw error;
      onProgress?.({
        stage: "retrying",
        label: "Retrying inscription write...",
        percent: 32,
        totalChunks: cost.chunks,
      });
      const retryAccountRent = await getLiveAccountRent(connection, burner.publicKey, deps);
      const retryCost = estimateInscriptionCost(byteLength, {
        accountRent: retryAccountRent,
        sessionRent: baseline.sessionRent,
        rentMin: baseline.rentMin,
        appFeeLamports: baseAppFee,
        feeDiscountPercent: weightsDiscount.discountPercent,
      });
      const retryFunded = await topUpBurner(
        connection,
        wallet,
        ownerPubkey,
        burner.publicKey,
        retryCost.totalFundingLamports,
        baseline.rentMin,
        deps,
        onProgress,
      );
      if (retryFunded) {
        emitPreparingSession();
      }
    }
  }

  onProgress?.({
    stage: "sweeping",
    label: "Sweeping leftover SOL back to your wallet...",
    percent: 90,
    chunksCompleted: cost.chunks,
    totalChunks: cost.chunks,
  });

  const { refundedLamports } = await settleAndSweepBurnerInternal(
    connection,
    burner,
    ownerPubkey,
    cost.appFeeLamports,
    baseline.rentMin,
    deps,
  ).catch((error) => {
    console.warn("[iq-inscribe] burner settle/sweep skipped:", (error as Error)?.message ?? error);
    return { refundedLamports: 0, appFeePaidLamports: 0 };
  });

  onProgress?.({
    stage: "notifying",
    label: "Warming IQ profile and gateway caches...",
    percent: 96,
    chunksCompleted: cost.chunks,
    totalChunks: cost.chunks,
  });

  await notifyGateways(sig, owner, row);

  return {
    sig,
    owner,
    refundedLamports,
    chunks: cost.chunks,
    rowByteLength: byteLength,
    links: buildInscriptionLinks(sig, owner),
  };
}

export async function sweepDerivedBurner({
  wallet,
  rpcUrl,
}: {
  readonly wallet: SolanaWalletAdapter;
  readonly rpcUrl?: string;
}): Promise<{ readonly refundedLamports: number; readonly burnerAddress: string }> {
  const owner = wallet.publicKey;
  if (!owner) throw new Error("Connect your Solana wallet first.");
  const { connection, deps } = await createConnection(rpcUrl);
  const ownerPubkey = new deps.web3.PublicKey(owner);
  const burner = await deriveBurnerForWallet(wallet, deps);
  const refundedLamports = await sweepBurnerInternal(connection, burner, ownerPubkey, deps);
  return {
    refundedLamports,
    burnerAddress: burner.publicKey.toBase58(),
  };
}

export async function getDerivedBurnerBalance({
  owner,
  rpcUrl,
}: {
  readonly owner: string;
  readonly rpcUrl?: string;
}): Promise<number> {
  const cached = burnerCache.get(owner);
  if (!cached) return 0;
  const { connection } = await createConnection(rpcUrl);
  return connection.getBalance(cached.publicKey);
}

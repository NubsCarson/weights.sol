// Lazy-loaded IQ Labs profile inscription engine (Model B burner + writer.writeRow).
// @solana/web3.js, @iqlabs-official/solana-sdk, and buffer are ONLY imported via
// dynamic import() inside loadSolanaDeps() after globalThis.Buffer is ensured,
// keeping initial Chat and Image Studio bundles at +0 KB.

import type { Connection, Keypair, PublicKey, Transaction } from "@solana/web3.js";
import { DEFAULT_SOLANA_RPC, sanitizeHttpUrl } from "./settings.ts";
import { formatSol, type SolanaWalletAdapter } from "./solana-wallets.ts";

export const IQ_PROGRAM_ID = "9KLLchQVJpGkw4jPuUmnvqESdR7mtNCYr3qS4iQLabs";
export const IQ_DB_ROOT_LABEL = "iq6900-codein-feed-v1";
export const IQ_FEED_TABLE_LABEL = "global-feed";
export const IQ_FEED_TABLE_PDA = "3p1BeC2h2YeR51n4yGp4shv21P6QQ6q6phev2JDN54gA";
export const IQ_BURNER_DERIVE_MESSAGE =
  "IQ6900 code-in burner v1. Sign to unlock your inscription wallet. This costs nothing and never leaves your browser.";
export const GATEWAY_NOTIFY_URLS = [
  `https://gateway.iqlabs.dev/table/${IQ_FEED_TABLE_PDA}/notify`,
  `https://gateway.solanainternet.com/table/${IQ_FEED_TABLE_PDA}/notify`,
] as const;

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

export interface InscriptionCostEstimate {
  readonly chunks: number;
  readonly method: "inline" | "linked-list" | "session";
  readonly networkLamports: number;
  readonly protocolFeeLamports: number;
  readonly sessionRentLamports: number;
  readonly initRentLamports: number;
  readonly estimatedSpentLamports: number;
  readonly cushionLamports: number;
  readonly totalFundingLamports: number;
}

export interface InscriptionQuote {
  readonly cost: InscriptionCostEstimate;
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

export function estimateInscriptionCost(
  byteLength: number,
  options?: {
    readonly accountRent?: number;
    readonly sessionRent?: number;
    readonly rentMin?: number;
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
  const resolvedRentMin = options?.rentMin ?? DEFAULT_RENT_MIN;
  const resolvedSessionRent = options?.sessionRent ?? DEFAULT_SESSION_RENT;
  const sessionRentLamports = chunks >= LINKED_LIST_THRESHOLD ? resolvedSessionRent : 0;
  const initRentLamports = Math.max(0, options?.accountRent ?? DEFAULT_INIT_RENT);
  const networkLamports = (chunks + 2) * TX_FEE;
  const estimatedSpentLamports =
    networkLamports + protocolFeeLamports + sessionRentLamports + initRentLamports;
  const cushionLamports = resolvedRentMin + FUNDING_MARGIN;
  const totalFundingLamports = estimatedSpentLamports + cushionLamports;
  return {
    chunks,
    method,
    networkLamports,
    protocolFeeLamports,
    sessionRentLamports,
    initRentLamports,
    estimatedSpentLamports,
    cushionLamports,
    totalFundingLamports,
  };
}

export function buildInscriptionLinks(sig: string, owner: string): InscriptionLinks {
  const cleanSig = encodeURIComponent(sig.trim());
  const cleanOwner = encodeURIComponent(owner.trim());
  return {
    profileUrl: `https://browser.iqlabs.dev/${cleanOwner}`,
    boardUrl: `https://iqlabs.dev/?menu=codein&post=${cleanSig}`,
    imageUrl: `https://gateway.iqlabs.dev/img/${cleanSig}`,
    nftUrl: `https://inscribe.codes/?view=nft&single=${cleanSig}`,
    solscanUrl: `https://solscan.io/tx/${cleanSig}`,
  };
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

async function topUpBurner(
  connection: Connection,
  wallet: SolanaWalletAdapter,
  ownerPubkey: PublicKey,
  burnerPubkey: PublicKey,
  targetLamports: number,
  rentMin: number,
  deps: SolanaDeps,
  onNeedFunding?: () => void,
): Promise<boolean> {
  const initialHave = await connection.getBalance(burnerPubkey);
  const initialNeed = Math.max(0, targetLamports - initialHave);
  if (initialNeed === 0) return false;

  onNeedFunding?.();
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

    const landed = await confirmOrCheck(connection, sig, blockhash, lastValidBlockHeight);
    if (landed || (await connection.getBalance(burnerPubkey)) >= targetLamports) {
      return true;
    }
    if (attempt >= 1) throw expiredTwice();
  }
}

async function sweepBurnerInternal(
  connection: Connection,
  burner: Keypair,
  ownerPubkey: PublicKey,
  deps: SolanaDeps,
): Promise<number> {
  const balance = await connection.getBalance(burner.publicKey);
  if (balance <= TX_FEE) return 0;

  const refundLamports = balance - TX_FEE;
  const { blockhash, lastValidBlockHeight } = await connection.getLatestBlockhash();
  const tx = new deps.web3.Transaction({
    recentBlockhash: blockhash,
    feePayer: burner.publicKey,
  }).add(
    deps.web3.SystemProgram.transfer({
      fromPubkey: burner.publicKey,
      toPubkey: ownerPubkey,
      lamports: refundLamports,
    }),
  );
  tx.sign(burner);
  const sig = await sendRawBytes(connection, new Uint8Array(tx.serialize()));
  const confirmed = await confirmOrCheck(connection, sig, blockhash, lastValidBlockHeight);
  if (!confirmed) {
    throw new Error(`Refund transfer ${sig} was not confirmed yet. Check Solscan before retrying.`);
  }
  return refundLamports;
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
  const baseline = await fetchLiveRentBaseline(resolvedRpc);
  const cachedBurner = owner ? burnerCache.get(owner) : undefined;

  if (!cachedBurner) {
    const cost = estimateInscriptionCost(byteLength, {
      accountRent: baseline.initRent,
      sessionRent: baseline.sessionRent,
      rentMin: baseline.rentMin,
    });
    return {
      cost,
      burnerChecked: false,
      isReturningUser: null,
      burnerBalanceLamports: 0,
      topUpShortfallLamports: cost.totalFundingLamports,
    };
  }

  const { connection, deps } = await createConnection(resolvedRpc);
  const [accountRent, burnerBalanceLamports] = await Promise.all([
    getLiveAccountRent(connection, cachedBurner.publicKey, deps),
    connection.getBalance(cachedBurner.publicKey),
  ]);
  const cost = estimateInscriptionCost(byteLength, {
    accountRent,
    sessionRent: baseline.sessionRent,
    rentMin: baseline.rentMin,
  });
  return {
    cost,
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
  const [baseline, accountRent] = await Promise.all([
    fetchLiveRentBaseline(resolvedRpc),
    getLiveAccountRent(connection, burner.publicKey, deps),
  ]);
  const cost = estimateInscriptionCost(byteLength, {
    accountRent,
    sessionRent: baseline.sessionRent,
    rentMin: baseline.rentMin,
  });

  const funded = await topUpBurner(
    connection,
    wallet,
    ownerPubkey,
    burner.publicKey,
    cost.totalFundingLamports,
    baseline.rentMin,
    deps,
    () => {
      onProgress?.({
        stage: "funding",
        label: "Approve funding transfer in your wallet...",
        percent: 22,
      });
    },
  );
  if (funded || (await connection.getBalance(burner.publicKey)) > TX_FEE) {
    onBurnerFunded?.();
  }

  const { contract, writer, utils } = deps.iqSdk;
  const programId = contract.PROGRAM_ID;
  const dbRootSeed = utils.toSeedBytes(IQ_DB_ROOT_LABEL);
  const feedSeed = utils.toSeedBytes(IQ_FEED_TABLE_LABEL);
  const ownerUserInvPda = contract.getUserInventoryPda(ownerPubkey, programId);

  const reportChunks = (sdkPercent: number) => {
    const clamped = Math.max(0, Math.min(100, sdkPercent));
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

  reportChunks(0);

  let sig = "";
  for (let attempt = 1; ; attempt += 1) {
    try {
      sig = await writer.writeRow(
        connection,
        burner,
        dbRootSeed,
        feedSeed,
        rowJson,
        false,
        [ownerUserInvPda],
        {
          speed: "light",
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
      });
      await topUpBurner(
        connection,
        wallet,
        ownerPubkey,
        burner.publicKey,
        retryCost.totalFundingLamports,
        baseline.rentMin,
        deps,
      );
    }
  }

  onProgress?.({
    stage: "sweeping",
    label: "Sweeping leftover SOL back to your wallet...",
    percent: 90,
    chunksCompleted: cost.chunks,
    totalChunks: cost.chunks,
  });

  const refundedLamports = await sweepBurnerInternal(connection, burner, ownerPubkey, deps).catch(
    (error) => {
      console.warn("[iq-inscribe] burner sweep skipped:", (error as Error)?.message ?? error);
      return 0;
    },
  );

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

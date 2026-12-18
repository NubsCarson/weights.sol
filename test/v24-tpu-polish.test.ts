import fs from "node:fs";
import path from "node:path";
import { Connection, Keypair, PublicKey, SystemProgram, Transaction } from "@solana/web3.js";
import { afterEach, describe, expect, it, vi } from "vitest";
import { getInscribeMediaLabels } from "../src/components/InscribeModal.tsx";
import {
  GATEWAY_NOTIFY_URLS,
  IQ_PROGRAM_ID,
  TPU_BLAST_SESSION_SPEED,
  TPU_BLAST_URL,
  buildInscriptionLinks,
  extractRawTxSignature,
  inscribeImageToProfile,
  postTpuBlast,
  resolveTpuBlastUrl,
  topUpBurner,
  wrapConnectionWithTpuBlast,
  type EncodedInscriptionImage,
  type InscribeProgressEvent,
} from "../src/iq-inscribe.ts";
import { encodeBase58, type SolanaWalletAdapter } from "../src/solana-wallets.ts";

const mockWriteRow = vi.fn();

vi.mock("@iqlabs-official/solana-sdk", async () => {
  const { PublicKey: MockPublicKey } = await import("@solana/web3.js");
  const programId = new MockPublicKey("9KLLchQVJpGkw4jPuUmnvqESdR7mtNCYr3qS4iQLabs");
  const derivePda = (seed: string, owner: PublicKey) =>
    MockPublicKey.findProgramAddressSync([Buffer.from(seed), owner.toBuffer()], programId)[0];
  return {
    setRpcUrl: vi.fn(),
    constants: {
      CODE_ACCOUNT_SPACE: 4_215,
      USER_INVENTORY_SPACE: 4_213,
    },
    contract: {
      PROGRAM_ID: programId,
      getCodeAccountPda: (owner: PublicKey) => derivePda("code", owner),
      getUserInventoryPda: (owner: PublicKey) => derivePda("inv", owner),
      getUserPda: (owner: PublicKey) => derivePda("user", owner),
    },
    utils: {
      toSeedBytes: (label: string) => new TextEncoder().encode(label),
    },
    writer: {
      writeRow: (...args: unknown[]) => mockWriteRow(...args),
    },
  };
});

afterEach(() => {
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
  mockWriteRow.mockReset();
});

function makeFakeLegacyTx(sigByte: number): { readonly raw: Uint8Array; readonly sig: string } {
  const sigBytes = new Uint8Array(64).fill(sigByte);
  const raw = new Uint8Array(1 + 64 + 48);
  raw[0] = 1; // 1 signature
  raw.set(sigBytes, 1);
  return { raw, sig: encodeBase58(sigBytes) };
}

function makeFakeV1Tx(sigByte: number): { readonly raw: Uint8Array; readonly sig: string } {
  const sigBytes = new Uint8Array(64).fill(sigByte);
  const raw = new Uint8Array(64 + 64);
  raw[0] = 0x81; // v1 version byte
  raw[1] = 1; // numRequiredSignatures
  raw.set(sigBytes, raw.length - 64);
  return { raw, sig: encodeBase58(sigBytes) };
}

function createMockConnection(overrides: Record<string, unknown> = {}): Connection {
  return {
    rpcEndpoint: "https://solana-rpc.publicnode.com",
    sendRawTransaction: vi.fn(async () => "RpcFallbackSig1111111111111111111111111111111"),
    getLatestBlockhash: vi.fn(async () => ({
      blockhash: "11111111111111111111111111111111",
      lastValidBlockHeight: 999_999,
    })),
    getBalance: vi.fn(async () => 0),
    confirmTransaction: vi.fn(async () => ({ value: { err: null } })),
    getSignatureStatuses: vi.fn(async () => ({ value: [] })),
    ...overrides,
  } as unknown as Connection;
}

describe("TPU blast relay, funding UX progress, and audio modal polish", () => {
  it("extracts base58 signatures for both legacy and v1 serialized transactions", () => {
    const legacy = makeFakeLegacyTx(7);
    expect(extractRawTxSignature(legacy.raw)).toBe(legacy.sig);

    const v1 = makeFakeV1Tx(19);
    expect(extractRawTxSignature(v1.raw)).toBe(v1.sig);

    expect(() => extractRawTxSignature(new Uint8Array(10))).toThrow(/too short/i);
  });

  it("enables mainnet TPU blast URL for public/custom mainnet RPCs and disables it for loopback/devnet", () => {
    expect(TPU_BLAST_URL).toBe("https://gateway.solanainternet.com/tpu/blast");
    expect(resolveTpuBlastUrl()).toBe(TPU_BLAST_URL);
    expect(resolveTpuBlastUrl("https://solana-rpc.publicnode.com")).toBe(TPU_BLAST_URL);
    expect(resolveTpuBlastUrl("https://mainnet.helius-rpc.com/?api-key=test")).toBe(TPU_BLAST_URL);

    expect(resolveTpuBlastUrl("http://127.0.0.1:8899")).toBe("");
    expect(resolveTpuBlastUrl("http://localhost:8899")).toBe("");
    expect(resolveTpuBlastUrl("http://[::1]:8899")).toBe("");
    expect(resolveTpuBlastUrl("https://api.devnet.solana.com")).toBe("");
    expect(resolveTpuBlastUrl("https://api.testnet.solana.com")).toBe("");

    // Safe burst profile: fast TPU upload concurrency while keeping RPC read concurrency bounded.
    expect(TPU_BLAST_SESSION_SPEED.maxConcurrency).toBeLessThanOrEqual(5);
    expect(TPU_BLAST_SESSION_SPEED.maxConcurrencyUpload).toBeGreaterThanOrEqual(20);
    expect(TPU_BLAST_SESSION_SPEED.maxRps).toBeGreaterThanOrEqual(50);
  });

  it("blasts allowlisted IQ Labs txs via /tpu/blast without touching RPC and coalesces skipPreflight bursts", async () => {
    const tpuBodies: Array<{ readonly txs: string[] }> = [];
    const fetchMock = vi.fn(async (_url: string | URL | Request, init?: RequestInit) => {
      const parsed = JSON.parse(String(init?.body ?? "{}")) as { readonly txs: string[] };
      tpuBodies.push(parsed);
      expect(init?.method).toBe("POST");
      expect(init?.credentials).toBe("omit");
      expect(init?.redirect).toBe("error");
      return new Response(
        JSON.stringify({
          ok: true,
          mode: "mainnet",
          txs_blasted: parsed.txs.length,
          txs_deduped: 0,
          txs_staged: parsed.txs.length,
          streams_ok: parsed.txs.length * 5,
        }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    }) as unknown as typeof fetch;

    const rpcSend = vi.fn(async () => "RpcShouldNotBeCalled");
    const baseConn = createMockConnection({ sendRawTransaction: rpcSend });
    const wrapped = wrapConnectionWithTpuBlast(baseConn, TPU_BLAST_URL, {
      batchSize: 50,
      coalesceMs: 15,
      fetchImpl: fetchMock,
    });

    // 1. Single confirmation-gated tx (no skipPreflight) dispatches immediately.
    const singleTx = makeFakeV1Tx(11);
    const singleSig = await wrapped.sendRawTransaction(singleTx.raw);
    expect(singleSig).toBe(singleTx.sig);
    expect(rpcSend).not.toHaveBeenCalled();
    expect(tpuBodies).toHaveLength(1);
    expect(tpuBodies[0].txs).toHaveLength(1);

    // 2. Concurrent skipPreflight session chunks coalesce into a single batched /tpu/blast request.
    const burst = [makeFakeV1Tx(21), makeFakeV1Tx(22), makeFakeV1Tx(23), makeFakeLegacyTx(24)];
    const burstSigs = await Promise.all(
      burst.map((item) => wrapped.sendRawTransaction(item.raw, { skipPreflight: true })),
    );
    expect(burstSigs).toEqual(burst.map((item) => item.sig));
    expect(tpuBodies).toHaveLength(2);
    expect(tpuBodies[1].txs).toHaveLength(4);
    expect(rpcSend).not.toHaveBeenCalled();

    // 3. Rebroadcasting the exact same already-blasted signature routes via RPC (avoids gateway dedup drop).
    rpcSend.mockResolvedValueOnce(burst[0].sig);
    const rebroadcastSig = await wrapped.sendRawTransaction(burst[0].raw, { skipPreflight: true });
    expect(rebroadcastSig).toBe(burst[0].sig);
    expect(rpcSend).toHaveBeenCalledTimes(1);
    expect(tpuBodies).toHaveLength(2);

    // 4. Other Connection methods delegate cleanly to the underlying connection.
    const lbh = await wrapped.getLatestBlockhash();
    expect(lbh.lastValidBlockHeight).toBe(999_999);
  });

  it("falls back seamlessly to RPC on 403, 5xx, network error, dry-run/zero-stream, and partial rejection", async () => {
    // 403 Forbidden (e.g. non-allowlisted SystemProgram tx)
    const tx403 = makeFakeLegacyTx(31);
    const rpc403 = vi.fn(async () => tx403.sig);
    const wrapped403 = wrapConnectionWithTpuBlast(
      createMockConnection({ sendRawTransaction: rpc403 }),
      TPU_BLAST_URL,
      {
        fetchImpl: vi.fn(async () =>
          new Response(JSON.stringify({ ok: false, error: "program not in allowlist" }), {
            status: 403,
            headers: { "Content-Type": "application/json" },
          }),
        ) as unknown as typeof fetch,
      },
    );
    expect(await wrapped403.sendRawTransaction(tx403.raw)).toBe(tx403.sig);
    expect(rpc403).toHaveBeenCalledTimes(1);

    // 503 Service Unavailable
    const tx503 = makeFakeV1Tx(32);
    const rpc503 = vi.fn(async () => tx503.sig);
    const wrapped503 = wrapConnectionWithTpuBlast(
      createMockConnection({ sendRawTransaction: rpc503 }),
      TPU_BLAST_URL,
      {
        fetchImpl: vi.fn(async () => new Response("no warm leaders", { status: 503 })) as unknown as typeof fetch,
      },
    );
    expect(await wrapped503.sendRawTransaction(tx503.raw)).toBe(tx503.sig);
    expect(rpc503).toHaveBeenCalledTimes(1);

    // Network failure
    const txNet = makeFakeV1Tx(33);
    const rpcNet = vi.fn(async () => txNet.sig);
    const wrappedNet = wrapConnectionWithTpuBlast(
      createMockConnection({ sendRawTransaction: rpcNet }),
      TPU_BLAST_URL,
      {
        fetchImpl: vi.fn(async () => {
          throw new TypeError("Failed to fetch");
        }) as unknown as typeof fetch,
      },
    );
    expect(await wrappedNet.sendRawTransaction(txNet.raw)).toBe(txNet.sig);
    expect(rpcNet).toHaveBeenCalledTimes(1);

    // Zero QUIC streams or dry-run response triggers fallback
    const dryRes = await postTpuBlast(TPU_BLAST_URL, [txNet.raw], {
      fetchImpl: vi.fn(async () =>
        new Response(JSON.stringify({ ok: true, mode: "mainnet-dry-run", txs_blasted: 0 }), {
          status: 200,
        }),
      ) as unknown as typeof fetch,
    });
    expect(dryRes.ok).toBe(false);

    const zeroStreamsRes = await postTpuBlast(TPU_BLAST_URL, [txNet.raw], {
      fetchImpl: vi.fn(async () =>
        new Response(JSON.stringify({ ok: true, mode: "mainnet", txs_blasted: 1, streams_ok: 0 }), {
          status: 200,
        }),
      ) as unknown as typeof fetch,
    });
    expect(zeroStreamsRes.ok).toBe(false);

    // Partial batch acceptance: accepted index resolves directly, rejected index falls back to RPC.
    const txOk = makeFakeV1Tx(41);
    const txRej = makeFakeV1Tx(42);
    const rpcPartial = vi.fn(async () => txRej.sig);
    const wrappedPartial = wrapConnectionWithTpuBlast(
      createMockConnection({ sendRawTransaction: rpcPartial }),
      TPU_BLAST_URL,
      {
        batchSize: 2,
        coalesceMs: 25,
        fetchImpl: vi.fn(async () =>
          new Response(
            JSON.stringify({
              ok: true,
              results: [{ ok: true }, { ok: false, error: "rejected" }],
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        ) as unknown as typeof fetch,
      },
    );
    const [sigA, sigB] = await Promise.all([
      wrappedPartial.sendRawTransaction(txOk.raw, { skipPreflight: true }),
      wrappedPartial.sendRawTransaction(txRej.raw, { skipPreflight: true }),
    ]);
    expect(sigA).toBe(txOk.sig);
    expect(sigB).toBe(txRej.sig);
    expect(rpcPartial).toHaveBeenCalledTimes(1);
  });

  it("emits ordered 22% -> 24% -> 26% funding progress transitions and retry labels on blockhash expiry", async () => {
    const owner = Keypair.generate();
    const burner = Keypair.generate();
    const trace: string[] = [];
    const events: InscribeProgressEvent[] = [];

    const onProgress = (event: InscribeProgressEvent) => {
      events.push(event);
      trace.push(`${event.percent}:${event.label}`);
    };

    const wallet: SolanaWalletAdapter = {
      id: "mock:wallet",
      name: "Mock Wallet",
      icon: null,
      kind: "injected",
      publicKey: owner.publicKey.toBase58(),
      connect: vi.fn(async () => wallet),
      disconnect: vi.fn(async () => {}),
      signMessage: vi.fn(async () => new Uint8Array(64)),
      signSerializedTransaction: vi.fn(async (bytes) => bytes),
      signTransactionObject: vi.fn(async <T>(tx: T) => {
        trace.push("wallet:sign");
        (tx as unknown as Transaction).sign(owner);
        return tx;
      }),
    };

    const mockConn = createMockConnection({
      getBalance: vi.fn(async (pubkey: PublicKey) =>
        pubkey.equals(owner.publicKey) ? 1_000_000_000 : 0,
      ),
      sendRawTransaction: vi.fn(async () => {
        trace.push("rpc:send");
        return "FundTxSig1111111111111111111111111111111111111";
      }),
      confirmTransaction: vi.fn(async () => {
        trace.push("rpc:confirm");
        return { value: { err: null } };
      }),
    });

    const funded = await topUpBurner(
      mockConn,
      wallet,
      owner.publicKey,
      burner.publicKey,
      20_000_000,
      890_880,
      { web3: { Transaction, SystemProgram } as typeof import("@solana/web3.js") },
      onProgress,
    );

    expect(funded).toBe(true);
    expect(events.map((e) => [e.stage, e.percent, e.label])).toEqual([
      ["funding", 22, "Approve funding transfer in your wallet..."],
      ["funding", 24, "Sending funding transfer..."],
      ["funding", 26, "Confirming funding transfer on Solana..."],
    ]);
    expect(trace).toEqual([
      "22:Approve funding transfer in your wallet...",
      "wallet:sign",
      "24:Sending funding transfer...",
      "rpc:send",
      "26:Confirming funding transfer on Solana...",
      "rpc:confirm",
    ]);

    // Retry path when first funding attempt hits Blockhash not found
    const retryEvents: InscribeProgressEvent[] = [];
    let sendAttempt = 0;
    const retryConn = createMockConnection({
      getBalance: vi.fn(async (pubkey: PublicKey) =>
        pubkey.equals(owner.publicKey) ? 1_000_000_000 : 0,
      ),
      sendRawTransaction: vi.fn(async () => {
        sendAttempt += 1;
        if (sendAttempt === 1) {
          throw new Error("Blockhash not found");
        }
        return "FundTxSigRetry22222222222222222222222222222222";
      }),
      confirmTransaction: vi.fn(async () => ({ value: { err: null } })),
    });

    const retried = await topUpBurner(
      retryConn,
      wallet,
      owner.publicKey,
      burner.publicKey,
      20_000_000,
      890_880,
      { web3: { Transaction, SystemProgram } as typeof import("@solana/web3.js") },
      (e) => retryEvents.push(e),
    );
    expect(retried).toBe(true);
    expect(retryEvents.map((e) => [e.percent, e.label])).toEqual([
      [22, "Approve funding transfer in your wallet..."],
      [24, "Sending funding transfer..."],
      [22, "Blockhash expired. Approve funding transfer retry (attempt 2/2)..."],
      [24, "Sending funding transfer (attempt 2/2)..."],
      [26, "Confirming funding transfer on Solana (attempt 2/2)..."],
    ]);

    // Already-funded burner skips wallet approval and emits no funding events.
    const noopEvents: InscribeProgressEvent[] = [];
    const fundedConn = createMockConnection({
      getBalance: vi.fn(async () => 50_000_000),
    });
    const skipped = await topUpBurner(
      fundedConn,
      wallet,
      owner.publicKey,
      burner.publicKey,
      20_000_000,
      890_880,
      { web3: { Transaction, SystemProgram } as typeof import("@solana/web3.js") },
      (e) => noopEvents.push(e),
    );
    expect(skipped).toBe(false);
    expect(noopEvents).toHaveLength(0);
  });

  it("renders audio vs image modal labels accurately and points direct links to fast gateway /media/<sig>", () => {
    expect(getInscribeMediaLabels("audio/wav")).toEqual({
      isAudio: true,
      directLabel: "Direct Audio",
      copyUrlLabel: "Copy Audio URL",
    });
    expect(getInscribeMediaLabels("audio")).toEqual({
      isAudio: true,
      directLabel: "Direct Audio",
      copyUrlLabel: "Copy Audio URL",
    });
    expect(getInscribeMediaLabels("image/webp")).toEqual({
      isAudio: false,
      directLabel: "Direct Image",
      copyUrlLabel: "Copy Image URL",
    });
    expect(getInscribeMediaLabels("image/png")).toEqual({
      isAudio: false,
      directLabel: "Direct Image",
      copyUrlLabel: "Copy Image URL",
    });
    expect(getInscribeMediaLabels(undefined)).toEqual({
      isAudio: false,
      directLabel: "Direct Image",
      copyUrlLabel: "Copy Image URL",
    });

    const sig = "5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d111111111111111111111111111111111111111111111";
    const owner = "Axo6KLwdT9ecCMMT3DMQTh67xxoiGdpusJwZdVoGJGLW";
    const links = buildInscriptionLinks(sig, owner);
    expect(links.imageUrl).toBe(`https://gateway.solanainternet.com/media/${sig}`);
    expect(GATEWAY_NOTIFY_URLS).toContain(
      "https://gateway.solanainternet.com/table/3p1BeC2h2YeR51n4yGp4shv21P6QQ6q6phev2JDN54gA/notify",
    );
    expect(GATEWAY_NOTIFY_URLS).toContain(
      "https://gateway.iqlabs.dev/table/3p1BeC2h2YeR51n4yGp4shv21P6QQ6q6phev2JDN54gA/notify",
    );

    // Ensure InscribeModal uses dynamic labels and iq-inscribe keeps 28% session preparation + TPU-only writeRow wiring.
    const modalSrc = fs.readFileSync(
      path.resolve(import.meta.dirname, "../src/components/InscribeModal.tsx"),
      "utf8",
    );
    expect(modalSrc).toContain("{mediaLabels.directLabel}");
    expect(modalSrc).toContain("mediaLabels.copyUrlLabel");
    expect(modalSrc).not.toContain("<span>Direct Image</span>");

    const inscribeSrc = fs.readFileSync(
      path.resolve(import.meta.dirname, "../src/iq-inscribe.ts"),
      "utf8",
    );
    expect(inscribeSrc).toContain("Preparing on-chain inscription session...");
    expect(inscribeSrc).toContain("writer.writeRow(\n        writeConnection,");
    expect(inscribeSrc).toContain("settleAndSweepBurnerInternal(\n    connection,");
  });

  it("runs inscribeImageToProfile end-to-end with 22% -> 24% -> 26% -> 28% transitions, TPU-wrapped writeRow, and dual gateway notify", async () => {
    const owner = Keypair.generate();
    const rpcUrl = "https://mainnet-e2e-polish.test";
    const tpuPosts: Array<{ readonly url: string; readonly txs: string[] }> = [];
    const notifiedUrls: string[] = [];

    const fetchMock = vi.fn(async (input: string | URL | Request, init?: RequestInit) => {
      const url = String(input);
      if (url === TPU_BLAST_URL) {
        const parsed = JSON.parse(String(init?.body ?? "{}")) as { readonly txs: string[] };
        tpuPosts.push({ url, txs: parsed.txs });
        return new Response(
          JSON.stringify({
            ok: true,
            mode: "mainnet",
            txs_blasted: parsed.txs.length,
            txs_deduped: 0,
            txs_staged: parsed.txs.length,
            streams_ok: parsed.txs.length * 5,
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (GATEWAY_NOTIFY_URLS.includes(url as (typeof GATEWAY_NOTIFY_URLS)[number])) {
        notifiedUrls.push(url);
        return new Response(JSON.stringify({ ok: true }), { status: 200 });
      }
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        readonly method?: string;
        readonly params?: readonly number[];
      };
      if (body.method === "getMinimumBalanceForRentExemption") {
        const space = Number(body.params?.[0] ?? 0);
        return new Response(
          JSON.stringify({ jsonrpc: "2.0", id: 1, result: (space + 128) * 2_575 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      return new Response(JSON.stringify({ jsonrpc: "2.0", id: 1, result: null }), { status: 200 });
    });
    vi.stubGlobal("fetch", fetchMock);

    let burnerFunded = false;
    vi.spyOn(Connection.prototype, "getMultipleAccountsInfo").mockResolvedValue([null, null, null]);
    vi.spyOn(Connection.prototype, "getMinimumBalanceForRentExemption").mockImplementation(
      async (space: number) => (space + 128) * 2_575,
    );
    vi.spyOn(Connection.prototype, "getAccountInfo").mockResolvedValue(null);
    vi.spyOn(Connection.prototype, "getBalance").mockImplementation(async (pubkey: PublicKey) => {
      if (pubkey.equals(owner.publicKey)) return 2_000_000_000;
      return burnerFunded ? 25_000_000 : 0;
    });
    vi.spyOn(Connection.prototype, "getLatestBlockhash").mockResolvedValue({
      blockhash: "11111111111111111111111111111111",
      lastValidBlockHeight: 999_999,
    });
    const rpcSendSpy = vi
      .spyOn(Connection.prototype, "sendRawTransaction")
      .mockImplementation(async () => {
        burnerFunded = true;
        return "RpcFundingOrSweepSig1111111111111111111111111";
      });
    vi.spyOn(Connection.prototype, "confirmTransaction").mockResolvedValue({
      context: { slot: 1 },
      value: { err: null },
    });

    const chunk1 = makeFakeV1Tx(51);
    const chunk2 = makeFakeV1Tx(52);
    const finalSig = makeFakeV1Tx(53).sig;
    let capturedSpeed: unknown = null;

    mockWriteRow.mockImplementation(
      async (
        writeConn: Connection,
        _signer: Keypair,
        _dbRoot: Uint8Array,
        _feed: Uint8Array,
        _rowJson: string,
        _skipConfirm: boolean,
        _remaining: PublicKey[],
        opts: { speed?: unknown; onProgress?: (pct: number) => void },
      ) => {
        capturedSpeed = opts.speed;
        // SDK calls onProgress(0) before chunks start; 28% session prep label must remain.
        opts.onProgress?.(0);
        const sigs = await Promise.all([
          writeConn.sendRawTransaction(chunk1.raw, { skipPreflight: true }),
          writeConn.sendRawTransaction(chunk2.raw, { skipPreflight: true }),
        ]);
        expect(sigs).toEqual([chunk1.sig, chunk2.sig]);
        opts.onProgress?.(50);
        opts.onProgress?.(100);
        return finalSig;
      },
    );

    const wallet: SolanaWalletAdapter = {
      id: "mock:e2e",
      name: "Mock E2E Wallet",
      icon: null,
      kind: "injected",
      publicKey: owner.publicKey.toBase58(),
      connect: vi.fn(async () => wallet),
      disconnect: vi.fn(async () => {}),
      signMessage: vi.fn(async () => new Uint8Array(64).fill(3)),
      signSerializedTransaction: vi.fn(async (bytes) => bytes),
      signTransactionObject: vi.fn(async <T>(tx: T) => {
        (tx as unknown as Transaction).sign(owner);
        return tx;
      }),
    };

    const encoded: EncodedInscriptionImage = {
      dataUrl: "data:audio/wav;name=weights-music-7.wav;base64,UklGRg==",
      mime: "audio/wav",
      filename: "weights-music-7.wav",
      imageBytes: 44,
      quality: null,
      rowByteLength: 40_000,
      chunks: 12,
    };

    const progressEvents: InscribeProgressEvent[] = [];
    const result = await inscribeImageToProfile({
      wallet,
      encoded,
      rpcUrl,
      onProgress: (event) => progressEvents.push(event),
    });

    expect(result.sig).toBe(finalSig);
    expect(result.links.imageUrl).toBe(`https://gateway.solanainternet.com/media/${finalSig}`);
    expect(capturedSpeed).toEqual(TPU_BLAST_SESSION_SPEED);

    // Chunks coalesced into 1 TPU blast POST; funding + sweep used plain RPC (2 calls, never TPU).
    expect(tpuPosts).toHaveLength(1);
    expect(tpuPosts[0].url).toBe(TPU_BLAST_URL);
    expect(tpuPosts[0].txs).toHaveLength(2);
    expect(rpcSendSpy).toHaveBeenCalledTimes(2);

    // Both gateways notified after inscription.
    expect(notifiedUrls.sort()).toEqual([...GATEWAY_NOTIFY_URLS].sort());
    expect(IQ_PROGRAM_ID).toBe("9KLLchQVJpGkw4jPuUmnvqESdR7mtNCYr3qS4iQLabs");

    // Verify exact ordered 22% -> 24% -> 26% -> 28% -> writing -> sweeping -> notifying progression.
    const milestoneLabels = progressEvents.map((e) => `${e.percent}:${e.label}`);
    expect(milestoneLabels).toEqual([
      "5:Deriving inscription burner (free signature)...",
      "14:Checking live Solana rent and burner status...",
      "22:Approve funding transfer in your wallet...",
      "24:Sending funding transfer...",
      "26:Confirming funding transfer on Solana...",
      "28:Preparing on-chain inscription session...",
      "28:Preparing on-chain inscription session...",
      "57:Writing chunks 1/1...",
      "86:Writing chunks 1/1...",
      "90:Sweeping leftover SOL back to your wallet...",
      "96:Warming IQ profile and gateway caches...",
    ]);
  });
});

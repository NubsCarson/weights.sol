import crypto from "node:crypto";
import fs from "node:fs";
import http from "node:http";
import os from "node:os";
import path from "node:path";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import {
  createSolanaWeightsPlugin,
  downloadVerifiedSolanaModel,
  MODEL_TYPES,
  Sha256MismatchError,
  type IAgentRuntime,
} from "../src/index.js";

const VALID_SIG =
  "5x8M2nQ7rT9wK3vL4pJ6hG8fD2sA1zX9cV7bN6mK4jH3gF2dS1aP9oH8uY7tR6eW5qZ4xC3vB2nM1kL8jH7g";
const BAD_MAGIC_SIG =
  "4w7L1mP6qS8vJ2uK3oH5gF7eD1rZ9yW8bU6aM5nJ3hG2fE1cR8nH7tX6sQ5dV4pY3wB2vA1mK7jG6fE5dC4b";
const MANIFEST_SIG =
  "2aB3cD4eF5gH6iJ7kL8mN9pQ1rS2tU3vW4xY5zA6bC7dE8fG9hJ1kL2mN3pQ4rS5tU6vW7xY8zA9bC1dE2fG";
const TEST_BOARD_PDA = "H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4";
const TEST_INFO_HASH = "1234567890abcdef1234567890abcdef12345678";

// Construct a deterministic synthetic GGUF binary (32 KiB) starting with "GGUF" magic.
const syntheticGguf = Buffer.concat([
  Buffer.from("GGUF", "ascii"),
  crypto.createHash("sha256").update("weights-sol-test-seed").digest(),
  Buffer.alloc(32 * 1024 - 36, 0x2a),
]);
const syntheticSha256 = crypto.createHash("sha256").update(syntheticGguf).digest("hex");
const invalidMagicPayload = Buffer.from("NOT_A_GGUF_FILE_PAYLOAD_1234567890", "ascii");

let server: http.Server;
let gatewayUrl: string;
let rangeHitCount = 0;
let tmpCacheDir: string;

beforeAll(async () => {
  tmpCacheDir = fs.mkdtempSync(path.join(os.tmpdir(), "solana-weights-test-"));

  const manifestJson = JSON.stringify({
    version: 7,
    name: "Synthetic-Test-Q4_K_M.gguf",
    bytes: syntheticGguf.byteLength,
    mime: "application/octet-stream",
    sha256: syntheticSha256,
    sourceSig: VALID_SIG,
    torrent: {
      info_hash: TEST_INFO_HASH,
    },
  });

  server = http.createServer((req, res) => {
    const url = new URL(req.url || "/", "http://127.0.0.1");

    if (url.pathname === `/table/${TEST_BOARD_PDA}/index`) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          tablePda: TEST_BOARD_PDA,
          signatures: [MANIFEST_SIG],
          total: 1,
        }),
      );
      return;
    }

    if (url.pathname === `/data/${MANIFEST_SIG}`) {
      res.writeHead(200, { "Content-Type": "application/json" });
      res.end(
        JSON.stringify({
          signature: MANIFEST_SIG,
          data: Buffer.from(manifestJson, "utf8").toString("base64"),
        }),
      );
      return;
    }

    const serveBuffer = (payload: Buffer) => {
      const range = req.headers.range;
      if (range) {
        const match = /^bytes=(\d+)-(\d+)$/.exec(range);
        if (match) {
          rangeHitCount += 1;
          const start = Number(match[1]);
          const end = Math.min(Number(match[2]), payload.byteLength - 1);
          const slice = payload.subarray(start, end + 1);
          res.writeHead(206, {
            "Content-Type": "application/octet-stream",
            "Accept-Ranges": "bytes",
            "Content-Range": `bytes ${start}-${end}/${payload.byteLength}`,
            "Content-Length": String(slice.byteLength),
          });
          res.end(slice);
          return;
        }
      }
      res.writeHead(200, {
        "Content-Type": "application/octet-stream",
        "Accept-Ranges": "bytes",
        "Content-Length": String(payload.byteLength),
      });
      res.end(payload);
    };

    if (url.pathname === `/media/${VALID_SIG}`) {
      serveBuffer(syntheticGguf);
      return;
    }

    if (url.pathname === `/view/${BAD_MAGIC_SIG}`) {
      serveBuffer(invalidMagicPayload);
      return;
    }

    res.writeHead(404);
    res.end("not found");
  });

  await new Promise<void>((resolve) => {
    server.listen(0, "127.0.0.1", () => resolve());
  });
  const addr = server.address();
  if (!addr || typeof addr === "string") {
    throw new Error("Failed to bind test HTTP server.");
  }
  gatewayUrl = `http://127.0.0.1:${addr.port}`;
});

afterAll(async () => {
  await new Promise<void>((resolve) => server.close(() => resolve()));
  fs.rmSync(tmpCacheDir, { recursive: true, force: true });
});

describe("@weights-sol/plugin-solana-weights", () => {
  it("downloads GGUF over HTTP 206 chunks, verifies SHA-256, and reuses local cache", async () => {
    rangeHitCount = 0;
    const cacheDir = path.join(tmpCacheDir, "case-ok");
    const first = await downloadVerifiedSolanaModel({
      modelSig: VALID_SIG,
      gatewayUrl,
      fallbackGatewayUrl: gatewayUrl,
      expectedSha256: syntheticSha256,
      cacheDir,
      fileName: "Synthetic-Test-Q4_K_M.gguf",
      chunkBytes: 8 * 1024,
    });

    expect(first.fromCache).toBe(false);
    expect(first.sha256).toBe(syntheticSha256);
    expect(first.bytes).toBe(syntheticGguf.byteLength);
    expect(first.rangeRequestsUsed).toBeGreaterThanOrEqual(5);
    expect(rangeHitCount).toBeGreaterThanOrEqual(5);
    expect(fs.existsSync(first.filePath)).toBe(true);

    const second = await downloadVerifiedSolanaModel({
      modelSig: VALID_SIG,
      gatewayUrl,
      expectedSha256: syntheticSha256,
      cacheDir,
      fileName: "Synthetic-Test-Q4_K_M.gguf",
    });
    expect(second.fromCache).toBe(true);
    expect(second.filePath).toBe(first.filePath);
  });

  it("fails closed on SHA-256 mismatch and deletes unverified temp artifacts", async () => {
    const cacheDir = path.join(tmpCacheDir, "case-mismatch");
    await expect(
      downloadVerifiedSolanaModel({
        modelSig: VALID_SIG,
        gatewayUrl,
        fallbackGatewayUrl: gatewayUrl,
        expectedSha256: "0".repeat(64),
        cacheDir,
        fileName: "BadHash.gguf",
        chunkBytes: 16 * 1024,
      }),
    ).rejects.toThrow(Sha256MismatchError);

    expect(fs.existsSync(path.join(cacheDir, "BadHash.gguf"))).toBe(false);
    const leftovers = fs.existsSync(cacheDir) ? fs.readdirSync(cacheDir) : [];
    expect(leftovers).toHaveLength(0);
  });

  it("rejects non-GGUF payloads before writing cache files", async () => {
    const cacheDir = path.join(tmpCacheDir, "case-bad-magic");
    await expect(
      downloadVerifiedSolanaModel({
        modelSig: BAD_MAGIC_SIG,
        gatewayUrl,
        fallbackGatewayUrl: gatewayUrl,
        cacheDir,
      }),
    ).rejects.toThrow(/not a valid GGUF binary/i);
  });

  it("falls back automatically from an unreachable primary gateway to fallback gateway", async () => {
    const cacheDir = path.join(tmpCacheDir, "case-fallback");
    const result = await downloadVerifiedSolanaModel({
      modelSig: VALID_SIG,
      gatewayUrl: "http://127.0.0.1:1",
      fallbackGatewayUrl: gatewayUrl,
      expectedSha256: syntheticSha256,
      cacheDir,
      fileName: "Fallback-OK.gguf",
    });
    expect(result.gatewayUsed).toBe(gatewayUrl);
    expect(result.sha256).toBe(syntheticSha256);
  });

  it("resolves Forever Magnet infoHash from on-chain board index and downloads verified GGUF", async () => {
    const cacheDir = path.join(tmpCacheDir, "case-infohash");
    const result = await downloadVerifiedSolanaModel({
      infoHash: TEST_INFO_HASH,
      gatewayUrl,
      fallbackGatewayUrl: gatewayUrl,
      boardPda: TEST_BOARD_PDA,
      cacheDir,
    });
    expect(result.sourceSig).toBe(VALID_SIG);
    expect(result.sha256).toBe(syntheticSha256);
    expect(path.basename(result.filePath)).toBe("Synthetic-Test-Q4_K_M.gguf");
  });

  it("registers TEXT_SMALL and TEXT_LARGE providers on ElizaOS runtime and runs inference", async () => {
    const cacheDir = path.join(tmpCacheDir, "case-plugin");
    const registered: Array<{ modelType: string; provider: string }> = [];
    const seenPaths: string[] = [];

    const plugin = createSolanaWeightsPlugin({
      cacheDir,
      chunkBytes: 16 * 1024,
      adapter: {
        name: "test-local-adapter",
        async generate(modelPath, params) {
          seenPaths.push(modelPath);
          return `local-reply:${params.prompt}`;
        },
      },
    });

    const runtime: IAgentRuntime = {
      getSetting(key) {
        const settings: Record<string, string> = {
          SOLANA_MODEL_SIG: VALID_SIG,
          SOLANA_GATEWAY_URL: gatewayUrl,
          SOLANA_FALLBACK_GATEWAY_URL: gatewayUrl,
          SOLANA_MODEL_SHA256: syntheticSha256,
        };
        return settings[key];
      },
      registerModel(modelType, _handler, provider) {
        registered.push({ modelType, provider });
      },
    };

    await plugin.init?.({}, runtime);

    expect(registered).toEqual([
      { modelType: MODEL_TYPES.TEXT_SMALL, provider: "solana-weights" },
      { modelType: MODEL_TYPES.TEXT_LARGE, provider: "solana-weights" },
    ]);

    const smallReply = await plugin.models.TEXT_SMALL(runtime, {
      prompt: "Explain Solana",
    });
    const largeReply = await plugin.models.TEXT_LARGE(runtime, {
      prompt: "Summarize Forever Magnet",
    });

    expect(smallReply).toBe("local-reply:Explain Solana");
    expect(largeReply).toBe("local-reply:Summarize Forever Magnet");
    expect(seenPaths).toHaveLength(2);
    expect(fs.existsSync(seenPaths[0])).toBe(true);
  });
});

import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  buildPromptWithAttachments,
  isAcceptedTextFilename,
} from "../src/attachments.ts";
import {
  createChatThread,
  deleteChatThread,
  deriveChatTitle,
  renameChatThread,
  upsertChatThread,
} from "../src/chat-storage.ts";
import {
  CLIP_BOS_TOKEN_ID,
  CLIP_EOS_TOKEN_ID,
  CLIP_MAX_LENGTH,
  ClipTokenizer,
} from "../src/clip-tokenizer.ts";
import {
  DEFAULT_MAX_TOKENS_THINKING,
  DEFAULT_REASONING_BUDGET_TOKENS,
  ORT_ASYNCIFY_WASM_BYTES,
  ORT_BASIC_WASM_BYTES,
  ORT_BASIC_WASM_SIG,
  ORT_JSPI_WASM_BYTES,
  ORT_JSPI_WASM_SIG,
  ORT_WASM_SIG,
  SDXS_IMAGE_MODEL,
  VERIFIED_MODELS,
  resolveDefaultThreads,
} from "../src/config.ts";
import {
  createDirectSigModel,
  extractBoardRows,
  formatBytes,
  getDeviceCompatibility,
  getForeverMagnetLink,
  isValidSignature,
  mergeCatalogWithBoard,
  parseDeepLinkModel,
  parseForeverMagnetGgufManifest,
  pickCandidateError,
  resolveDirectManifestModel,
  resolveModelUrl,
  supportsBinaryMediaGateway,
} from "../src/forever-magnet.ts";
import {
  ModelProbeHttpError,
  downloadAndVerifyGgufBlob,
  isGgufMagic,
  parseContentRangeTotal,
} from "../src/gguf-verify.ts";
import {
  APP_FEE_LAMPORTS,
  APP_FEE_RECIPIENT,
  ASSOCIATED_TOKEN_PROGRAM_ID,
  IQ_BURNER_DERIVE_MESSAGE,
  IQ_DB_ROOT_LABEL,
  IQ_FEED_TABLE_LABEL,
  IQ_FEED_TABLE_PDA,
  IQ_PROGRAM_ID,
  WEIGHTS_TIER_FREE_RAW,
  WEIGHTS_TIER_HALF_RAW,
  WEIGHTS_TOKEN_MINT,
  WEIGHTS_TOKEN_PROGRAM_ID,
  applyWeightsFeeDiscount,
  buildFeedImageRow,
  buildImageDataUrl,
  buildInscriptionLinks,
  countInscriptionChunks,
  estimateInscriptionCost,
  fetchLiveRentBaseline,
  parseWeightsAtaAccount,
  quoteInscription,
  resolveWeightsFeeDiscount,
} from "../src/iq-inscribe.ts";
import { parseMarkdownBlocks, tokenizeInlineMarkdown } from "../src/markdown.ts";
import {
  IncrementalSha256,
  OnnxStreamSplitter,
  encodeProtobufVarint,
} from "../src/onnx-stream-split.ts";
import { buildCurlLlamaSnippet } from "../src/snippets.ts";
import { DEFAULT_SETTINGS, normalizeSettings, sanitizeHttpUrl } from "../src/settings.ts";
import {
  SOLANA_MAINNET,
  connectSolanaWallet,
  disconnectSolanaWallet,
  encodeBase58,
  formatSol,
  getActiveWallet,
  listSolanaWallets,
  onWalletsChanged,
  registerStandardWallets,
  restoreSolanaWallet,
  shortenSolanaAddress,
  type WalletStandardWallet,
} from "../src/solana-wallets.ts";
import {
  estimateTokenCount,
  finalizeAssistantOutput,
  parseThinkOutput,
} from "../src/thinking.ts";
import {
  SDXS_SIGMA,
  SdxsImageEngine,
  WORKER_TEARDOWN_YIELD_MS,
  computeSdxsEulerStep,
  generateGaussianLatents,
  nchwFloatToRgba,
  resolveOrtWasmUrls,
  resolveSdxsAssetUrls,
  shouldUseLowMemoryStaging,
} from "../src/sdxs-engine.ts";
import { cleanTextForVoice } from "../src/voice-engine.ts";
import {
  BrowserWeightEngine,
  isLocalModelRuntimeError,
  resolveWllamaWasmUrls,
} from "../src/wllama-engine.ts";

const SAMPLE_SIG =
  "5x8M2nQ7rT9wK3vL4pJ6hG8fD2sA1zX9cV7bN6mK4jH3gF2dS1aP9oH8uY7tR6eW5qZ4xC3vB2nM1kL8jH7g";
const SAMPLE_SOURCE_SIG =
  "3kL9mN2pQ4rS6tU8vW1xY3zA5bC7dE9fG2hJ4kL6mN8pQ1rS3tU5vW7xY9zA2bC4dE6fG8hJ1kL3mN5pQ7rS";

describe("weights.sol core logic", () => {
  it("classifies mobile vs desktop models at the 350 MiB guardrail", () => {
    expect(getDeviceCompatibility(229_309_376)).toBe("phone-desktop");
    expect(getDeviceCompatibility(350 * 1024 * 1024)).toBe("phone-desktop");
    expect(getDeviceCompatibility(396_705_472)).toBe("desktop-recommended");
    expect(formatBytes(512)).toBe("512 B");
    expect(formatBytes(2048)).toBe("2 KiB");
    expect(formatBytes(31_232)).toBe("30.5 KiB");
    expect(formatBytes(49_356)).toBe("48.2 KiB");
    expect(formatBytes(229_309_376)).toBe("218.7 MiB");
    expect(formatBytes(1_280_835_840)).toBe("1.19 GiB");
  });

  it("parses Forever Magnet v7 .gguf manifests and ignores non-gguf entries including .onnx", () => {
    const ignoredPdf = parseForeverMagnetGgufManifest(SAMPLE_SIG, {
      version: 7,
      name: "readme.pdf",
      bytes: 1234,
      sha256: "a".repeat(64),
      sourceSig: SAMPLE_SOURCE_SIG,
    });
    expect(ignoredPdf).toBeNull();

    const ignoredOnnx = parseForeverMagnetGgufManifest(SAMPLE_SIG, {
      version: 7,
      name: "SDXS-512-DreamShaper-INT8-UNet.onnx",
      bytes: 316_525_533,
      sha256: "a802eb2183e734ed338077e31ba679e69a54eb1e29bb06752fe5d11fef6df08b",
      sourceSig: SAMPLE_SOURCE_SIG,
      category: "models",
    });
    expect(ignoredOnnx).toBeNull();

    const parsed = parseForeverMagnetGgufManifest(SAMPLE_SIG, {
      version: 7,
      name: "Community-Tiny-Q4_K_M.gguf",
      bytes: 180_000_000,
      sha256: "b".repeat(64),
      sourceSig: SAMPLE_SOURCE_SIG,
      summary: "Community test weights",
      torrent: { info_hash: "c".repeat(40) },
    });
    expect(parsed).not.toBeNull();
    expect(parsed?.origin).toBe("community");
    expect(parsed?.verified).toBe(false);
    expect(parsed?.sourceSig).toBe(SAMPLE_SOURCE_SIG);
    expect(parsed?.infoHash).toBe("c".repeat(40));
  });

  it("extracts models and pending signatures from Forever Magnet /rows responses and excludes .onnx rows", () => {
    const onnxBody = Buffer.from(
      JSON.stringify({
        version: 7,
        name: "SDXS-512-DreamShaper-INT8-UNet.onnx",
        bytes: 316_525_533,
        sha256: "a802eb2183e734ed338077e31ba679e69a54eb1e29bb06752fe5d11fef6df08b",
        sourceSig: SAMPLE_SOURCE_SIG,
      }),
      "utf8",
    ).toString("base64");
    const extracted = extractBoardRows({
      rows: [
        {
          signature: SAMPLE_SIG,
          payload: {
            version: 7,
            name: "Community-Board-Q4_K_M.gguf",
            bytes: 190_000_000,
            sha256: "d".repeat(64),
            sourceSig: SAMPLE_SOURCE_SIG,
          },
        },
        {
          __txSignature: SAMPLE_SIG,
          body: onnxBody,
        },
        {
          sig: SAMPLE_SOURCE_SIG,
        },
      ],
    });
    expect(extracted).not.toBeNull();
    expect(extracted?.models).toHaveLength(1);
    expect(extracted?.models[0].name).toBe("Community-Board-Q4_K_M.gguf");
    expect(extracted?.pendingSignatures).toEqual([SAMPLE_SOURCE_SIG]);
    expect(extracted?.totalCount).toBe(3);
  });

  it("binds live on-chain sourceSig onto verified curated models when sha256 matches", () => {
    const lfm = VERIFIED_MODELS[0];
    const onChainMatch = parseForeverMagnetGgufManifest(SAMPLE_SIG, {
      version: 7,
      name: lfm.name,
      bytes: lfm.bytes,
      sha256: lfm.sha256,
      sourceSig: SAMPLE_SOURCE_SIG,
    });
    expect(onChainMatch?.verified).toBe(true);

    const merged = mergeCatalogWithBoard(VERIFIED_MODELS, onChainMatch ? [onChainMatch] : []);
    expect(merged.verified[0].sourceSig).toBe(SAMPLE_SOURCE_SIG);
    expect(merged.community).toHaveLength(0);
  });

  it("supports ?sig= and ?local= deep links cleanly", () => {
    const sigModel = parseDeepLinkModel(`?sig=${SAMPLE_SIG}`, VERIFIED_MODELS);
    expect(sigModel?.sourceSig).toBe(SAMPLE_SIG);
    expect(sigModel?.origin).toBe("direct");

    const localModel = parseDeepLinkModel("?local=LFM2-350M-Q4_K_M.gguf", VERIFIED_MODELS);
    expect(localModel?.id).toBe("lfm2-350m-q4-k-m");
  });

  it("validates GGUF magic bytes and Content-Range totals", () => {
    expect(isGgufMagic(new Uint8Array([0x47, 0x47, 0x55, 0x46, 0x03]))).toBe(true);
    expect(isGgufMagic(new Uint8Array([0x50, 0x4b, 0x03, 0x04]))).toBe(false);
    expect(parseContentRangeTotal("bytes 0-3/229309376")).toBe(229309376);
    expect(parseContentRangeTotal("bytes 0-3/*")).toBeNull();
  });

  it("parses <think> blocks, pre-opened templates, and structured reasoning cleanly", () => {
    const inlineClosed = parseThinkOutput(
      "<think>Check facts about Solana.</think>\nSolana is a fast Layer-1 blockchain.",
    );
    expect(inlineClosed.thinking).toBe("Check facts about Solana.");
    expect(inlineClosed.answer).toBe("Solana is a fast Layer-1 blockchain.");
    expect(inlineClosed.isThinkingOpen).toBe(false);

    const streamingOpen = parseThinkOutput("<think>Reasoning still in progress");
    expect(streamingOpen.thinking).toBe("Reasoning still in progress");
    expect(streamingOpen.answer).toBe("");
    expect(streamingOpen.isThinkingOpen).toBe(true);

    const preOpened = parseThinkOutput("Step 1: define Solana.</think>\nSolana is a high-throughput blockchain.");
    expect(preOpened.thinking).toBe("Step 1: define Solana.");
    expect(preOpened.answer).toBe("Solana is a high-throughput blockchain.");
    expect(preOpened.isThinkingOpen).toBe(false);

    const explicitOnly = parseThinkOutput("", "Only reasoning tokens arrived.");
    expect(explicitOnly.thinking).toBe("Only reasoning tokens arrived.");
    expect(explicitOnly.answer).toBe("");
    expect(estimateTokenCount(explicitOnly.thinking)).toBeGreaterThan(0);

    // Never return empty text if only thinking tokens were produced
    const rescuedFast = finalizeAssistantOutput(explicitOnly, { enableThinking: false });
    expect(rescuedFast.text).toBe("Only reasoning tokens arrived.");

    const rescuedThinking = finalizeAssistantOutput(explicitOnly, { enableThinking: true });
    expect(rescuedThinking.thinking).toBe("Only reasoning tokens arrived.");
    expect(rescuedThinking.text.length).toBeGreaterThan(0);
  });

  it("parses markdown blocks, inline formatting, and HTML fences safely", () => {
    const sample = [
      "## Summary",
      "",
      "Solana uses **Proof of History** and `BPF` programs.",
      "",
      "- Fast finality",
      "- Low fees",
      "",
      "```html",
      "<div>Hello Solana</div>",
      "```",
    ].join("\n");

    const blocks = parseMarkdownBlocks(sample);
    expect(blocks.map((b) => b.type)).toEqual(["heading", "paragraph", "list", "code"]);
    const htmlBlock = blocks.find((b) => b.type === "code" && b.lang === "html");
    expect(htmlBlock && htmlBlock.type === "code" ? htmlBlock.code : "").toBe(
      "<div>Hello Solana</div>",
    );

    const tokens = tokenizeInlineMarkdown("Visit [Solana](https://solana.com) and `code`");
    expect(tokens.some((t) => t.type === "link" && t.href === "https://solana.com")).toBe(true);
    expect(tokens.some((t) => t.type === "code" && t.value === "code")).toBe(true);
  });

  it("manages local chat threads (create, upsert, rename, delete)", () => {
    const first = {
      ...createChatThread("huihui-qwen3.5-0.8b-abliterated-q4-k-m"),
      title: deriveChatTitle("Explain Solana in 1 sentence."),
      messages: [
        {
          id: "u1",
          role: "user" as const,
          content: "Explain Solana in 1 sentence.",
          createdAt: 1,
        },
      ],
    };

    const list1 = upsertChatThread([], first);
    expect(list1).toHaveLength(1);
    expect(list1[0].title).toBe("Explain Solana in 1 sentence.");

    const renamed = renameChatThread(list1, first.id, "Solana summary");
    expect(renamed[0].title).toBe("Solana summary");

    const deleted = deleteChatThread(renamed, first.id);
    expect(deleted).toHaveLength(0);
  });

  it("generates zero-HuggingFace curl and llama.cpp snippets", () => {
    const curl = buildCurlLlamaSnippet(VERIFIED_MODELS[0]);
    expect(curl).toContain("shasum -a 256 -c -");
    expect(curl).toContain("llama-cli -m");
    expect(curl).not.toContain("huggingface");
  });

  it("normalizes and sanitizes persisted gateway and Solana RPC settings", () => {
    expect(sanitizeHttpUrl("https://custom.gateway.example/", DEFAULT_SETTINGS.primaryGateway)).toBe(
      "https://custom.gateway.example",
    );
    expect(sanitizeHttpUrl("http://127.0.0.1:8899", DEFAULT_SETTINGS.solanaRpcUrl)).toBe(
      "http://127.0.0.1:8899",
    );
    expect(sanitizeHttpUrl("http://127.0.0.1:8899/", DEFAULT_SETTINGS.solanaRpcUrl)).toBe(
      "http://127.0.0.1:8899",
    );
    expect(sanitizeHttpUrl("http://localhost:8899", DEFAULT_SETTINGS.solanaRpcUrl)).toBe(
      "http://localhost:8899",
    );
    expect(sanitizeHttpUrl("javascript:alert(1)", DEFAULT_SETTINGS.primaryGateway)).toBe(
      DEFAULT_SETTINGS.primaryGateway,
    );
    expect(sanitizeHttpUrl("ws://127.0.0.1:8900", DEFAULT_SETTINGS.solanaRpcUrl)).toBe(
      DEFAULT_SETTINGS.solanaRpcUrl,
    );
    expect(sanitizeHttpUrl("file:///etc/passwd", DEFAULT_SETTINGS.solanaRpcUrl)).toBe(
      DEFAULT_SETTINGS.solanaRpcUrl,
    );
    expect(sanitizeHttpUrl("data:text/plain,hi", DEFAULT_SETTINGS.solanaRpcUrl)).toBe(
      DEFAULT_SETTINGS.solanaRpcUrl,
    );

    const normalized = normalizeSettings({
      primaryGateway: "https://my-gateway.sol.site/",
      fallbackGateway: "bad-url",
      solanaRpcUrl: "https://my-rpc.example.com/",
      strictSha256: true,
      temperature: 0.8,
      contextSize: 4096,
      maxTokens: 1024,
    });
    expect(normalized.primaryGateway).toBe("https://my-gateway.sol.site");
    expect(normalized.fallbackGateway).toBe(DEFAULT_SETTINGS.fallbackGateway);
    expect(normalized.solanaRpcUrl).toBe("https://my-rpc.example.com");
    expect(normalized.strictSha256).toBe(true);
    expect(normalized.temperature).toBe(0.8);
    expect(normalized.contextSize).toBe(4096);
    expect(normalized.maxTokens).toBe(1024);
  });

  it("gates Thinking support per model and clamps text/code attachments cleanly", () => {
    const lfm = VERIFIED_MODELS.find((m) => m.id === "lfm2-350m-q4-k-m");
    const qwen08b = VERIFIED_MODELS.find((m) => m.id === "huihui-qwen3.5-0.8b-abliterated-q4-k-m");
    expect(lfm?.supportsThinking).toBe(false);
    expect(qwen08b?.supportsThinking).toBe(true);

    expect(isAcceptedTextFilename("notes.md")).toBe(true);
    expect(isAcceptedTextFilename("program.rs")).toBe(true);
    expect(isAcceptedTextFilename("photo.png")).toBe(false);

    const prompt = buildPromptWithAttachments(
      "Summarize this file.",
      [{ id: "1", name: "big.txt", size: 5000, content: "a".repeat(5000) }],
      1024,
    );
    expect(prompt).toContain("File: big.txt");
    expect(prompt).toContain("truncated to fit 1024-token context window");
    expect(prompt).toContain("Summarize this file.");
  });

  it("cleans markdown and code blocks for natural spoken TTS", () => {
    const cleaned = cleanTextForVoice(
      "## Hello\n\nCheck **Solana** (`SOL`) and [weights.sol](https://weights.sol.site).\n```ts\nconsole.log(1);\n```",
    );
    expect(cleaned).toBe(
      "Hello Check Solana (SOL) and weights.sol. I put the code in your chat.",
    );
  });

  it("builds exact Forever Magnet ?id= deep links and /media/ model URLs", () => {
    const baseModel = {
      ...VERIFIED_MODELS[0],
      manifestSig: undefined,
      sourceSig: undefined,
      infoHash: undefined,
    };
    expect(getForeverMagnetLink(baseModel)).toBe("https://forevermagnet.sol.site/");
    expect(getForeverMagnetLink(VERIFIED_MODELS[0])).toBe(
      `https://forevermagnet.sol.site/?id=${VERIFIED_MODELS[0].manifestSig}`,
    );

    expect(
      getForeverMagnetLink({
        ...baseModel,
        infoHash: "ABCDEF1234567890ABCDEF1234567890ABCDEF12",
      }),
    ).toBe("https://forevermagnet.sol.site/?id=abcdef1234567890abcdef1234567890abcdef12");

    expect(
      getForeverMagnetLink({
        ...baseModel,
        sourceSig: SAMPLE_SOURCE_SIG,
        infoHash: "abcdef1234567890abcdef1234567890abcdef12",
      }),
    ).toBe(`https://forevermagnet.sol.site/?id=${SAMPLE_SOURCE_SIG}`);

    expect(
      getForeverMagnetLink({
        ...baseModel,
        manifestSig: SAMPLE_SIG,
        sourceSig: SAMPLE_SOURCE_SIG,
      }),
    ).toBe(`https://forevermagnet.sol.site/?id=${SAMPLE_SIG}`);

    expect(
      resolveModelUrl(
        { ...baseModel, sourceSig: SAMPLE_SOURCE_SIG },
        "https://gateway.solanainternet.com/",
        false,
      ),
    ).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`);

    expect(
      resolveModelUrl(
        { ...baseModel, sourceSig: SAMPLE_SOURCE_SIG },
        "https://gateway.solanainternet.com",
        true,
      ),
    ).toBe(baseModel.localPath);
  });

  it("resolves wllama WASM binaries locally on loopback and via /media/<sig> on non-loopback hosts", () => {
    const localWithSigs = resolveWllamaWasmUrls({
      gateway: "https://gateway.solanainternet.com",
      hostname: "127.0.0.1",
      baseURI: "http://127.0.0.1:4173/",
      wasmSig: SAMPLE_SIG,
      compatWasmSig: SAMPLE_SOURCE_SIG,
    });
    expect(localWithSigs.defaultWasm).toBe("http://127.0.0.1:4173/wasm/wllama.wasm");
    expect(localWithSigs.compatWasm).toBe("http://127.0.0.1:4173/wasm/wllama-compat.wasm");

    const prodEmptySigs = resolveWllamaWasmUrls({
      gateway: "https://gateway.solanainternet.com",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      wasmSig: "",
      compatWasmSig: "",
    });
    expect(prodEmptySigs.defaultWasm).toBe("https://weights.sol.site/wasm/wllama.wasm");
    expect(prodEmptySigs.compatWasm).toBe("https://weights.sol.site/wasm/wllama-compat.wasm");

    const prodWithSigs = resolveWllamaWasmUrls({
      gateway: "https://gateway.solanainternet.com/",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      wasmSig: SAMPLE_SIG,
      compatWasmSig: SAMPLE_SOURCE_SIG,
    });
    expect(prodWithSigs.defaultWasm).toBe(
      `https://gateway.solanainternet.com/media/${SAMPLE_SIG}`,
    );
    expect(prodWithSigs.compatWasm).toBe(
      `https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`,
    );
  });

  it("computes multi-thread defaults and bounded Thinking budgets", () => {
    expect(DEFAULT_REASONING_BUDGET_TOKENS).toBe(256);
    expect(DEFAULT_MAX_TOKENS_THINKING).toBe(768);

    // Desktop threading: floor(cores / 2), clamped to [2, 6]
    expect(resolveDefaultThreads(NaN, false)).toBe(2);
    expect(resolveDefaultThreads(0, false)).toBe(2);
    expect(resolveDefaultThreads(2, false)).toBe(2);
    expect(resolveDefaultThreads(4, false)).toBe(2);
    expect(resolveDefaultThreads(6, false)).toBe(3);
    expect(resolveDefaultThreads(8, false)).toBe(4);
    expect(resolveDefaultThreads(10, false)).toBe(5);
    expect(resolveDefaultThreads(12, false)).toBe(6);
    expect(resolveDefaultThreads(16, false)).toBe(6);

    // Default call with host navigator stays within [2, 6]
    const hostDefault = resolveDefaultThreads();
    expect(hostDefault).toBeGreaterThanOrEqual(2);
    expect(hostDefault).toBeLessThanOrEqual(6);

    // Mobile / touch devices capped at 4 threads
    expect(resolveDefaultThreads(4, true)).toBe(2);
    expect(resolveDefaultThreads(6, true)).toBe(3);
    expect(resolveDefaultThreads(8, true)).toBe(4);
    expect(resolveDefaultThreads(12, true)).toBe(4);
    expect(resolveDefaultThreads(16, true)).toBe(4);
  });

  it("encodes CLIP BPE prompts with BOS, EOS, BPE merges, and 77-token padding", () => {
    const vocab: Record<string, number> = {
      "<|startoftext|>": CLIP_BOS_TOKEN_ID,
      "<|endoftext|>": CLIP_EOS_TOKEN_ID,
      "c": 1,
      "a": 2,
      "t</w>": 3,
      "ca": 4,
      "cat</w>": 5,
      "1</w>": 6,
      "2</w>": 7,
    };
    const merges = ["#version: 0.2", "c a", "ca t</w>"].join("\n");
    const tokenizer = new ClipTokenizer(vocab, merges);

    const ids = tokenizer.encode("  CAT  12 ");
    expect(ids).toBeInstanceOf(BigInt64Array);
    expect(ids.length).toBe(CLIP_MAX_LENGTH);
    expect(Number(ids[0])).toBe(CLIP_BOS_TOKEN_ID);
    expect(Number(ids[1])).toBe(5); // merged "cat</w>"
    expect(Number(ids[2])).toBe(6); // single digit "1</w>"
    expect(Number(ids[3])).toBe(7); // single digit "2</w>"
    expect(Number(ids[4])).toBe(CLIP_EOS_TOKEN_ID);
    expect(Number(ids[76])).toBe(CLIP_EOS_TOKEN_ID);

    // Long prompts truncate cleanly at 75 content tokens + BOS + EOS
    const longIds = tokenizer.encode(Array(100).fill("cat").join(" "));
    expect(Number(longIds[0])).toBe(CLIP_BOS_TOKEN_ID);
    expect(Number(longIds[75])).toBe(5);
    expect(Number(longIds[76])).toBe(CLIP_EOS_TOKEN_ID);
  });

  it("resolves multi-variant ORT WASM runtime URLs (jspi, basic, asyncify) on loopback and remote hosts", () => {
    expect(isValidSignature(ORT_WASM_SIG)).toBe(true);
    expect(isValidSignature(ORT_JSPI_WASM_SIG)).toBe(true);
    expect(isValidSignature(ORT_BASIC_WASM_SIG)).toBe(true);

    // WebGPU + JSPI -> jspi (17 MB) on loopback and remote
    const localJspi = resolveOrtWasmUrls({
      backend: "webgpu",
      hasJspi: true,
      gateway: "https://gateway.solanainternet.com",
      hostname: "127.0.0.1",
      baseURI: "http://127.0.0.1:4173/",
      ortJspiWasmSig: SAMPLE_SIG,
      ortWasmSig: SAMPLE_SOURCE_SIG,
    });
    expect(localJspi.variant).toBe("jspi");
    expect(localJspi.isRemoteWasm).toBe(false);
    expect(localJspi.expectedBytes).toBe(ORT_JSPI_WASM_BYTES);
    expect(localJspi.mjsUrl).toBe("http://127.0.0.1:4173/wasm/ort/ort-wasm-simd-threaded.jspi.mjs");
    expect(localJspi.wasmUrl).toBe("http://127.0.0.1:4173/wasm/ort/ort-wasm-simd-threaded.jspi.wasm");

    const prodJspi = resolveOrtWasmUrls({
      backend: "webgpu",
      hasJspi: true,
      gateway: "https://gateway.solanainternet.com/",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      ortJspiWasmSig: SAMPLE_SIG,
      ortWasmSig: SAMPLE_SOURCE_SIG,
    });
    expect(prodJspi.variant).toBe("jspi");
    expect(prodJspi.isRemoteWasm).toBe(true);
    expect(prodJspi.mjsUrl).toBe("https://weights.sol.site/wasm/ort/ort-wasm-simd-threaded.jspi.mjs");
    expect(prodJspi.wasmUrl).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SIG}`);

    // WebGPU without JSPI -> asyncify (27 MB)
    const prodAsyncify = resolveOrtWasmUrls({
      backend: "webgpu",
      hasJspi: false,
      gateway: "https://gateway.solanainternet.com/",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      ortWasmSig: SAMPLE_SIG,
    });
    expect(prodAsyncify.variant).toBe("asyncify");
    expect(prodAsyncify.isRemoteWasm).toBe(true);
    expect(prodAsyncify.expectedBytes).toBe(ORT_ASYNCIFY_WASM_BYTES);
    expect(prodAsyncify.mjsUrl).toBe(
      "https://weights.sol.site/wasm/ort/ort-wasm-simd-threaded.asyncify.mjs",
    );
    expect(prodAsyncify.wasmUrl).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SIG}`);

    // WASM-only backend -> basic (14 MB)
    const prodBasic = resolveOrtWasmUrls({
      backend: "wasm",
      hasJspi: true,
      gateway: "https://gateway.solanainternet.com",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      ortBasicWasmSig: SAMPLE_SOURCE_SIG,
      ortJspiWasmSig: SAMPLE_SIG,
    });
    expect(prodBasic.variant).toBe("basic");
    expect(prodBasic.isRemoteWasm).toBe(true);
    expect(prodBasic.expectedBytes).toBe(ORT_BASIC_WASM_BYTES);
    expect(prodBasic.mjsUrl).toBe("https://weights.sol.site/wasm/ort/ort-wasm-simd-threaded.mjs");
    expect(prodBasic.wasmUrl).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`);

    // Non-loopback graceful fallback when preferred sig is empty
    const prodJspiMissingSig = resolveOrtWasmUrls({
      backend: "webgpu",
      hasJspi: true,
      gateway: "https://gateway.solanainternet.com",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      ortJspiWasmSig: "",
      ortWasmSig: SAMPLE_SIG,
    });
    expect(prodJspiMissingSig.variant).toBe("asyncify");
    expect(prodJspiMissingSig.isRemoteWasm).toBe(true);
    expect(prodJspiMissingSig.wasmUrl).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SIG}`);

    const prodBasicMissingSig = resolveOrtWasmUrls({
      backend: "wasm",
      hasJspi: false,
      gateway: "https://gateway.solanainternet.com",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      ortBasicWasmSig: "",
      ortJspiWasmSig: "",
      ortWasmSig: SAMPLE_SIG,
    });
    expect(prodBasicMissingSig.variant).toBe("asyncify");
    expect(prodBasicMissingSig.isRemoteWasm).toBe(true);

    // Non-loopback falls back to same-origin local URL when all sigs are empty
    const prodAllEmpty = resolveOrtWasmUrls({
      backend: "webgpu",
      hasJspi: false,
      gateway: "https://gateway.solanainternet.com",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      ortWasmSig: "",
      ortJspiWasmSig: "",
      ortBasicWasmSig: "",
    });
    expect(prodAllEmpty.variant).toBe("asyncify");
    expect(prodAllEmpty.isRemoteWasm).toBe(false);
    expect(prodAllEmpty.wasmUrl).toBe(
      "https://weights.sol.site/wasm/ort/ort-wasm-simd-threaded.asyncify.wasm",
    );
  });

  it("computes incremental JS SHA-256 matching WebCrypto across arbitrary multi-chunk boundaries", async () => {
    const toHex = (buf: ArrayBuffer) =>
      Array.from(new Uint8Array(buf), (b) => b.toString(16).padStart(2, "0")).join("");

    // Empty + exact 55, 56, 63, 64, 65 byte padding boundaries
    for (const len of [0, 1, 55, 56, 63, 64, 65, 128, 1025]) {
      const payload = new Uint8Array(len);
      for (let i = 0; i < len; i += 1) {
        payload[i] = (i * 31 + 17) & 0xff;
      }
      const expected = toHex(await crypto.subtle.digest("SHA-256", payload));
      const hasher = new IncrementalSha256();
      hasher.update(payload);
      expect(hasher.digestHex()).toBe(expected);
      // Idempotent digestHex()
      expect(hasher.digestHex()).toBe(expected);
      expect(hasher.byteLength).toBe(len);
    }

    // Multi-chunk 131 KiB payload fed in irregular prime-sized slices
    const big = new Uint8Array(131_077);
    for (let i = 0; i < big.byteLength; i += 1) {
      big[i] = ((i * 131) ^ (i >>> 5)) & 0xff;
    }
    const expectedBig = toHex(await crypto.subtle.digest("SHA-256", big));
    const chunkedHasher = new IncrementalSha256();
    const sliceSizes = [1, 3, 7, 19, 63, 64, 65, 257, 4093, 16384];
    let offset = 0;
    let idx = 0;
    while (offset < big.byteLength) {
      const step = sliceSizes[idx % sliceSizes.length];
      chunkedHasher.update(big.subarray(offset, Math.min(offset + step, big.byteLength)));
      offset += step;
      idx += 1;
    }
    expect(chunkedHasher.digestHex()).toBe(expectedBig);
    expect(() => chunkedHasher.update(new Uint8Array([1]))).toThrow(/after digestHex/i);
  });

  it("streams ONNX protobuf external-data splitting and JIT QCast+QMul node reordering bit-exactly across any chunk size", () => {
    const enc = new TextEncoder();
    const dec = new TextDecoder("utf-8");
    const concat = (parts: readonly Uint8Array[]) => {
      const total = parts.reduce((acc, p) => acc + p.byteLength, 0);
      const out = new Uint8Array(total);
      let off = 0;
      for (const p of parts) {
        out.set(p, off);
        off += p.byteLength;
      }
      return out;
    };
    const fieldVarint = (num: number, val: number) =>
      concat([encodeProtobufVarint(num * 8), encodeProtobufVarint(val)]);
    const fieldBytes = (num: number, payload: Uint8Array) =>
      concat([encodeProtobufVarint(num * 8 + 2), encodeProtobufVarint(payload.byteLength), payload]);
    const fieldStr = (num: number, text: string) => fieldBytes(num, enc.encode(text));

    const makeNode = (opType: string, name: string, inputs: string[], outputs: string[]) =>
      concat([
        ...inputs.map((inp) => fieldStr(1, inp)),
        ...outputs.map((out) => fieldStr(2, out)),
        fieldStr(3, name),
        fieldStr(4, opType),
      ]);

    const makeTensor = (name: string, dims: number[], dataType: number, rawData: Uint8Array) =>
      concat([
        ...dims.map((d) => fieldVarint(1, d)),
        fieldVarint(2, dataType),
        fieldStr(8, name),
        fieldBytes(9, rawData),
      ]);

    // Build synthetic ModelProto with prepended QCast+QMul pairs and 2 large + 2 small initializers
    const weight0 = new Uint8Array(2048);
    const weight1 = new Uint8Array(3072);
    for (let i = 0; i < weight0.byteLength; i += 1) weight0[i] = (i * 13 + 5) & 0xff;
    for (let i = 0; i < weight1.byteLength; i += 1) weight1[i] = (i * 29 + 3) & 0xff;
    const scale0 = new Uint8Array([0x00, 0x3c, 0x00, 0x3c]); // small < 1024 B
    const scale1 = new Uint8Array([0x00, 0x40, 0x00, 0x40]); // small < 1024 B

    const origNodes = [
      makeNode("Cast", "QCast_0", ["w0__qint8"], ["w0__qcast"]),
      makeNode("Mul", "QMul_0", ["w0__qcast", "w0__qscale"], ["w0__deq"]),
      makeNode("Cast", "QCast_1", ["w1__qint8"], ["w1__qcast"]),
      makeNode("Mul", "QMul_1", ["w1__qcast", "w1__qscale"], ["w1__deq"]),
      makeNode("Add", "PreAdd", ["x", "x"], ["h0"]),
      makeNode("Conv", "Conv_0", ["h0", "w0__deq"], ["h1"]),
      makeNode("Relu", "MidRelu", ["h1"], ["h2"]),
      makeNode("Conv", "Conv_1", ["h2", "w1__deq"], ["h3"]),
      makeNode("Conv", "Conv_1_reuse", ["h3", "w1__deq"], ["y"]),
    ];

    const origInitializers = [
      makeTensor("w0__qint8", [32, 64], 3, weight0),
      makeTensor("w0__qscale", [2], 10, scale0),
      makeTensor("w1__qint8", [48, 64], 3, weight1),
      makeTensor("w1__qscale", [2], 10, scale1),
    ];

    const graphBody = concat([
      ...origNodes.map((n) => fieldBytes(1, n)),
      fieldStr(2, "test_graph"),
      ...origInitializers.map((t) => fieldBytes(5, t)),
    ]);

    const modelBytes = concat([
      fieldVarint(1, 9), // ir_version
      fieldStr(2, "weights-sol-test"), // producer_name
      fieldBytes(7, graphBody), // graph
      fieldBytes(8, fieldVarint(2, 17)), // opset_import
    ]);

    const runWithChunkSize = (chunkSize: number) => {
      const extChunks: Array<{ readonly offset: number; readonly data: Uint8Array }> = [];
      const splitter = new OnnxStreamSplitter({
        externalDataLocation: "abc123-test.data",
        externalSizeThreshold: 1024,
        onExternalDataChunk: (slice, offset) => {
          extChunks.push({ offset, data: new Uint8Array(slice) });
        },
      });
      for (let off = 0; off < modelBytes.byteLength; off += chunkSize) {
        splitter.push(modelBytes.subarray(off, Math.min(off + chunkSize, modelBytes.byteLength)));
      }
      const res = splitter.finish();
      const extBuf = new Uint8Array(res.externalDataBytes);
      for (const c of extChunks) {
        extBuf.set(c.data, c.offset);
      }
      return { res, extBuf };
    };

    const full = runWithChunkSize(modelBytes.byteLength);
    const by1 = runWithChunkSize(1);
    const by7 = runWithChunkSize(7);
    const by257 = runWithChunkSize(257);

    // Byte-for-byte identical across 1-byte, 7-byte, 257-byte, and full-buffer streaming
    expect(Array.from(by1.res.jitOnnxBytes)).toEqual(Array.from(full.res.jitOnnxBytes));
    expect(Array.from(by7.res.jitOnnxBytes)).toEqual(Array.from(full.res.jitOnnxBytes));
    expect(Array.from(by257.res.jitOnnxBytes)).toEqual(Array.from(full.res.jitOnnxBytes));
    expect(Array.from(by1.extBuf)).toEqual(Array.from(full.extBuf));
    expect(Array.from(by7.extBuf)).toEqual(Array.from(full.extBuf));

    expect(full.res.externalizedTensors).toBe(2);
    expect(full.res.totalInitializers).toBe(4);
    expect(full.res.totalNodes).toBe(9);
    expect(full.res.movedCastMulPairs).toBe(2);
    expect(full.res.externalDataBytes).toBe(weight0.byteLength + weight1.byteLength);
    expect(full.res.jitOnnxBytes.byteLength).toBeLessThan(1024);

    // Decode emitted protobuf to verify exact JIT node order and external_data offsets/lengths
    const parseFields = (buf: Uint8Array) => {
      const fields: Array<{ readonly num: number; readonly wire: number; readonly val: number | Uint8Array }> = [];
      let pos = 0;
      const readV = () => {
        let v = 0;
        let m = 1;
        while (pos < buf.byteLength) {
          const b = buf[pos++];
          v += (b & 0x7f) * m;
          if ((b & 0x80) === 0) return v;
          m *= 128;
        }
        throw new Error("EOF");
      };
      while (pos < buf.byteLength) {
        const tag = readV();
        const num = Math.floor(tag / 8);
        const wire = tag & 7;
        if (wire === 0) {
          fields.push({ num, wire, val: readV() });
        } else if (wire === 2) {
          const len = readV();
          fields.push({ num, wire, val: buf.subarray(pos, pos + len) });
          pos += len;
        } else {
          throw new Error(`Unexpected wire ${wire}`);
        }
      }
      return fields;
    };

    const modelFields = parseFields(full.res.jitOnnxBytes);
    expect(modelFields.find((f) => f.num === 1)?.val).toBe(9);
    expect(dec.decode(modelFields.find((f) => f.num === 2)?.val as Uint8Array)).toBe("weights-sol-test");
    const graphBytesOut = modelFields.find((f) => f.num === 7)?.val as Uint8Array;
    const graphFields = parseFields(graphBytesOut);

    const emittedNodeNames = graphFields
      .filter((f) => f.num === 1)
      .map((f) => {
        const nf = parseFields(f.val as Uint8Array);
        return dec.decode(nf.find((x) => x.num === 3)?.val as Uint8Array);
      });
    expect(emittedNodeNames).toEqual([
      "PreAdd",
      "QCast_0",
      "QMul_0",
      "Conv_0",
      "MidRelu",
      "QCast_1",
      "QMul_1",
      "Conv_1",
      "Conv_1_reuse",
    ]);

    const emittedInits = graphFields
      .filter((f) => f.num === 5)
      .map((f) => {
        const tf = parseFields(f.val as Uint8Array);
        const name = dec.decode(tf.find((x) => x.num === 8)?.val as Uint8Array);
        const raw = tf.find((x) => x.num === 9)?.val as Uint8Array | undefined;
        const dataLoc = tf.find((x) => x.num === 14)?.val as number | undefined;
        const extMap: Record<string, string> = {};
        for (const ef of tf.filter((x) => x.num === 13)) {
          const kv = parseFields(ef.val as Uint8Array);
          const k = dec.decode(kv.find((x) => x.num === 1)?.val as Uint8Array);
          const v = dec.decode(kv.find((x) => x.num === 2)?.val as Uint8Array);
          extMap[k] = v;
        }
        return { name, raw, dataLoc, extMap };
      });

    // Verify large weights are EXTERNAL and round-trip bit-exact from extBuf
    const initW0 = emittedInits.find((i) => i.name === "w0__qint8")!;
    const initW1 = emittedInits.find((i) => i.name === "w1__qint8")!;
    const initS0 = emittedInits.find((i) => i.name === "w0__qscale")!;
    expect(initW0.raw).toBeUndefined();
    expect(initW0.dataLoc).toBe(1);
    expect(initW0.extMap).toEqual({ location: "abc123-test.data", offset: "0", length: "2048" });
    expect(Array.from(full.extBuf.subarray(0, 2048))).toEqual(Array.from(weight0));

    expect(initW1.raw).toBeUndefined();
    expect(initW1.dataLoc).toBe(1);
    expect(initW1.extMap).toEqual({ location: "abc123-test.data", offset: "2048", length: "3072" });
    expect(Array.from(full.extBuf.subarray(2048, 5120))).toEqual(Array.from(weight1));

    // Verify small scale tensor stays inline
    expect(initS0.dataLoc).toBeUndefined();
    expect(Array.from(initS0.raw!)).toEqual(Array.from(scale0));
  });

  it("resolves SDXS-512 asset URLs and verifies manifest byte totals and 1-step Euler math", () => {
    expect(isValidSignature(ORT_WASM_SIG)).toBe(true);
    expect(SDXS_IMAGE_MODEL.assets).toHaveLength(5);
    expect(SDXS_IMAGE_MODEL.assets.every((item) => isValidSignature(item.sourceSig))).toBe(true);
    const sumBytes = SDXS_IMAGE_MODEL.assets.reduce((acc, item) => acc + item.bytes, 0);
    expect(sumBytes).toBe(SDXS_IMAGE_MODEL.totalBytes);
    expect(SDXS_IMAGE_MODEL.totalBytes).toBe(444_195_832);

    const sampleAsset = {
      localPath: "./local-models/sdxs/cm_unet.onnx",
      sourceSig: SAMPLE_SOURCE_SIG,
    };
    const localOrder = resolveSdxsAssetUrls(sampleAsset, {
      primaryGateway: "https://gateway.solanainternet.com",
      fallbackGateway: "https://gateway.iqlabs.dev",
      preferLocal: true,
      baseURI: "http://127.0.0.1:4173/",
    });
    expect(localOrder[0]).toBe("http://127.0.0.1:4173/local-models/sdxs/cm_unet.onnx");
    expect(localOrder[1]).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`);

    const prodOrder = resolveSdxsAssetUrls(sampleAsset, {
      primaryGateway: "https://gateway.solanainternet.com/",
      fallbackGateway: "https://gateway.iqlabs.dev/",
      preferLocal: false,
      baseURI: "https://weights.sol.site/",
    });
    expect(prodOrder[0]).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`);
    expect(prodOrder.some((u) => u.includes("gateway.iqlabs.dev/media/"))).toBe(false);

    const customMirrorOrder = resolveSdxsAssetUrls(sampleAsset, {
      primaryGateway: "https://gateway.solanainternet.com/",
      fallbackGateway: "https://mirror.example.com/",
      preferLocal: false,
      baseURI: "https://weights.sol.site/",
    });
    expect(customMirrorOrder[0]).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`);
    expect(customMirrorOrder[1]).toBe(`https://mirror.example.com/media/${SAMPLE_SOURCE_SIG}`);

    const a1 = generateGaussianLatents(16, 42, SDXS_SIGMA);
    const a2 = generateGaussianLatents(16, 42, SDXS_SIGMA);
    const b1 = generateGaussianLatents(16, 43, SDXS_SIGMA);
    expect(Array.from(a1)).toEqual(Array.from(a2));
    expect(Array.from(a1)).not.toEqual(Array.from(b1));
    expect(Array.from(a1).every((v) => Number.isFinite(v))).toBe(true);

    const step = computeSdxsEulerStep(new Float32Array([10, -4]), new Float32Array([0.5, -0.25]), 2);
    expect(Array.from(step)).toEqual([9, -3.5]);

    // 2x1 NCHW image: pixel0=(-1, 0, 1) -> (0, 128, 255, 255); pixel1=(-2, 2, 0.5) -> clamped (0, 255, 191, 255)
    const rgba = nchwFloatToRgba(new Float32Array([-1, -2, 0, 2, 1, 0.5]), 2, 1);
    expect(Array.from(rgba)).toEqual([0, 128, 255, 255, 0, 255, 191, 255]);
  });

  it("detects mobile and low-RAM devices cleanly for invisible sequential SDXS staging", () => {
    expect(
      shouldUseLowMemoryStaging({
        userAgent:
          "Mozilla/5.0 (iPhone; CPU iPhone OS 18_2 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Mobile/15E148 Safari/604.1",
        deviceMemory: undefined,
        coarsePointer: true,
      }),
    ).toBe(true);

    // iPadOS desktop-class UA still exposes a coarse primary pointer.
    expect(
      shouldUseLowMemoryStaging({
        userAgent:
          "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Safari/605.1.15",
        deviceMemory: undefined,
        coarsePointer: true,
      }),
    ).toBe(true);

    expect(
      shouldUseLowMemoryStaging({
        userAgent:
          "Mozilla/5.0 (Linux; Android 15; Pixel 9) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36",
        deviceMemory: 8,
        coarsePointer: true,
      }),
    ).toBe(true);

    expect(
      shouldUseLowMemoryStaging({
        userAgent: "Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 Chrome/131.0.0.0",
        deviceMemory: 4,
        coarsePointer: false,
      }),
    ).toBe(true);

    expect(
      shouldUseLowMemoryStaging({
        userAgent:
          "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.2 Safari/605.1.15",
        deviceMemory: undefined,
        coarsePointer: false,
      }),
    ).toBe(false);

    expect(
      shouldUseLowMemoryStaging({
        userAgent:
          "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        deviceMemory: 8,
        coarsePointer: false,
      }),
    ).toBe(false);

    expect(
      shouldUseLowMemoryStaging({
        userAgent: "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/131.0.0.0",
        deviceMemory: 0,
        coarsePointer: false,
      }),
    ).toBe(false);
  });

  it("stages CLIP -> release -> UNet -> release -> VAE sequentially on mobile with OPFS reuse and WebGPU fallback", async () => {
    const encoder = new TextEncoder();
    const vocabPayload = encoder.encode(
      JSON.stringify({
        "<|startoftext|>": CLIP_BOS_TOKEN_ID,
        "<|endoftext|>": CLIP_EOS_TOKEN_ID,
        "c": 1,
        "a": 2,
        "t</w>": 3,
        "ca": 4,
        "cat</w>": 5,
      }),
    );
    const mergesPayload = encoder.encode("#version: 0.2\nc a\nca t</w>\n");
    const vaePayload = new Uint8Array([0x01, 0x01, 0x01, 0x01]);
    const textPayload = new Uint8Array([0x02, 0x02, 0x02, 0x02]);
    const unetPayload = new Uint8Array([0x03, 0x03, 0x03, 0x03]);

    const payloadBySuffix: ReadonlyArray<readonly [string, Uint8Array]> = [
      ["vocab.json", vocabPayload],
      ["merges.txt", mergesPayload],
      ["vae_decoder.onnx", vaePayload],
      ["cm_text_encoder.onnx", textPayload],
      ["cm_unet.onnx", unetPayload],
    ];
    const expectedSizeByCacheName = new Map<string, number>();
    for (const asset of SDXS_IMAGE_MODEL.assets) {
      const cacheName = `${asset.sha256.slice(0, 16).toLowerCase()}-${asset.filename}`;
      expectedSizeByCacheName.set(cacheName, asset.bytes);
    }

    const opfsFiles = new Map<string, Uint8Array>();
    const opfsDir = {
      getFileHandle: async (name: string, opts?: { create?: boolean }) => {
        if (!opfsFiles.has(name) && !opts?.create) {
          throw new DOMException("Not found", "NotFoundError");
        }
        return {
          getFile: async () => {
            const stored = opfsFiles.get(name);
            if (!stored) throw new DOMException("Not found", "NotFoundError");
            return {
              size: expectedSizeByCacheName.get(name) ?? stored.byteLength,
              arrayBuffer: async () => stored.slice().buffer,
            };
          },
          createWritable: async () => {
            let written = new Uint8Array(0);
            return {
              write: async (data: Uint8Array) => {
                written = new Uint8Array(data);
              },
              close: async () => {
                opfsFiles.set(name, written);
              },
              abort: async () => {},
            };
          },
        };
      },
      removeEntry: async (name: string) => {
        opfsFiles.delete(name);
      },
    };

    const events: string[] = [];
    let failUnetOnWebgpu = false;
    const tagToName = (bytes: Uint8Array) =>
      bytes[0] === 0x01 ? "vaeDecoder" : bytes[0] === 0x02 ? "textEncoder" : "unet";

    class FakeTensor {
      public readonly type: string;
      public readonly data: Float32Array | BigInt64Array;
      public readonly dims: readonly number[];
      public constructor(
        type: string,
        data: Float32Array | BigInt64Array,
        dims: readonly number[],
      ) {
        this.type = type;
        this.data = data;
        this.dims = dims;
      }
      public dispose(): void {}
    }

    const fakeOrt = {
      env: { wasm: { simd: true, numThreads: 1, wasmPaths: {}, wasmBinary: undefined }, logLevel: "error" },
      Tensor: FakeTensor,
      InferenceSession: {
        create: async (
          bytes: Uint8Array,
          opts: { readonly executionProviders: readonly string[]; readonly graphOptimizationLevel: string },
        ) => {
          const name = tagToName(bytes);
          const backend = opts.executionProviders[0];
          events.push(`create:${name}:${opts.graphOptimizationLevel}:${backend}`);
          if (name === "unet" && backend === "webgpu" && failUnetOnWebgpu) {
            throw new Error("Simulated mobile WebGPU UNet OOM");
          }
          return {
            run: async () => {
              events.push(`run:${name}:${backend}`);
              if (name === "textEncoder") {
                return {
                  last_hidden_state: new FakeTensor("float32", new Float32Array(77 * 4).fill(0.25), [1, 77, 4]),
                };
              }
              if (name === "unet") {
                return {
                  out_sample: new FakeTensor("float32", new Float32Array(4 * 64 * 64).fill(0.1), [1, 4, 64, 64]),
                };
              }
              return {
                image: new FakeTensor("float32", new Float32Array(3 * 512 * 512).fill(0.0), [1, 3, 512, 512]),
              };
            },
            release: async () => {
              events.push(`release:${name}:${backend}`);
            },
          };
        },
      },
    };

    const fetchMock = vi.fn(async (input: string | URL) => {
      const url = String(input);
      const matched = payloadBySuffix.find(([suffix]) => url.endsWith(suffix));
      if (!matched) {
        return new Response("not found", { status: 404 });
      }
      const bytes = matched[1];
      return new Response(bytes.slice().buffer, {
        status: 200,
        headers: { "content-length": String(bytes.byteLength) },
      });
    });

    vi.doMock("onnxruntime-web/webgpu", () => fakeOrt);
    vi.doMock("onnxruntime-web/jspi", () => fakeOrt);
    vi.doMock("onnxruntime-web/wasm", () => fakeOrt);
    vi.stubGlobal("fetch", fetchMock);
    vi.stubGlobal("window", {
      location: { hostname: "127.0.0.1" },
      matchMedia: () => ({ matches: true }),
    });
    vi.stubGlobal("navigator", {
      userAgent:
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_2 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1",
      hardwareConcurrency: 6,
      maxTouchPoints: 5,
      storage: {
        getDirectory: async () => ({
          getDirectoryHandle: async () => opfsDir,
        }),
      },
      gpu: {
        requestAdapter: async () => ({ features: new Set(["shader-f16"]) }),
      },
    });
    vi.stubGlobal("ImageData", class FakeImageData {
      public readonly data: Uint8ClampedArray;
      public readonly width: number;
      public readonly height: number;
      public constructor(data: Uint8ClampedArray, width: number, height: number) {
        this.data = data;
        this.width = width;
        this.height = height;
      }
    });
    vi.stubGlobal("document", {
      baseURI: "http://127.0.0.1:4173/",
      createElement: () => ({
        width: 512,
        height: 512,
        getContext: () => ({ putImageData: () => {} }),
        toBlob: (cb: (b: Blob) => void) => cb(new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type: "image/png" })),
      }),
    });

    try {
      const engine = new SdxsImageEngine();
      const baseOpts = {
        primaryGateway: "https://gateway.solanainternet.com",
        fallbackGateway: "https://gateway.iqlabs.dev",
        preferLocal: true,
        strictSha256: false,
      };

      // Cold mobile load caches all 5 assets in OPFS and only keeps tiny VAE decoder loaded.
      const loaded = await engine.load(baseOpts);
      expect(loaded.backend).toBe("webgpu");
      expect(engine.isLoaded()).toBe(true);
      expect(fetchMock).toHaveBeenCalledTimes(5);
      expect(opfsFiles.size).toBe(5);
      expect(events).toEqual(["create:vaeDecoder:basic:webgpu"]);

      // Generation reads textEncoder + unet strictly from OPFS (0 network fetches) and releases CLIP before UNet.
      events.length = 0;
      fetchMock.mockClear();
      const gen1 = await engine.generate({ ...baseOpts, prompt: "cat", seed: 42 });
      expect(gen1.backend).toBe("webgpu");
      expect(gen1.blob.type).toBe("image/png");
      expect(fetchMock).toHaveBeenCalledTimes(0);
      expect(events).toEqual([
        "create:textEncoder:basic:webgpu",
        "run:textEncoder:webgpu",
        "release:textEncoder:webgpu",
        "create:unet:basic:webgpu",
        "run:unet:webgpu",
        "release:unet:webgpu",
        "run:vaeDecoder:webgpu",
      ]);
      expect(events.indexOf("release:textEncoder:webgpu")).toBeLessThan(
        events.indexOf("create:unet:basic:webgpu"),
      );

      // Mid-inference WebGPU failure falls back cleanly to WASM sequential mode with 0 network bytes.
      events.length = 0;
      failUnetOnWebgpu = true;
      const gen2 = await engine.generate({ ...baseOpts, prompt: "cat", seed: 43 });
      expect(gen2.backend).toBe("wasm");
      expect(fetchMock).toHaveBeenCalledTimes(0);
      expect(events).toEqual([
        "create:textEncoder:basic:webgpu",
        "run:textEncoder:webgpu",
        "release:textEncoder:webgpu",
        "create:unet:basic:webgpu",
        "release:vaeDecoder:webgpu",
        "create:vaeDecoder:basic:wasm",
        "create:textEncoder:basic:wasm",
        "run:textEncoder:wasm",
        "release:textEncoder:wasm",
        "create:unet:basic:wasm",
        "run:unet:wasm",
        "release:unet:wasm",
        "run:vaeDecoder:wasm",
      ]);

      await engine.unload();
      expect(engine.isLoaded()).toBe(false);

      // Desktop environment keeps all 3 sessions hot with graphOptimizationLevel "all" and 0 releases on generate.
      failUnetOnWebgpu = false;
      events.length = 0;
      vi.stubGlobal("window", {
        location: { hostname: "127.0.0.1" },
        matchMedia: () => ({ matches: false }),
      });
      vi.stubGlobal("navigator", {
        userAgent:
          "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        deviceMemory: 8,
        hardwareConcurrency: 10,
        maxTouchPoints: 0,
        storage: {
          getDirectory: async () => ({
            getDirectoryHandle: async () => opfsDir,
          }),
        },
        gpu: {
          requestAdapter: async () => ({ features: new Set(["shader-f16"]) }),
        },
      });
      const desktopEngine = new SdxsImageEngine();
      await desktopEngine.load(baseOpts);
      expect(events).toEqual([
        "create:vaeDecoder:all:webgpu",
        "create:textEncoder:all:webgpu",
        "create:unet:all:webgpu",
      ]);
      events.length = 0;
      const desktopGen = await desktopEngine.generate({ ...baseOpts, prompt: "cat", seed: 44 });
      expect(desktopGen.backend).toBe("webgpu");
      expect(events).toEqual([
        "run:textEncoder:webgpu",
        "run:unet:webgpu",
        "run:vaeDecoder:webgpu",
      ]);
      await desktopEngine.unload();
      expect(desktopEngine.isLoaded()).toBe(false);
    } finally {
      vi.doUnmock("onnxruntime-web/webgpu");
      vi.doUnmock("onnxruntime-web/jspi");
      vi.doUnmock("onnxruntime-web/wasm");
      vi.unstubAllGlobals();
    }
  });

  it("orchestrates ephemeral per-stage Dedicated Web Workers on mobile and terminates each worker after stage completion", async () => {
    const encoder = new TextEncoder();
    const vocabPayload = encoder.encode(
      JSON.stringify({
        "<|startoftext|>": CLIP_BOS_TOKEN_ID,
        "<|endoftext|>": CLIP_EOS_TOKEN_ID,
        "c": 1,
        "a": 2,
        "t</w>": 3,
        "ca": 4,
        "cat</w>": 5,
      }),
    );
    const mergesPayload = encoder.encode("#version: 0.2\nc a\nca t</w>\n");

    const opfsFiles = new Map<string, Uint8Array>();
    const opfsDir = {
      getFileHandle: async (name: string) => {
        const stored = opfsFiles.get(name);
        if (!stored) throw new DOMException("Not found", "NotFoundError");
        return {
          getFile: async () => ({
            size: stored.byteLength,
            text: async () => new TextDecoder("utf-8").decode(stored),
            arrayBuffer: async () => stored.slice().buffer,
          }),
        };
      },
      removeEntry: async (name: string) => {
        opfsFiles.delete(name);
      },
    };

    const workerLog: string[] = [];
    let activeWorkers = 0;
    let maxConcurrentWorkers = 0;
    let failUnetWebgpu = false;

    class FakeStageWorker {
      public onmessage: ((ev: MessageEvent) => void) | null = null;
      public onerror: ((ev: ErrorEvent) => void) | null = null;
      public onmessageerror: (() => void) | null = null;
      private terminated = false;

      public constructor() {
        activeWorkers += 1;
        maxConcurrentWorkers = Math.max(maxConcurrentWorkers, activeWorkers);
      }

      public postMessage(req: Record<string, unknown>): void {
        queueMicrotask(() => {
          if (this.terminated) return;
          if (req.type === "stage-asset") {
            const target = String(req.targetFilename);
            workerLog.push(`stage:${target}:split=${Boolean(req.splitOnnx)}`);
            if (target.endsWith("vocab.json")) {
              opfsFiles.set(target, vocabPayload);
            } else if (target.endsWith("merges.txt")) {
              opfsFiles.set(target, mergesPayload);
            } else {
              opfsFiles.set(target, new Uint8Array([1, 2, 3, 4]));
            }
            this.onmessage?.({
              data: {
                type: "stage-asset-done",
                ok: true,
                fromCache: false,
                bytes: Number(req.expectedBytes) || 4,
              },
            } as MessageEvent);
            return;
          }

          if (req.type === "run-stage") {
            const stage = String(req.stage);
            const backend = String(req.backend);
            const variant = String(req.ortVariant);
            const graphOpt = String(req.graphOpt);
            const hasExt = Boolean(req.extDataPath && req.extDataOpfsName);
            workerLog.push(`run:${stage}:${backend}:${variant}:${graphOpt}:ext=${hasExt}`);

            if (stage === "unet" && backend === "webgpu" && failUnetWebgpu) {
              this.onmessage?.({
                data: { type: "run-stage-done", ok: false, stage, error: "Simulated WebGPU OOM" },
              } as MessageEvent);
              return;
            }

            if (stage === "clip") {
              const out = new Float32Array(77 * 4).fill(0.2);
              this.onmessage?.({
                data: { type: "run-stage-done", ok: true, stage, dims: [1, 77, 4], buffer: out.buffer },
              } as MessageEvent);
            } else if (stage === "unet") {
              const out = new Float32Array(4 * 64 * 64).fill(0.1);
              this.onmessage?.({
                data: { type: "run-stage-done", ok: true, stage, dims: [1, 4, 64, 64], buffer: out.buffer },
              } as MessageEvent);
            } else {
              const out = new Float32Array(3 * 512 * 512).fill(0.0);
              this.onmessage?.({
                data: { type: "run-stage-done", ok: true, stage, dims: [1, 3, 512, 512], buffer: out.buffer },
              } as MessageEvent);
            }
          }
        });
      }

      public terminate(): void {
        if (!this.terminated) {
          this.terminated = true;
          activeWorkers -= 1;
          workerLog.push("terminate");
        }
      }
    }

    vi.stubGlobal("Worker", FakeStageWorker);
    vi.stubGlobal("window", {
      location: { hostname: "127.0.0.1" },
      matchMedia: () => ({ matches: true }),
    });
    vi.stubGlobal("navigator", {
      userAgent:
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1",
      hardwareConcurrency: 6,
      maxTouchPoints: 5,
      storage: {
        getDirectory: async () => ({
          getDirectoryHandle: async () => opfsDir,
        }),
      },
      gpu: {
        requestAdapter: async () => ({ features: new Set(["shader-f16"]) }),
      },
    });
    vi.stubGlobal("ImageData", class FakeImageData {
      public readonly data: Uint8ClampedArray;
      public readonly width: number;
      public readonly height: number;
      public constructor(data: Uint8ClampedArray, width: number, height: number) {
        this.data = data;
        this.width = width;
        this.height = height;
      }
    });
    vi.stubGlobal("document", {
      baseURI: "http://127.0.0.1:4173/",
      createElement: () => ({
        width: 512,
        height: 512,
        getContext: () => ({ putImageData: () => {} }),
        toBlob: (cb: (b: Blob) => void) =>
          cb(new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type: "image/png" })),
      }),
    });

    try {
      const engine = new SdxsImageEngine();
      const opts = {
        primaryGateway: "https://gateway.solanainternet.com",
        fallbackGateway: "https://gateway.iqlabs.dev",
        preferLocal: true,
        strictSha256: true,
      };

      const loadRes = await engine.load(opts);
      expect(loadRes.backend).toBe("webgpu");
      expect(engine.isLoaded()).toBe(true);
      expect(activeWorkers).toBe(0);
      expect(maxConcurrentWorkers).toBe(1);
      expect(workerLog.filter((e) => e.startsWith("stage:"))).toHaveLength(5);
      expect(workerLog.some((e) => e.includes("cm_text_encoder.onnx:split=true"))).toBe(true);
      expect(workerLog.some((e) => e.includes("cm_unet.onnx:split=true"))).toBe(true);
      expect(workerLog.some((e) => e.includes("vae_decoder.onnx:split=false"))).toBe(true);

      // WebGPU 3-stage ephemeral generation (jspi variant, disabled graph opt + externalData for CLIP/UNet, all for VAE)
      workerLog.length = 0;
      const gen1 = await engine.generate({ ...opts, prompt: "cat", seed: 1337 });
      expect(gen1.backend).toBe("webgpu");
      expect(gen1.blob.type).toBe("image/png");
      expect(activeWorkers).toBe(0);
      expect(maxConcurrentWorkers).toBe(1);
      expect(workerLog).toEqual([
        "run:clip:webgpu:jspi:disabled:ext=true",
        "terminate",
        "run:unet:webgpu:jspi:disabled:ext=true",
        "terminate",
        "run:vae:webgpu:jspi:all:ext=false",
        "terminate",
      ]);

      // Mid-inference WebGPU failure falls back cleanly to WASM using the lean basic (14 MB) runtime
      workerLog.length = 0;
      failUnetWebgpu = true;
      const gen2 = await engine.generate({ ...opts, prompt: "cat", seed: 1338 });
      expect(gen2.backend).toBe("wasm");
      expect(activeWorkers).toBe(0);
      expect(workerLog).toEqual([
        "run:clip:webgpu:jspi:disabled:ext=true",
        "terminate",
        "run:unet:webgpu:jspi:disabled:ext=true",
        "terminate",
        "run:clip:wasm:basic:disabled:ext=true",
        "terminate",
        "run:unet:wasm:basic:disabled:ext=true",
        "terminate",
        "run:vae:wasm:basic:all:ext=false",
        "terminate",
      ]);

      await engine.unload();
      expect(engine.isLoaded()).toBe(false);
    } finally {
      vi.unstubAllGlobals();
    }
  }, 15_000);

  it("yields after CLIP and UNet worker termination before spawning the next stage and honors abort during yield", async () => {
    const vocabPayload = new TextEncoder().encode(
      JSON.stringify({ "<|startoftext|>": 49406, "<|endoftext|>": 49407, "cat</w>": 1 }),
    );
    const mergesPayload = new TextEncoder().encode("#version: 0.2\n");
    const opfsFiles = new Map<string, Uint8Array>();

    const opfsDir = {
      getFileHandle: async (name: string) => {
        const data = opfsFiles.get(name);
        if (!data) throw new Error(`ENOENT ${name}`);
        return {
          getFile: async () => ({
            size: data.byteLength,
            text: async () => new TextDecoder("utf-8").decode(data),
            arrayBuffer: async () => data.slice().buffer,
          }),
        };
      },
    };

    const events: string[] = [];

    class TimedFakeStageWorker {
      public onmessage: ((event: MessageEvent) => void) | null = null;
      public onerror: ((event: ErrorEvent) => void) | null = null;
      public onmessageerror: (() => void) | null = null;
      private terminated = false;

      public constructor() {
        events.push("spawn");
      }

      public postMessage(req: Record<string, unknown>): void {
        queueMicrotask(() => {
          if (this.terminated) return;
          if (req.type === "stage-asset") {
            const target = String(req.targetFilename);
            if (target.endsWith("vocab.json")) opfsFiles.set(target, vocabPayload);
            else if (target.endsWith("merges.txt")) opfsFiles.set(target, mergesPayload);
            else opfsFiles.set(target, new Uint8Array([1, 2, 3, 4]));
            this.onmessage?.({
              data: {
                type: "stage-asset-done",
                ok: true,
                fromCache: false,
                bytes: Number(req.expectedBytes) || 4,
              },
            } as MessageEvent);
            return;
          }
          if (req.type === "run-stage") {
            const stage = String(req.stage);
            events.push(`run:${stage}`);
            if (stage === "clip") {
              const out = new Float32Array(77 * 4).fill(0.2);
              this.onmessage?.({
                data: { type: "run-stage-done", ok: true, stage, dims: [1, 77, 4], buffer: out.buffer },
              } as MessageEvent);
            } else if (stage === "unet") {
              const out = new Float32Array(4 * 64 * 64).fill(0.1);
              this.onmessage?.({
                data: { type: "run-stage-done", ok: true, stage, dims: [1, 4, 64, 64], buffer: out.buffer },
              } as MessageEvent);
            } else {
              const out = new Float32Array(3 * 512 * 512).fill(0.0);
              this.onmessage?.({
                data: { type: "run-stage-done", ok: true, stage, dims: [1, 3, 512, 512], buffer: out.buffer },
              } as MessageEvent);
            }
          }
        });
      }

      public terminate(): void {
        if (!this.terminated) {
          this.terminated = true;
          events.push("terminate");
        }
      }
    }

    vi.useFakeTimers();
    vi.stubGlobal("Worker", TimedFakeStageWorker);
    vi.stubGlobal("window", {
      location: { hostname: "127.0.0.1" },
      matchMedia: () => ({ matches: true }),
    });
    vi.stubGlobal("navigator", {
      userAgent:
        "Mozilla/5.0 (iPhone; CPU iPhone OS 18_3 like Mac OS X) AppleWebKit/605.1.15 Mobile/15E148 Safari/604.1",
      hardwareConcurrency: 6,
      maxTouchPoints: 5,
      storage: {
        getDirectory: async () => ({
          getDirectoryHandle: async () => opfsDir,
        }),
      },
      gpu: {
        requestAdapter: async () => ({ features: new Set(["shader-f16"]) }),
      },
    });
    vi.stubGlobal("ImageData", class FakeImageData {
      public readonly data: Uint8ClampedArray;
      public readonly width: number;
      public readonly height: number;
      public constructor(data: Uint8ClampedArray, width: number, height: number) {
        this.data = data;
        this.width = width;
        this.height = height;
      }
    });
    vi.stubGlobal("document", {
      baseURI: "http://127.0.0.1:4173/",
      createElement: () => ({
        width: 512,
        height: 512,
        getContext: () => ({ putImageData: () => {} }),
        toBlob: (cb: (b: Blob) => void) =>
          cb(new Blob([new Uint8Array([0x89, 0x50, 0x4e, 0x47])], { type: "image/png" })),
      }),
    });

    try {
      expect(WORKER_TEARDOWN_YIELD_MS).toBeGreaterThanOrEqual(250);
      const engine = new SdxsImageEngine();
      const opts = {
        primaryGateway: "https://gateway.solanainternet.com",
        fallbackGateway: "https://gateway.iqlabs.dev",
        preferLocal: true,
        strictSha256: true,
      };
      await engine.load(opts);
      events.length = 0;

      // 1. Verify UNet does NOT spawn until WORKER_TEARDOWN_YIELD_MS elapses after CLIP terminates.
      const genPromise = engine.generate({ ...opts, prompt: "cat", seed: 42 });
      await vi.advanceTimersByTimeAsync(WORKER_TEARDOWN_YIELD_MS - 1);
      expect(events).toEqual(["spawn", "run:clip", "terminate"]);

      await vi.advanceTimersByTimeAsync(1);
      await vi.advanceTimersByTimeAsync(WORKER_TEARDOWN_YIELD_MS - 1);
      expect(events).toEqual(["spawn", "run:clip", "terminate", "spawn", "run:unet", "terminate"]);

      await vi.advanceTimersByTimeAsync(1);
      const gen = await genPromise;
      expect(gen.backend).toBe("webgpu");
      expect(events).toEqual([
        "spawn",
        "run:clip",
        "terminate",
        "spawn",
        "run:unet",
        "terminate",
        "spawn",
        "run:vae",
        "terminate",
      ]);

      // 2. Verify AbortSignal cancels immediately during the CLIP teardown yield without spawning UNet.
      events.length = 0;
      const controller = new AbortController();
      const abortedPromise = engine.generate({
        ...opts,
        prompt: "cat",
        seed: 43,
        signal: controller.signal,
      });
      await vi.advanceTimersByTimeAsync(50);
      expect(events).toEqual(["spawn", "run:clip", "terminate"]);
      controller.abort(new DOMException("Cancelled", "AbortError"));
      await expect(abortedPromise).rejects.toMatchObject({ name: "AbortError" });
      await vi.advanceTimersByTimeAsync(WORKER_TEARDOWN_YIELD_MS * 2);
      expect(events).toEqual(["spawn", "run:clip", "terminate"]);
    } finally {
      vi.useRealTimers();
      vi.unstubAllGlobals();
    }
  });
});

describe("IQ profile inscription and Solana wallet layer", () => {
  const SAMPLE_OWNER = encodeBase58(Uint8Array.from({ length: 32 }, (_, i) => i + 1));
  const SAMPLE_OWNER_BYTES = Uint8Array.from({ length: 32 }, (_, i) => i + 1);
  const OTHER_OWNER_BYTES = Uint8Array.from({ length: 32 }, (_, i) => i + 2);

  afterEach(async () => {
    await disconnectSolanaWallet();
    vi.unstubAllGlobals();
  });

  it("formats RFC 2397 ;name= data URLs and global-feed row JSON matching iqlabs.dev", () => {
    expect(IQ_PROGRAM_ID).toBe("9KLLchQVJpGkw4jPuUmnvqESdR7mtNCYr3qS4iQLabs");
    expect(IQ_DB_ROOT_LABEL).toBe("iq6900-codein-feed-v1");
    expect(IQ_FEED_TABLE_LABEL).toBe("global-feed");
    expect(IQ_FEED_TABLE_PDA).toBe("3p1BeC2h2YeR51n4yGp4shv21P6QQ6q6phev2JDN54gA");
    expect(IQ_BURNER_DERIVE_MESSAGE).toBe(
      "IQ6900 code-in burner v1. Sign to unlock your inscription wallet. This costs nothing and never leaves your browser.",
    );

    const sampleWebp = new Uint8Array([0x52, 0x49, 0x46, 0x46, 0x10, 0x00, 0x00, 0x00, 0x57, 0x45, 0x42, 0x50]);
    const webpUrl = buildImageDataUrl(sampleWebp, "image/webp", 424242);
    expect(webpUrl).toMatch(/^data:image\/webp;name=weights-sdxs-424242\.webp;base64,[A-Za-z0-9+/=]+$/);

    const pngUrl = buildImageDataUrl(new Uint8Array([0x89, 0x50, 0x4e, 0x47]), "image/png", 7);
    expect(pngUrl).toMatch(/^data:image\/png;name=weights-sdxs-7\.png;base64,[A-Za-z0-9+/=]+$/);

    const built = buildFeedImageRow(webpUrl, SAMPLE_OWNER);
    expect(JSON.parse(built.json)).toEqual({
      kind: "image",
      body: webpUrl,
      who: SAMPLE_OWNER,
    });
    expect(built.row).toEqual({ kind: "image", body: webpUrl, who: SAMPLE_OWNER });
    expect(built.byteLength).toBe(new TextEncoder().encode(built.json).length);
  });

  it("calculates chunk tiers and live SOL cost for inline, linked-list, session, and returning users", () => {
    expect(countInscriptionChunks(2500)).toBe(1);
    expect(countInscriptionChunks(3600)).toBe(1);
    expect(countInscriptionChunks(3601)).toBe(2);
    expect(countInscriptionChunks(32_400)).toBe(9);
    expect(countInscriptionChunks(32_401)).toBe(10);

    // 1 chunk clearly inline (<= 3000 B): 0.001 SOL protocol fee, 0.002 SOL app fee, 0 session rent
    const inlineReturning = estimateInscriptionCost(2500, {
      accountRent: 0,
      sessionRent: 1_545_120,
      rentMin: 890_880,
    });
    expect(inlineReturning.chunks).toBe(1);
    expect(inlineReturning.method).toBe("inline");
    expect(inlineReturning.protocolFeeLamports).toBe(1_000_000);
    expect(inlineReturning.baseAppFeeLamports).toBe(APP_FEE_LAMPORTS);
    expect(inlineReturning.appFeeLamports).toBe(APP_FEE_LAMPORTS);
    expect(inlineReturning.feeDiscountPercent).toBe(0);
    expect(inlineReturning.sessionRentLamports).toBe(0);
    expect(inlineReturning.initRentLamports).toBe(0);
    expect(inlineReturning.networkLamports).toBe(15_000);
    expect(inlineReturning.estimatedSpentLamports).toBe(3_015_000);
    expect(inlineReturning.cushionLamports).toBe(10_890_880);
    expect(inlineReturning.totalFundingLamports).toBe(13_905_880);

    // 1 chunk near 3600 B cap (> 3000 B): conservatively falls to linked-list 0.003 SOL fee
    const nearCap = estimateInscriptionCost(3200, { accountRent: 0 });
    expect(nearCap.chunks).toBe(1);
    expect(nearCap.method).toBe("linked-list");
    expect(nearCap.protocolFeeLamports).toBe(3_000_000);
    expect(nearCap.sessionRentLamports).toBe(0);

    // 9 chunks linked-list: 0.003 SOL protocol fee, 0.002 SOL app fee, 0 session rent
    const linkedList = estimateInscriptionCost(32_400, {
      accountRent: 0,
      sessionRent: 1_545_120,
      rentMin: 890_880,
    });
    expect(linkedList.chunks).toBe(9);
    expect(linkedList.method).toBe("linked-list");
    expect(linkedList.protocolFeeLamports).toBe(3_000_000);
    expect(linkedList.appFeeLamports).toBe(APP_FEE_LAMPORTS);
    expect(linkedList.sessionRentLamports).toBe(0);
    expect(linkedList.networkLamports).toBe(55_000);
    expect(linkedList.estimatedSpentLamports).toBe(5_055_000);

    // 10+ chunks session: 0.005 SOL protocol fee + 0.002 SOL app fee + live session rent
    const sessionReturning = estimateInscriptionCost(36_001, {
      accountRent: 0,
      sessionRent: 1_545_120,
      rentMin: 890_880,
    });
    expect(sessionReturning.chunks).toBe(11);
    expect(sessionReturning.method).toBe("session");
    expect(sessionReturning.protocolFeeLamports).toBe(5_000_000);
    expect(sessionReturning.appFeeLamports).toBe(APP_FEE_LAMPORTS);
    expect(sessionReturning.sessionRentLamports).toBe(1_545_120);
    expect(sessionReturning.initRentLamports).toBe(0);
    expect(sessionReturning.networkLamports).toBe(65_000);
    expect(sessionReturning.estimatedSpentLamports).toBe(8_610_120);

    // First-time user includes burner account init rent
    const sessionNewUser = estimateInscriptionCost(36_001, {
      accountRent: 69_307_680,
      sessionRent: 1_545_120,
      rentMin: 890_880,
    });
    expect(sessionNewUser.initRentLamports).toBe(69_307_680);
    expect(sessionNewUser.estimatedSpentLamports).toBe(
      sessionReturning.estimatedSpentLamports + 69_307_680,
    );
  });

  it("applies 0% / 50% (100k+) / 100% (1M+) $WEIGHTS app-fee tiers, validates Token-2022 ATA layout, and waives self-recipient fee", async () => {
    expect(APP_FEE_RECIPIENT).toBe("USA8NNstrV9SpjqhGXpnPJNhEJsRF835LbFCZtbb5u7");
    expect(APP_FEE_LAMPORTS).toBe(2_000_000);
    expect(WEIGHTS_TOKEN_MINT).toBe("9vv3fTog9tHyUV14QyxoRf1zT8WaerH7pLfCbYj6pump");
    expect(WEIGHTS_TOKEN_PROGRAM_ID).toBe("TokenzQdBNbLqP5VEhdkAS6EPFLC1PHnBqCXEpPxuEb");
    expect(ASSOCIATED_TOKEN_PROGRAM_ID).toBe("ATokenGPvbdGVxr1b2hvZbsiqW5xWH25efTNsLJA8knL");

    // Tier boundaries
    expect(resolveWeightsFeeDiscount(-10n)).toEqual({
      checked: true,
      rawBalance: 0n,
      uiBalance: 0,
      discountPercent: 0,
    });
    expect(resolveWeightsFeeDiscount(0n).discountPercent).toBe(0);
    expect(resolveWeightsFeeDiscount(WEIGHTS_TIER_HALF_RAW - 1n).discountPercent).toBe(0);
    expect(resolveWeightsFeeDiscount(WEIGHTS_TIER_HALF_RAW)).toEqual({
      checked: true,
      rawBalance: WEIGHTS_TIER_HALF_RAW,
      uiBalance: 100_000,
      discountPercent: 50,
    });
    expect(resolveWeightsFeeDiscount(WEIGHTS_TIER_FREE_RAW - 1n).discountPercent).toBe(50);
    expect(resolveWeightsFeeDiscount(WEIGHTS_TIER_FREE_RAW)).toEqual({
      checked: true,
      rawBalance: WEIGHTS_TIER_FREE_RAW,
      uiBalance: 1_000_000,
      discountPercent: 100,
    });

    // Discounted lamports math
    expect(applyWeightsFeeDiscount(APP_FEE_LAMPORTS, 0)).toBe(2_000_000);
    expect(applyWeightsFeeDiscount(APP_FEE_LAMPORTS, 50)).toBe(1_000_000);
    expect(applyWeightsFeeDiscount(APP_FEE_LAMPORTS, 100)).toBe(0);

    const fullFee = estimateInscriptionCost(2500, {
      accountRent: 0,
      sessionRent: 1_545_120,
      rentMin: 890_880,
      feeDiscountPercent: 0,
    });
    const halfFee = estimateInscriptionCost(2500, {
      accountRent: 0,
      sessionRent: 1_545_120,
      rentMin: 890_880,
      feeDiscountPercent: 50,
    });
    const zeroFee = estimateInscriptionCost(2500, {
      accountRent: 0,
      sessionRent: 1_545_120,
      rentMin: 890_880,
      feeDiscountPercent: 100,
    });
    const selfFee = estimateInscriptionCost(2500, {
      accountRent: 0,
      sessionRent: 1_545_120,
      rentMin: 890_880,
      appFeeLamports: 0,
      feeDiscountPercent: 0,
    });
    expect(halfFee.baseAppFeeLamports).toBe(2_000_000);
    expect(halfFee.appFeeLamports).toBe(1_000_000);
    expect(halfFee.feeDiscountPercent).toBe(50);
    expect(halfFee.estimatedSpentLamports).toBe(fullFee.estimatedSpentLamports - 1_000_000);
    expect(zeroFee.baseAppFeeLamports).toBe(2_000_000);
    expect(zeroFee.appFeeLamports).toBe(0);
    expect(zeroFee.feeDiscountPercent).toBe(100);
    expect(zeroFee.estimatedSpentLamports).toBe(fullFee.estimatedSpentLamports - 2_000_000);
    expect(selfFee.baseAppFeeLamports).toBe(0);
    expect(selfFee.appFeeLamports).toBe(0);
    expect(selfFee.feeDiscountPercent).toBe(0);
    expect(selfFee.estimatedSpentLamports).toBe(zeroFee.estimatedSpentLamports);

    // parseWeightsAtaAccount Token-2022 layout validation + rejection checks
    const web3 = await import("@solana/web3.js");
    const ownerPubkey = new web3.PublicKey(SAMPLE_OWNER);
    const otherPubkey = new web3.PublicKey(OTHER_OWNER_BYTES);
    const token2022Program = new web3.PublicKey(WEIGHTS_TOKEN_PROGRAM_ID);
    const classicTokenProgram = new web3.PublicKey("TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA");
    const weightsMint = new web3.PublicKey(WEIGHTS_TOKEN_MINT);
    const associatedProgram = new web3.PublicKey(ASSOCIATED_TOKEN_PROGRAM_ID);

    const makeAtaBytes = (amount: bigint, opts?: {
      readonly mint?: InstanceType<typeof web3.PublicKey>;
      readonly owner?: InstanceType<typeof web3.PublicKey>;
      readonly state?: number;
      readonly size?: number;
    }) => {
      const buf = new Uint8Array(opts?.size ?? 170);
      buf.set((opts?.mint ?? weightsMint).toBytes(), 0);
      buf.set((opts?.owner ?? ownerPubkey).toBytes(), 32);
      new DataView(buf.buffer, buf.byteOffset, buf.byteLength).setBigUint64(64, amount, true);
      buf[108] = opts?.state ?? 1;
      return buf;
    };

    // Valid 165-byte base layout, extended 170-byte Token-2022 layout, non-zero byteOffset view, and frozen state (2)
    expect(
      parseWeightsAtaAccount(
        { owner: token2022Program, data: makeAtaBytes(WEIGHTS_TIER_HALF_RAW, { size: 165 }) },
        ownerPubkey,
        { web3 },
      ),
    ).toBe(WEIGHTS_TIER_HALF_RAW);

    const extended = makeAtaBytes(WEIGHTS_TIER_FREE_RAW, { size: 170, state: 2 });
    const padded = new Uint8Array(192);
    padded.set(extended, 12);
    expect(
      parseWeightsAtaAccount(
        { owner: token2022Program, data: padded.subarray(12, 12 + 170) },
        ownerPubkey,
        { web3 },
      ),
    ).toBe(WEIGHTS_TIER_FREE_RAW);

    // Rejection cases: null, wrong program owner, wrong mint, wrong wallet owner, uninitialized state, truncated buffer
    expect(parseWeightsAtaAccount(null, ownerPubkey, { web3 })).toBe(0n);
    expect(parseWeightsAtaAccount(undefined, ownerPubkey, { web3 })).toBe(0n);
    expect(
      parseWeightsAtaAccount(
        { owner: classicTokenProgram, data: makeAtaBytes(WEIGHTS_TIER_FREE_RAW) },
        ownerPubkey,
        { web3 },
      ),
    ).toBe(0n);
    expect(
      parseWeightsAtaAccount(
        { owner: token2022Program, data: makeAtaBytes(WEIGHTS_TIER_FREE_RAW, { mint: otherPubkey }) },
        ownerPubkey,
        { web3 },
      ),
    ).toBe(0n);
    expect(
      parseWeightsAtaAccount(
        { owner: token2022Program, data: makeAtaBytes(WEIGHTS_TIER_FREE_RAW, { owner: otherPubkey }) },
        ownerPubkey,
        { web3 },
      ),
    ).toBe(0n);
    expect(
      parseWeightsAtaAccount(
        { owner: token2022Program, data: makeAtaBytes(WEIGHTS_TIER_FREE_RAW, { state: 0 }) },
        ownerPubkey,
        { web3 },
      ),
    ).toBe(0n);
    expect(
      parseWeightsAtaAccount(
        { owner: token2022Program, data: makeAtaBytes(WEIGHTS_TIER_FREE_RAW, { size: 165 }).subarray(0, 164) },
        ownerPubkey,
        { web3 },
      ),
    ).toBe(0n);

    // End-to-end non-indexed quoteInscription checks (0%, 50%, 100%, self-recipient, and RPC failure fallback)
    const [expectedSampleAta] = web3.PublicKey.findProgramAddressSync(
      [ownerPubkey.toBuffer(), token2022Program.toBuffer(), weightsMint.toBuffer()],
      associatedProgram,
    );
    const [expectedRecipientAta] = web3.PublicKey.findProgramAddressSync(
      [new web3.PublicKey(APP_FEE_RECIPIENT).toBuffer(), token2022Program.toBuffer(), weightsMint.toBuffer()],
      associatedProgram,
    );

    const rpcMethods: string[] = [];
    let accountLookupMode: "none" | "half" | "free" | "error" = "none";
    const fetchMock = vi.fn(async (_input: string | URL, init?: RequestInit) => {
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        readonly id?: number;
        readonly method?: string;
        readonly params?: readonly unknown[];
      };
      const method = String(body.method ?? "");
      rpcMethods.push(method);
      if (method === "getMinimumBalanceForRentExemption") {
        const space = Number(body.params?.[0] ?? 0);
        return new Response(
          JSON.stringify({ jsonrpc: "2.0", id: body.id ?? 1, result: (space + 128) * 2_575 }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      if (method === "getAccountInfo") {
        if (accountLookupMode === "error") {
          return new Response(
            JSON.stringify({ jsonrpc: "2.0", id: body.id ?? 1, error: { code: -32000, message: "rpc busy" } }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        const requestedPubkey = String(body.params?.[0] ?? "");
        if (requestedPubkey === expectedRecipientAta.toBase58()) {
          return new Response(
            JSON.stringify({ jsonrpc: "2.0", id: body.id ?? 1, result: { context: { slot: 1 }, value: null } }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        expect(requestedPubkey).toBe(expectedSampleAta.toBase58());
        if (accountLookupMode === "none") {
          return new Response(
            JSON.stringify({ jsonrpc: "2.0", id: body.id ?? 1, result: { context: { slot: 1 }, value: null } }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          );
        }
        const rawAmount = accountLookupMode === "free" ? WEIGHTS_TIER_FREE_RAW : WEIGHTS_TIER_HALF_RAW;
        const dataBase64 = Buffer.from(makeAtaBytes(rawAmount)).toString("base64");
        return new Response(
          JSON.stringify({
            jsonrpc: "2.0",
            id: body.id ?? 1,
            result: {
              context: { slot: 1 },
              value: {
                data: [dataBase64, "base64"],
                executable: false,
                lamports: 2_039_280,
                owner: WEIGHTS_TOKEN_PROGRAM_ID,
                rentEpoch: 0,
              },
            },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        );
      }
      throw new Error(`Unexpected RPC method: ${method}`);
    });
    vi.stubGlobal("fetch", fetchMock);

    const rpcUrl = "https://weights-tiers-rpc.test";
    accountLookupMode = "none";
    const quoteNone = await quoteInscription({ byteLength: 2500, owner: SAMPLE_OWNER, rpcUrl });
    expect(quoteNone.weightsDiscount.checked).toBe(true);
    expect(quoteNone.cost.feeDiscountPercent).toBe(0);
    expect(quoteNone.cost.appFeeLamports).toBe(2_000_000);

    accountLookupMode = "half";
    const quoteHalf = await quoteInscription({ byteLength: 2500, owner: SAMPLE_OWNER, rpcUrl });
    expect(quoteHalf.weightsDiscount.checked).toBe(true);
    expect(quoteHalf.weightsDiscount.uiBalance).toBe(100_000);
    expect(quoteHalf.cost.feeDiscountPercent).toBe(50);
    expect(quoteHalf.cost.appFeeLamports).toBe(1_000_000);

    accountLookupMode = "free";
    const quoteFree = await quoteInscription({ byteLength: 2500, owner: SAMPLE_OWNER, rpcUrl });
    expect(quoteFree.weightsDiscount.checked).toBe(true);
    expect(quoteFree.weightsDiscount.uiBalance).toBe(1_000_000);
    expect(quoteFree.cost.feeDiscountPercent).toBe(100);
    expect(quoteFree.cost.appFeeLamports).toBe(0);

    accountLookupMode = "none";
    const quoteSelf = await quoteInscription({ byteLength: 2500, owner: APP_FEE_RECIPIENT, rpcUrl });
    expect(quoteSelf.cost.baseAppFeeLamports).toBe(0);
    expect(quoteSelf.cost.appFeeLamports).toBe(0);
    expect(quoteSelf.cost.feeDiscountPercent).toBe(0);

    accountLookupMode = "error";
    const quoteErr = await quoteInscription({ byteLength: 2500, owner: SAMPLE_OWNER, rpcUrl });
    expect(quoteErr.weightsDiscount.checked).toBe(false);
    expect(quoteErr.cost.feeDiscountPercent).toBe(0);
    expect(quoteErr.cost.appFeeLamports).toBe(2_000_000);

    // Strictly non-indexed RPC methods only
    expect(rpcMethods).not.toContain("getTokenAccountsByOwner");
    expect(rpcMethods).not.toContain("getParsedTokenAccountsByOwner");
    const inscribeSrc = fs.readFileSync(path.resolve(import.meta.dirname, "../src/iq-inscribe.ts"), "utf8");
    expect(inscribeSrc).not.toMatch(/getTokenAccountsByOwner|getParsedTokenAccountsByOwner/);
  });

  it("builds exact IQ Profile, Board, fast gateway /media/<sig>, NFT, and Solscan links", () => {
    const links = buildInscriptionLinks(SAMPLE_SIG, SAMPLE_OWNER);
    expect(links.profileUrl).toBe(`https://browser.iqlabs.dev/${SAMPLE_OWNER}`);
    expect(links.boardUrl).toBe(`https://iqlabs.dev/?menu=codein&post=${SAMPLE_SIG}`);
    expect(links.imageUrl).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SIG}`);
    expect(links.imageUrl.endsWith(".webp")).toBe(false);
    expect(links.nftUrl).toBe(`https://inscribe.codes/?view=nft&single=${SAMPLE_SIG}`);
    expect(links.solscanUrl).toBe(`https://solscan.io/tx/${SAMPLE_SIG}`);
    expect(shortenSolanaAddress(SAMPLE_OWNER)).toBe(
      `${SAMPLE_OWNER.slice(0, 4)}...${SAMPLE_OWNER.slice(-4)}`,
    );
    expect(formatSol(0)).toBe("0.0000");
    expect(formatSol(10_890_880)).toBe("0.0109");
    expect(formatSol(69_307_680)).toBe("0.0693");
    expect(formatSol(25_641_850)).toBe("0.0256");
  });

  it("fetches live SIMD-0437 Solana rent on pre-connect quote, caches per RPC, supports loopback Surfpool, and falls back when offline", async () => {
    const requestedSpacesByUrl = new Map<string, number[]>();
    let offlineShouldFail = true;

    const fetchMock = vi.fn(async (input: string | URL, init?: RequestInit) => {
      const url = String(input);
      if (url === "https://offline-rent.test" && offlineShouldFail) {
        throw new Error("network unreachable");
      }
      const body = JSON.parse(String(init?.body ?? "{}")) as {
        readonly method?: string;
        readonly params?: readonly number[];
      };
      expect(body.method).toBe("getMinimumBalanceForRentExemption");
      const space = Number(body.params?.[0] ?? 0);
      const list = requestedSpacesByUrl.get(url) ?? [];
      list.push(space);
      requestedSpacesByUrl.set(url, list);

      const lamportsPerByte = url === "http://127.0.0.1:8899" ? 3_000 : 2_575;
      return new Response(
        JSON.stringify({ jsonrpc: "2.0", id: 1, result: (space + 128) * lamportsPerByte }),
        { status: 200, headers: { "Content-Type": "application/json" } },
      );
    });

    vi.stubGlobal("fetch", fetchMock);

    // 1. Live mainnet rate (2575 lamports/byte): ~0.0256 SOL new user init rent, ~0.0006 SOL session rent.
    const live = await fetchLiveRentBaseline("https://live-rent.test/");
    expect(live.isLive).toBe(true);
    expect(live.rentMin).toBe(329_600);
    expect(live.sessionRent).toBe(571_650);
    expect(live.initRent).toBe(25_641_850);
    expect(formatSol(live.initRent)).toBe("0.0256");
    expect(formatSol(live.sessionRent)).toBe("0.0006");
    expect(requestedSpacesByUrl.get("https://live-rent.test")?.sort((a, b) => a - b)).toEqual([
      0, 94, 1146, 4213, 4215,
    ]);

    // 2. Pre-connect quoteInscription reuses the cached baseline for the same RPC (0 extra RPC calls).
    fetchMock.mockClear();
    const quote = await quoteInscription({
      byteLength: 36_001,
      owner: null,
      rpcUrl: "https://live-rent.test",
    });
    expect(fetchMock).toHaveBeenCalledTimes(0);
    expect(quote.burnerChecked).toBe(false);
    expect(quote.cost.initRentLamports).toBe(25_641_850);
    expect(quote.cost.sessionRentLamports).toBe(571_650);
    expect(quote.cost.cushionLamports).toBe(10_329_600);

    // 3. Loopback Surfpool RPC URL is preserved and queried independently with its own cached rate (3000 lamports/byte).
    const surfpoolQuote = await quoteInscription({
      byteLength: 20_000,
      owner: null,
      rpcUrl: "http://127.0.0.1:8899/",
    });
    expect(surfpoolQuote.cost.initRentLamports).toBe(29_874_000);
    expect(surfpoolQuote.cost.sessionRentLamports).toBe(0);
    expect(surfpoolQuote.cost.cushionLamports).toBe(10_384_000);
    expect(requestedSpacesByUrl.has("http://127.0.0.1:8899")).toBe(true);

    // Default RPC cache remains isolated from custom loopback RPC cache.
    fetchMock.mockClear();
    const cachedLiveQuote = await quoteInscription({
      byteLength: 20_000,
      owner: null,
      rpcUrl: "https://live-rent.test",
    });
    expect(fetchMock).toHaveBeenCalledTimes(0);
    expect(cachedLiveQuote.cost.initRentLamports).toBe(25_641_850);

    // 4. Unreachable RPC falls back cleanly to conservative 6960 lamports/byte constants without poisoning cache.
    const fallback = await fetchLiveRentBaseline("https://offline-rent.test");
    expect(fallback.isLive).toBe(false);
    expect(fallback.rentMin).toBe(890_880);
    expect(fallback.sessionRent).toBe(1_545_120);
    expect(fallback.initRent).toBe(69_307_680);
    expect(formatSol(fallback.initRent)).toBe("0.0693");

    offlineShouldFail = false;
    const recovered = await fetchLiveRentBaseline("https://offline-rent.test");
    expect(recovered.isLive).toBe(true);
    expect(recovered.initRent).toBe(25_641_850);
  });

  it("prefers injected Phantom/Backpack, falls back to Wallet Standard, enforces mainnet, and handles disconnect", async () => {
    const storageMap = new Map<string, string>();
    vi.stubGlobal("localStorage", {
      getItem: (k: string) => storageMap.get(k) ?? null,
      setItem: (k: string, v: string) => {
        storageMap.set(k, v);
      },
      removeItem: (k: string) => {
        storageMap.delete(k);
      },
    });

    let phantomConnected = false;
    const injectedPhantom = {
      get publicKey() {
        return phantomConnected ? { toBase58: () => SAMPLE_OWNER, toString: () => SAMPLE_OWNER } : null;
      },
      connect: vi.fn(async () => {
        phantomConnected = true;
      }),
      disconnect: vi.fn(async () => {
        phantomConnected = false;
      }),
      signMessage: vi.fn(async () => ({ signature: new Uint8Array(64).fill(9) })),
      signTransaction: vi.fn(async <T>(tx: T) => tx),
    };

    let backpackConnected = false;
    const injectedBackpack = {
      get publicKey() {
        return backpackConnected ? { toBase58: () => SAMPLE_OWNER, toString: () => SAMPLE_OWNER } : null;
      },
      connect: vi.fn(async () => {
        backpackConnected = true;
      }),
      disconnect: vi.fn(async () => {
        backpackConnected = false;
      }),
      signMessage: vi.fn(async () => new Uint8Array(64).fill(7)),
      signTransaction: vi.fn(async <T>(tx: T) => tx),
    };

    vi.stubGlobal("window", {
      phantom: { solana: injectedPhantom },
      backpack: injectedBackpack,
    });

    const stdPhantom: WalletStandardWallet = {
      name: "Phantom",
      icon: "data:image/svg+xml;base64,PHN2Zz48L3N2Zz4=",
      chains: [SOLANA_MAINNET],
      features: {
        "standard:connect": {
          connect: async () => ({
            accounts: [{ address: SAMPLE_OWNER, publicKey: SAMPLE_OWNER_BYTES, chains: [SOLANA_MAINNET] }],
          }),
        },
      },
    };

    const stdJupiterMainnet: WalletStandardWallet = {
      name: "Jupiter",
      chains: [SOLANA_MAINNET],
      features: {
        "standard:connect": {
          connect: async () => ({
            accounts: [{ address: SAMPLE_OWNER, publicKey: SAMPLE_OWNER_BYTES, chains: [SOLANA_MAINNET] }],
          }),
        },
        "solana:signMessage": {
          signMessage: async () => [{ signature: new Uint8Array(64).fill(3) }],
        },
        "solana:signTransaction": {
          signTransaction: async ({ transaction }: { transaction: Uint8Array }) => [
            { signedTransaction: transaction },
          ],
        },
      },
    };

    const stdDevnetOnly: WalletStandardWallet = {
      name: "DevnetWallet",
      chains: ["solana:devnet"],
      features: {
        "standard:connect": {
          connect: async () => ({
            accounts: [{ address: SAMPLE_OWNER, publicKey: SAMPLE_OWNER_BYTES, chains: ["solana:devnet"] }],
          }),
        },
      },
    };

    const stdMismatchedKey: WalletStandardWallet = {
      name: "BadKeyWallet",
      chains: [SOLANA_MAINNET],
      features: {
        "standard:connect": {
          connect: async () => ({
            accounts: [{ address: SAMPLE_OWNER, publicKey: OTHER_OWNER_BYTES, chains: [SOLANA_MAINNET] }],
          }),
        },
      },
    };

    const changeSpy = vi.fn();
    const unsubChanges = onWalletsChanged(changeSpy);
    const unregister = registerStandardWallets(
      stdPhantom,
      stdJupiterMainnet,
      stdDevnetOnly,
      stdMismatchedKey,
    );

    try {
      expect(changeSpy).toHaveBeenCalledTimes(1);

      const discovered = listSolanaWallets();
      const phantomEntry = discovered.find((w) => w.name === "Phantom");
      const backpackEntry = discovered.find((w) => w.name === "Backpack");
      const jupiterEntry = discovered.find((w) => w.name === "Jupiter");

      // Injected Phantom & Backpack beat Wallet Standard wrappers (and Phantom borrows the standard icon).
      expect(phantomEntry?.id).toBe("inj:Phantom");
      expect(phantomEntry?.kind).toBe("injected");
      expect(phantomEntry?.icon).toBe(stdPhantom.icon);
      expect(backpackEntry?.id).toBe("inj:Backpack");
      expect(backpackEntry?.kind).toBe("injected");
      // Wallet Standard fallback handles non-injected wallets.
      expect(jupiterEntry?.id).toBe("std:Jupiter");
      expect(jupiterEntry?.kind).toBe("standard");

      // Mainnet enforcement and pubkey byte verification on Wallet Standard wallets.
      await expect(connectSolanaWallet("std:DevnetWallet")).rejects.toThrow(/solana:mainnet/i);
      await expect(connectSolanaWallet("std:BadKeyWallet")).rejects.toThrow(/do not match/i);

      // Connect injected Phantom, persist id, disconnect, and verify silent restore stays disconnected.
      const connected = await connectSolanaWallet("inj:Phantom");
      expect(connected.publicKey).toBe(SAMPLE_OWNER);
      expect(getActiveWallet()?.id).toBe("inj:Phantom");
      expect(storageMap.get("weights_sol_wallet_v1")).toBe("inj:Phantom");

      await disconnectSolanaWallet();
      expect(getActiveWallet()).toBeNull();
      expect(injectedPhantom.disconnect).toHaveBeenCalledTimes(1);
      expect(await restoreSolanaWallet()).toBeNull();

      // Wallet Standard connect + signMessage + signSerializedTransaction work without @solana/web3.js.
      const stdConnected = await connectSolanaWallet("std:Jupiter");
      expect(stdConnected.publicKey).toBe(SAMPLE_OWNER);
      const signedMsg = await stdConnected.signMessage(new Uint8Array([1, 2, 3]));
      expect(signedMsg.length).toBe(64);
      const signedTx = await stdConnected.signSerializedTransaction(new Uint8Array([9, 8, 7]));
      expect(Array.from(signedTx)).toEqual([9, 8, 7]);
    } finally {
      unregister();
      unsubChanges();
    }
  });

  it("keeps @solana/web3.js, @iqlabs-official/solana-sdk, and iq-inscribe isolated from eager chunks", () => {
    const rootDir = path.resolve(import.meta.dirname, "..");

    // Static source import check (always enforced, even before vite build).
    const eagerFiles = [
      "src/App.tsx",
      "src/components/MessageView.tsx",
      "src/components/InscribeModal.tsx",
      "src/solana-wallets.ts",
    ];
    for (const rel of eagerFiles) {
      const src = fs.readFileSync(path.join(rootDir, rel), "utf8");
      const staticImportLines = src
        .split("\n")
        .filter((line) => /^\s*import\s+(?!type\b)/.test(line))
        .join("\n");
      expect(staticImportLines).not.toMatch(/@solana\/web3\.js|@iqlabs-official\/solana-sdk|@coral-xyz\/anchor|["']buffer["']|iq-inscribe\.ts/);
    }

    const appSrc = fs.readFileSync(path.join(rootDir, "src/App.tsx"), "utf8");
    const appStaticImports = appSrc
      .split("\n")
      .filter((line) => /^\s*import\s+(?!type\b)/.test(line))
      .join("\n");
    expect(appStaticImports).not.toMatch(/ImageStudio|MusicStudio|sdxs-engine|sd-turbo-engine|upscale-engine|sdxs-stage-worker|onnx-stream-split/);

    // Built bundle verification when dist/assets exists.
    const assetsDir = path.join(rootDir, "dist", "assets");
    if (fs.existsSync(assetsDir)) {
      const files = fs.readdirSync(assetsDir);
      const indexChunks = files.filter((f) => /^index-.*\.js$/.test(f));
      const sdxsEngineChunks = files.filter((f) => /^sdxs-engine-.*\.js$/.test(f));
      const upscaleEngineChunks = files.filter((f) => /^upscale-engine-.*\.js$/.test(f));
      const inscribeModalChunks = files.filter((f) => /^InscribeModal-.*\.js$/.test(f));
      const stageWorkerChunks = files.filter((f) => /^sdxs-stage-worker-.*\.js$/.test(f));
      const upscaleWorkerChunks = files.filter((f) => /^upscale-worker-.*\.js$/.test(f));
      const pocketTtsWorkerChunks = files.filter((f) => /^pocket-tts-worker-.*\.js$/.test(f));
      const visionWorkerChunks = files.filter((f) => /^vision-worker-.*\.js$/.test(f));
      const musicWorkerChunks = files.filter((f) => /^music-worker-.*\.js$/.test(f));
      expect(indexChunks.length).toBeGreaterThan(0);
      expect(sdxsEngineChunks.length).toBeGreaterThan(0);
      expect(upscaleEngineChunks.length).toBeGreaterThan(0);
      expect(inscribeModalChunks.length).toBeGreaterThan(0);
      expect(stageWorkerChunks.length).toBeGreaterThan(0);
      expect(upscaleWorkerChunks.length).toBeGreaterThan(0);
      expect(pocketTtsWorkerChunks.length).toBeGreaterThan(0);
      expect(visionWorkerChunks.length).toBeGreaterThan(0);
      expect(musicWorkerChunks.length).toBeGreaterThan(0);

      for (const file of indexChunks) {
        const content = fs.readFileSync(path.join(assetsDir, file), "utf8");
        expect(content).not.toContain("sdxs-stage-worker");
        expect(content).not.toContain("OnnxStreamSplitter");
        expect(content).not.toContain("ort.jspi");
        expect(content).not.toContain("ort.webgpu");
        expect(content).not.toContain("ort.wasm");
        expect(content).not.toContain("image-studio-shell");
        expect(content).not.toContain("storageBufferCacheMode");
        expect(content).not.toContain("vendor-buffer");
      }

      for (const file of [...indexChunks, ...sdxsEngineChunks, ...upscaleEngineChunks, ...inscribeModalChunks]) {
        const content = fs.readFileSync(path.join(assetsDir, file), "utf8");
        expect(content).not.toContain("@solana/web3.js");
        expect(content).not.toContain("iq6900-codein-feed-v1");
        expect(content).not.toContain("9KLLchQVJpGkw4jPuUmnvqESdR7mtNCYr3qS4iQLabs");
        expect(content).not.toContain("BorshAccountsCoder");
      }
    }
  });

  it("filters gateway.iqlabs.dev out of binary /media fallbacks and preserves primary errors over 415/404 fallbacks", () => {
    expect(supportsBinaryMediaGateway("https://gateway.iqlabs.dev")).toBe(false);
    expect(supportsBinaryMediaGateway("https://gateway.iqlabs.dev/")).toBe(false);
    expect(supportsBinaryMediaGateway("https://GATEWAY.IQLABS.DEV")).toBe(false);
    expect(supportsBinaryMediaGateway("")).toBe(false);
    expect(supportsBinaryMediaGateway("https://gateway.solanainternet.com")).toBe(true);
    expect(supportsBinaryMediaGateway("https://gateway.solanainternet.com/")).toBe(true);
    expect(supportsBinaryMediaGateway("https://custom-mirror.example.com")).toBe(true);

    const primaryOutage = new Error("Model header probe failed with HTTP 503.");
    const fallback415 = new ModelProbeHttpError(415, "https://gateway.iqlabs.dev/media/test");
    const fallback404 = new Error("HTTP 404 fetching local asset");
    expect(pickCandidateError(primaryOutage, fallback415)).toBe(primaryOutage);
    expect(pickCandidateError(primaryOutage, fallback404)).toBe(primaryOutage);

    // Local preview 404 should be replaced by a real gateway error.
    expect(pickCandidateError(fallback404, primaryOutage)).toBe(primaryOutage);
    // Primary 404 should still be preserved over a fallback 415.
    expect(pickCandidateError(fallback404, fallback415)).toBe(fallback404);
  });

  it("falls back from OPFS UnknownError and unavailable OPFS to in-memory Blob loading in BrowserWeightEngine", async () => {
    const ggufBytes = new Uint8Array([0x47, 0x47, 0x55, 0x46, 0x03, 0x00, 0x00, 0x00, 0x2a, 0x2b]);
    const digestSpy = vi.spyOn(crypto.subtle, "digest");

    vi.stubGlobal("document", { baseURI: "https://weights.sol.site/" });
    vi.stubGlobal("window", { location: { hostname: "weights.sol.site" }, innerWidth: 1280 });
    vi.stubGlobal(
      "fetch",
      vi.fn(async (_url: string, init?: RequestInit) => {
        const headers = new Headers(init?.headers);
        if (headers.get("Range") === "bytes=0-3") {
          return new Response(ggufBytes.slice(0, 4), {
            status: 206,
            headers: {
              "content-range": `bytes 0-3/${ggufBytes.byteLength}`,
            },
          });
        }
        return new Response(ggufBytes, {
          status: 200,
          headers: {
            "content-length": String(ggufBytes.byteLength),
          },
        });
      }),
    );

    try {
      // Case 1: OPFS throws WebKit private browsing UnknownError inside loadModelFromUrl.
      let loadedBlobs: Blob[] = [];
      let loadFromUrlCalls = 0;
      const fakeWllama1 = {
        isModelLoaded: () => loadedBlobs.length > 0,
        exit: async () => {
          loadedBlobs = [];
        },
        cacheManager: {
          clear: vi.fn(async () => {}),
        },
        loadModelFromUrl: vi.fn(async () => {
          loadFromUrlCalls += 1;
          throw new DOMException(
            "The operation failed for an unknown transient reason (e.g. out of memory).",
            "UnknownError",
          );
        }),
        loadModel: vi.fn(async (blobs: Blob[]) => {
          loadedBlobs = blobs;
        }),
      };

      const engine1 = new BrowserWeightEngine({
        createInstance: () => fakeWllama1 as unknown as import("@wllama/wllama").Wllama,
        checkOpfsAvailable: async () => true,
      });

      const phases1: string[] = [];
      const res1 = await engine1.loadModel({
        modelKey: "lfm2-350m",
        url: `https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`,
        expectedSha256: "a".repeat(64),
        strictSha256: false,
        onProgress: (ev) => phases1.push(ev.phase),
      });

      expect(loadFromUrlCalls).toBe(1);
      expect(fakeWllama1.loadModel).toHaveBeenCalledTimes(1);
      expect(loadedBlobs).toHaveLength(1);
      expect(loadedBlobs[0].size).toBe(ggufBytes.byteLength);
      expect(res1.verifiedSha256).toBeNull();
      expect(res1.rangeSupported).toBe(true);
      expect(phases1).toContain("downloading");
      expect(phases1).toContain("ready");
      expect(digestSpy).not.toHaveBeenCalled();

      // Case 2: Pre-check reports OPFS unavailable (e.g. navigator.storage.getDirectory rejects).
      let loadedBlobs2: Blob[] = [];
      const fakeWllama2 = {
        isModelLoaded: () => loadedBlobs2.length > 0,
        exit: async () => {
          loadedBlobs2 = [];
        },
        cacheManager: {
          clear: vi.fn(async () => {}),
        },
        loadModelFromUrl: vi.fn(async () => {
          throw new Error("should not be called when OPFS is unavailable");
        }),
        loadModel: vi.fn(async (blobs: Blob[]) => {
          loadedBlobs2 = blobs;
        }),
      };

      const engine2 = new BrowserWeightEngine({
        createInstance: () => fakeWllama2 as unknown as import("@wllama/wllama").Wllama,
        checkOpfsAvailable: async () => false,
      });

      await engine2.loadModel({
        modelKey: "lfm2-350m",
        url: `https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`,
        strictSha256: false,
      });

      expect(fakeWllama2.loadModelFromUrl).not.toHaveBeenCalled();
      expect(fakeWllama2.loadModel).toHaveBeenCalledTimes(1);
      expect(loadedBlobs2[0].size).toBe(ggufBytes.byteLength);

      // Case 3: Quota error clears cache once, retries, then falls back to Blob when OPFS still fails.
      let loadedBlobs3: Blob[] = [];
      const fakeWllama3 = {
        isModelLoaded: () => loadedBlobs3.length > 0,
        exit: async () => {
          loadedBlobs3 = [];
        },
        cacheManager: {
          clear: vi.fn(async () => {}),
        },
        loadModelFromUrl: vi.fn(async () => {
          throw new DOMException("Cannot write past 2000MB, the storage is full", "QuotaExceededError");
        }),
        loadModel: vi.fn(async (blobs: Blob[]) => {
          loadedBlobs3 = blobs;
        }),
      };

      const engine3 = new BrowserWeightEngine({
        createInstance: () => fakeWllama3 as unknown as import("@wllama/wllama").Wllama,
        checkOpfsAvailable: async () => true,
      });

      await engine3.loadModel({
        modelKey: "lfm2-350m",
        url: `https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`,
        strictSha256: false,
      });

      expect(fakeWllama3.cacheManager.clear).toHaveBeenCalledTimes(1);
      expect(fakeWllama3.loadModelFromUrl).toHaveBeenCalledTimes(2);
      expect(fakeWllama3.loadModel).toHaveBeenCalledTimes(1);

      // Case 4: Non-OPFS WASM failure after header verification is tagged as LocalModelRuntimeError.
      const fakeWllama4 = {
        isModelLoaded: () => false,
        exit: async () => {},
        cacheManager: { clear: vi.fn(async () => {}) },
        loadModelFromUrl: vi.fn(async () => {
          throw new Error("WASM runtime abort during model init");
        }),
        loadModel: vi.fn(async () => {}),
      };

      const engine4 = new BrowserWeightEngine({
        createInstance: () => fakeWllama4 as unknown as import("@wllama/wllama").Wllama,
        checkOpfsAvailable: async () => true,
      });

      let caught: unknown = null;
      try {
        await engine4.loadModel({
          modelKey: "lfm2-350m",
          url: `https://gateway.solanainternet.com/media/${SAMPLE_SOURCE_SIG}`,
          strictSha256: false,
        });
      } catch (err) {
        caught = err;
      }
      expect(isLocalModelRuntimeError(caught)).toBe(true);
      expect((caught as Error).message).not.toContain("(ABORT)");
      expect((caught as Error).message).toMatch(/safe CPU mode/i);
      expect(fakeWllama4.cacheManager.clear).toHaveBeenCalledTimes(1);
    } finally {
      digestSpy.mockRestore();
      vi.unstubAllGlobals();
    }
  });

  it("skips SHA-256 hashing in downloadAndVerifyGgufBlob when expectedSha256 is empty while still checking GGUF magic", async () => {
    const digestSpy = vi.spyOn(crypto.subtle, "digest");

    // Split GGUF magic across two tiny chunks to prove chunk-boundary magic verification.
    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url.includes("invalid")) {
          return new Response(new Uint8Array([0x7b, 0x22, 0x65, 0x72, 0x72]), {
            status: 200,
            headers: { "content-length": "5" },
          });
        }
        const stream = new ReadableStream<Uint8Array>({
          start(controller) {
            controller.enqueue(new Uint8Array([0x47, 0x47]));
            controller.enqueue(new Uint8Array([0x55, 0x46, 0x03, 0x00, 0x01, 0x02]));
            controller.close();
          },
        });
        return new Response(stream, {
          status: 200,
          headers: { "content-length": "8" },
        });
      }),
    );

    try {
      const progressCalls: Array<[number, number]> = [];
      const fastResult = await downloadAndVerifyGgufBlob(
        "https://gateway.solanainternet.com/media/valid",
        "",
        (loaded, total) => progressCalls.push([loaded, total]),
      );

      expect(fastResult.bytes).toBe(8);
      expect(fastResult.sha256).toBe("");
      expect(fastResult.blob.size).toBe(8);
      expect(progressCalls).toEqual([
        [2, 8],
        [8, 8],
      ]);
      expect(digestSpy).not.toHaveBeenCalled();

      await expect(
        downloadAndVerifyGgufBlob("https://gateway.solanainternet.com/media/invalid", ""),
      ).rejects.toThrow(/GGUF magic bytes/i);

      // Non-empty expectedSha256 still computes and enforces SHA-256.
      await expect(
        downloadAndVerifyGgufBlob(
          "https://gateway.solanainternet.com/media/valid",
          "0".repeat(64),
        ),
      ).rejects.toThrow(/SHA-256 verification failed/i);
      expect(digestSpy).toHaveBeenCalledTimes(1);
    } finally {
      digestSpy.mockRestore();
      vi.unstubAllGlobals();
    }
  });

  it("resolves direct ?sig=<manifestSig> deep links and Forever Magnet manifests to manifest.sourceSig", async () => {
    // Curated LFM2 manifestSig resolves immediately in parseDeepLinkModel with zero HTTP 415s.
    const lfm2 = VERIFIED_MODELS[0];
    const curatedFromManifest = parseDeepLinkModel(`?sig=${lfm2.manifestSig}`, VERIFIED_MODELS);
    expect(curatedFromManifest?.id).toBe(lfm2.id);
    expect(curatedFromManifest?.sourceSig).toBe(lfm2.sourceSig);
    expect(curatedFromManifest?.manifestSig).toBe(lfm2.manifestSig);

    // Unknown community manifestSig resolves transparently via /data/<sig> to manifest.sourceSig.
    const communityManifest = {
      version: 7,
      name: "TinyTest-120M-Q4_K_M.gguf",
      bytes: 73_400_320,
      sha256: "b".repeat(64),
      sourceSig: SAMPLE_SOURCE_SIG,
    };
    const encodedData = Buffer.from(JSON.stringify(communityManifest), "utf8").toString("base64");

    vi.stubGlobal(
      "fetch",
      vi.fn(async (url: string) => {
        if (url === `https://gateway.solanainternet.com/data/${SAMPLE_SIG}`) {
          return new Response(JSON.stringify({ id: SAMPLE_SIG, data: encodedData }), {
            status: 200,
            headers: { "content-type": "application/json", "content-length": "512" },
          });
        }
        return new Response("Not found", { status: 404 });
      }),
    );

    try {
      const directEntry = createDirectSigModel(SAMPLE_SIG);
      const resolved = await resolveDirectManifestModel(directEntry, [
        "https://gateway.solanainternet.com",
        "https://gateway.iqlabs.dev",
      ]);

      expect(resolved).not.toBeNull();
      expect(resolved?.sourceSig).toBe(SAMPLE_SOURCE_SIG);
      expect(resolved?.manifestSig).toBe(SAMPLE_SIG);
      expect(resolved?.name).toBe("TinyTest-120M-Q4_K_M.gguf");
      expect(resolved?.bytes).toBe(73_400_320);
      expect(resolved?.sha256).toBe("b".repeat(64));
    } finally {
      vi.unstubAllGlobals();
    }
  });
});

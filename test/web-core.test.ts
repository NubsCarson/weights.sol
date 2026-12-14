import { describe, expect, it } from "vitest";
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
  SDXS_IMAGE_MODEL,
  VERIFIED_MODELS,
  resolveDefaultThreads,
} from "../src/config.ts";
import {
  extractBoardRows,
  formatBytes,
  getDeviceCompatibility,
  getForeverMagnetLink,
  mergeCatalogWithBoard,
  parseDeepLinkModel,
  parseForeverMagnetGgufManifest,
  resolveModelUrl,
} from "../src/forever-magnet.ts";
import { isGgufMagic, parseContentRangeTotal } from "../src/gguf-verify.ts";
import { parseMarkdownBlocks, tokenizeInlineMarkdown } from "../src/markdown.ts";
import { buildCurlLlamaSnippet } from "../src/snippets.ts";
import { DEFAULT_SETTINGS, normalizeSettings, sanitizeHttpUrl } from "../src/settings.ts";
import {
  estimateTokenCount,
  finalizeAssistantOutput,
  parseThinkOutput,
} from "../src/thinking.ts";
import {
  SDXS_SIGMA,
  computeSdxsEulerStep,
  generateGaussianLatents,
  nchwFloatToRgba,
  resolveOrtWasmUrls,
  resolveSdxsAssetUrls,
} from "../src/sdxs-engine.ts";
import { cleanTextForVoice } from "../src/voice-engine.ts";
import { resolveWllamaWasmUrls } from "../src/wllama-engine.ts";

const SAMPLE_SIG =
  "5x8M2nQ7rT9wK3vL4pJ6hG8fD2sA1zX9cV7bN6mK4jH3gF2dS1aP9oH8uY7tR6eW5qZ4xC3vB2nM1kL8jH7g";
const SAMPLE_SOURCE_SIG =
  "3kL9mN2pQ4rS6tU8vW1xY3zA5bC7dE9fG2hJ4kL6mN8pQ1rS3tU5vW7xY9zA2bC4dE6fG8hJ1kL3mN5pQ7rS";

describe("weights.sol core logic", () => {
  it("classifies mobile vs desktop models at the 350 MiB guardrail", () => {
    expect(getDeviceCompatibility(229_309_376)).toBe("phone-desktop");
    expect(getDeviceCompatibility(350 * 1024 * 1024)).toBe("phone-desktop");
    expect(getDeviceCompatibility(396_705_472)).toBe("desktop-recommended");
    expect(formatBytes(229_309_376)).toBe("218.7 MiB");
    expect(formatBytes(1_280_835_840)).toBe("1.19 GiB");
  });

  it("parses Forever Magnet v7 .gguf manifests and ignores non-gguf entries", () => {
    const ignored = parseForeverMagnetGgufManifest(SAMPLE_SIG, {
      version: 7,
      name: "readme.pdf",
      bytes: 1234,
      sha256: "a".repeat(64),
      sourceSig: SAMPLE_SOURCE_SIG,
    });
    expect(ignored).toBeNull();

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

  it("extracts models and pending signatures from Forever Magnet /rows responses", () => {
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
          sig: SAMPLE_SOURCE_SIG,
        },
      ],
    });
    expect(extracted).not.toBeNull();
    expect(extracted?.models).toHaveLength(1);
    expect(extracted?.models[0].name).toBe("Community-Board-Q4_K_M.gguf");
    expect(extracted?.pendingSignatures).toEqual([SAMPLE_SOURCE_SIG]);
    expect(extracted?.totalCount).toBe(2);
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
    expect(sanitizeHttpUrl("javascript:alert(1)", DEFAULT_SETTINGS.primaryGateway)).toBe(
      DEFAULT_SETTINGS.primaryGateway,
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

  it("resolves ORT asyncify runtime URLs with same-origin .mjs glue and on-chain .wasm override", () => {
    const loopback = resolveOrtWasmUrls({
      gateway: "https://gateway.solanainternet.com",
      hostname: "127.0.0.1",
      baseURI: "http://127.0.0.1:4173/",
      ortWasmSig: SAMPLE_SIG,
    });
    expect(loopback.isRemoteWasm).toBe(false);
    expect(loopback.mjsUrl).toBe("http://127.0.0.1:4173/wasm/ort/ort-wasm-simd-threaded.asyncify.mjs");
    expect(loopback.wasmUrl).toBe("http://127.0.0.1:4173/wasm/ort/ort-wasm-simd-threaded.asyncify.wasm");

    const prodWithSig = resolveOrtWasmUrls({
      gateway: "https://gateway.solanainternet.com/",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      ortWasmSig: SAMPLE_SIG,
    });
    expect(prodWithSig.isRemoteWasm).toBe(true);
    expect(prodWithSig.mjsUrl).toBe(
      "https://weights.sol.site/wasm/ort/ort-wasm-simd-threaded.asyncify.mjs",
    );
    expect(prodWithSig.wasmUrl).toBe(`https://gateway.solanainternet.com/media/${SAMPLE_SIG}`);

    const prodEmptySig = resolveOrtWasmUrls({
      gateway: "https://gateway.solanainternet.com",
      hostname: "weights.sol.site",
      baseURI: "https://weights.sol.site/",
      ortWasmSig: "",
    });
    expect(prodEmptySig.isRemoteWasm).toBe(false);
    expect(prodEmptySig.wasmUrl).toBe(
      "https://weights.sol.site/wasm/ort/ort-wasm-simd-threaded.asyncify.wasm",
    );
  });

  it("resolves SDXS-512 asset URLs and verifies manifest byte totals and 1-step Euler math", () => {
    expect(SDXS_IMAGE_MODEL.assets).toHaveLength(5);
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
    expect(prodOrder[1]).toBe(`https://gateway.iqlabs.dev/media/${SAMPLE_SOURCE_SIG}`);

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
});

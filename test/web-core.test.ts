import { describe, expect, it } from "vitest";
import { VERIFIED_MODELS } from "../src/config.ts";
import {
  buildCharacterSystemPrompt,
  DEFAULT_ELIZA_CHARACTER,
  extractHtmlFences,
  parseElizaCharacterJson,
} from "../src/eliza.ts";
import {
  formatBytes,
  getDeviceCompatibility,
  mergeCatalogWithBoard,
  parseDeepLinkModel,
  parseForeverMagnetGgufManifest,
} from "../src/forever-magnet.ts";
import { isGgufMagic, parseContentRangeTotal } from "../src/gguf-verify.ts";
import { buildCurlLlamaSnippet, buildElizaPluginSnippet } from "../src/snippets.ts";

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

  it("parses ElizaOS character.json, builds system prompt, and extracts html fences", () => {
    const parsed = parseElizaCharacterJson(JSON.stringify(DEFAULT_ELIZA_CHARACTER));
    const prompt = buildCharacterSystemPrompt(parsed);
    expect(prompt).toContain("Character Name: Eliza");
    expect(prompt).toContain("Style Guidelines:");
    expect(prompt).toContain("Example Dialogue:");

    expect(() => parseElizaCharacterJson('{"bio":["missing name"]}')).toThrow(/name/i);

    const html = extractHtmlFences("Demo:\n```html\n<div>Hello Solana</div>\n```\nDone.");
    expect(html).toEqual(["<div>Hello Solana</div>"]);
  });

  it("generates zero-HuggingFace curl/llama.cpp and ElizaOS plugin snippets", () => {
    const curl = buildCurlLlamaSnippet(VERIFIED_MODELS[0]);
    expect(curl).toContain("shasum -a 256 -c -");
    expect(curl).toContain("llama-cli -m");
    expect(curl).not.toContain("huggingface");

    const eliza = buildElizaPluginSnippet(VERIFIED_MODELS[0]);
    expect(eliza).toContain("SOLANA_MODEL_SIG");
    expect(eliza).toContain("SOLANA_MODEL_SHA256");
    expect(eliza).toContain("solanaWeightsPlugin");
  });
});

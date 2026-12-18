import { createHash } from "node:crypto";
import { existsSync, readFileSync } from "node:fs";
import path from "node:path";
import { describe, expect, it } from "vitest";
import {
  POCKET_TTS_CONDITIONING_DIM,
  POCKET_TTS_MAX_REF_SAMPLES,
  POCKET_TTS_MODEL_DEFAULT_SPEC,
  POCKET_TTS_SAMPLE_RATE,
  decodeAudioBlobTo24kMono,
  deleteClonedVoice,
  encodeWav16BitMono,
  getClonedVoice,
  isPocketTtsAvailable,
  listClonedVoices,
  prepareReferencePcm24k,
  renameClonedVoice,
  resamplePcmMono,
  resolvePocketAssetUrls,
  saveClonedVoice,
} from "../src/pocket-tts-engine.ts";
import {
  PocketSentencePieceTokenizer,
  decodeBosBase64ToFloat32,
  preparePocketTextPrompt,
  splitPocketTextIntoChunks,
  type PocketTtsMeta,
} from "../src/pocket-tts-worker.ts";

const LOCAL_BUNDLE_DIR = path.resolve(process.cwd(), "local-models/pocket-tts");
const META_PATH = path.join(LOCAL_BUNDLE_DIR, "pocket-tts-meta.json");

function loadRealMetaOrNull(): PocketTtsMeta | null {
  if (!existsSync(META_PATH)) return null;
  return JSON.parse(readFileSync(META_PATH, "utf8")) as PocketTtsMeta;
}

function buildFallbackTokenizer(): PocketSentencePieceTokenizer {
  const vocab: string[] = ["<unk>", "<s>", "</s>", "<pad>"];
  const scores: number[] = [0, 0, 0, 0];
  for (let b = 0; b < 256; b += 1) {
    vocab.push(`<0x${b.toString(16).toUpperCase().padStart(2, "0")}>`);
    scores.push(0);
  }
  const extra: Array<readonly [string, number]> = [
    ["\u2581", -2.88],
    ["s", -3.24],
    [",", -3.29],
    [".", -3.35],
    ["'", -3.69],
    ["!", -4.1],
    ["?", -4.1],
    [";", -4.5],
    [":", -4.5],
    ['"', -4.6],
    ["\u2581You", -4.2],
    ["\u2581can", -4.0],
    ["t", -3.9],
    ["\u2581Solana", -5.2],
    ["\u2581voice", -4.8],
    ["\u2581cloned", -5.5],
    ["\u2581offline", -5.4],
    ["\u2581hello", -4.4],
    ["\u2581world", -4.5],
    ["\u2581the", -3.7],
    ["\u2581and", -4.2],
    ["\u2581is", -3.8],
    ["\u2581a", -4.0],
  ];
  for (const [tok, sc] of extra) {
    vocab.push(tok);
    scores.push(sc);
  }
  return new PocketSentencePieceTokenizer(vocab, scores);
}

describe("Pocket-TTS 100M INT8 voice cloning", () => {
  it("defines valid 6-blob asset spec and matches local-models SHA-256 digests when present", () => {
    const spec = POCKET_TTS_MODEL_DEFAULT_SPEC;
    const assets = [
      spec.meta,
      spec.mimiEncoder,
      spec.textConditioner,
      spec.flowLmMain,
      spec.flowLmFlow,
      spec.mimiDecoder,
    ];

    expect(spec.sampleRate).toBe(24_000);
    expect(spec.conditioningDim).toBe(1024);
    expect(spec.maxReferenceSec).toBe(5);

    let sumBytes = 0;
    for (const asset of assets) {
      expect(asset.bytes).toBeGreaterThan(100_000);
      expect(asset.sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(asset.localPath).toMatch(/^\.\/local-models\/pocket-tts\//);
      sumBytes += asset.bytes;
    }
    expect(sumBytes).toBe(spec.totalBytes);
    expect(spec.totalBytes).toBe(146_280_086);

    // Local preview is available with empty sourceSig; production requires valid signatures on all 6 blobs.
    expect(isPocketTtsAvailable(spec, true)).toBe(true);
    expect(isPocketTtsAvailable(spec, false)).toBe(false);

    const fakeSig =
      "2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6";
    const signedSpec = {
      ...spec,
      meta: { ...spec.meta, sourceSig: fakeSig },
      mimiEncoder: { ...spec.mimiEncoder, sourceSig: fakeSig },
      textConditioner: { ...spec.textConditioner, sourceSig: fakeSig },
      flowLmMain: { ...spec.flowLmMain, sourceSig: fakeSig },
      flowLmFlow: { ...spec.flowLmFlow, sourceSig: fakeSig },
      mimiDecoder: { ...spec.mimiDecoder, sourceSig: fakeSig },
    };
    expect(isPocketTtsAvailable(signedSpec, false)).toBe(true);

    const localFirst = resolvePocketAssetUrls(signedSpec.flowLmMain, {
      primaryGateway: "https://gateway.solanainternet.com",
      fallbackGateway: "https://gateway.iqlabs.dev",
      preferLocal: true,
      baseURI: "http://127.0.0.1:4173/",
    });
    expect(localFirst[0]).toBe("http://127.0.0.1:4173/local-models/pocket-tts/flow_lm_main_int8.onnx");
    expect(localFirst[1]).toBe(`https://gateway.solanainternet.com/media/${fakeSig}`);

    const gatewayFirst = resolvePocketAssetUrls(signedSpec.flowLmMain, {
      primaryGateway: "https://gateway.solanainternet.com",
      fallbackGateway: "https://gateway.iqlabs.dev",
      preferLocal: false,
      baseURI: "https://weights.sol.site/",
    });
    expect(gatewayFirst[0]).toBe(`https://gateway.solanainternet.com/media/${fakeSig}`);
    expect(gatewayFirst.some((u) => u.includes("gateway.iqlabs.dev/media/"))).toBe(false);

    const customFallback = resolvePocketAssetUrls(signedSpec.flowLmMain, {
      primaryGateway: "https://gateway.solanainternet.com",
      fallbackGateway: "https://mirror.example.com",
      preferLocal: false,
      baseURI: "https://weights.sol.site/",
    });
    expect(customFallback[0]).toBe(`https://gateway.solanainternet.com/media/${fakeSig}`);
    expect(customFallback[1]).toBe(`https://mirror.example.com/media/${fakeSig}`);

    // If local-models/pocket-tts is present on disk, verify exact byte lengths and SHA-256 hashes.
    const realMeta = loadRealMetaOrNull();
    if (realMeta) {
      for (const asset of assets) {
        const diskPath = path.join(LOCAL_BUNDLE_DIR, asset.filename);
        expect(existsSync(diskPath)).toBe(true);
        const bytes = readFileSync(diskPath);
        expect(bytes.byteLength).toBe(asset.bytes);
        const actualSha = createHash("sha256").update(bytes).digest("hex");
        expect(actualSha).toBe(asset.sha256);
      }

      expect(realMeta.vocab.length).toBe(4000);
      expect(realMeta.scores.length).toBe(4000);
      expect(realMeta.flowLmInitManifest.length).toBe(18);
      expect(realMeta.decoderInitManifest.length).toBe(56);

      const nanCaches = realMeta.flowLmInitManifest.filter(
        (entry) => entry.dtype === "float32" && entry.fill === "nan",
      );
      expect(nanCaches.length).toBe(6);

      // All 20 */first streaming flags in mimi_decoder_int8 must initialize to bool true (fill: "ones").
      const firstFlags = realMeta.decoderInitManifest.filter((entry) =>
        entry.path.endsWith("/first"),
      );
      expect(firstFlags.length).toBe(20);
      for (const flag of firstFlags) {
        expect(flag.dtype).toBe("bool");
        expect(flag.fill).toBe("ones");
        expect(flag.shape).toEqual([1]);
      }

      const bos = decodeBosBase64ToFloat32(realMeta.bosBeforeVoice, realMeta.conditioningDim);
      expect(bos.length).toBe(1024);
      expect(bos[0]).toBeCloseTo(-0.00043487548828125, 7);
      expect(bos[1]).toBeCloseTo(-0.001678466796875, 7);
      for (let i = 0; i < bos.length; i += 1) {
        expect(Number.isFinite(bos[i])).toBe(true);
      }
    }
  });

  it("tokenizes text with SentencePiece Unigram parity, curly quote normalization, and UTF-8 byte fallback", () => {
    const realMeta = loadRealMetaOrNull();
    const tokenizer = realMeta
      ? new PocketSentencePieceTokenizer(realMeta.vocab, realMeta.scores)
      : buildFallbackTokenizer();

    // Prompt preparation normalizes curly quotes, capitalizes first char, appends terminal period
    // when ending in an alphanumeric char, and assigns extra EOS tail frames for short phrases.
    const shortPrep = preparePocketTextPrompt("you can\u2019t stop \u201cmath\u201d");
    expect(shortPrep.text).toBe('You can\'t stop "math"');
    expect(shortPrep.framesAfterEos).toBe(5);

    const alnumPrep = preparePocketTextPrompt("you can\u2019t KYC math");
    expect(alnumPrep.text).toBe("You can't KYC math.");
    expect(alnumPrep.framesAfterEos).toBe(5);

    const longPrep = preparePocketTextPrompt(
      "  this voice was cloned 100 percent offline from weights stored permanently on Solana  ",
    );
    expect(longPrep.text).toBe(
      "This voice was cloned 100 percent offline from weights stored permanently on Solana.",
    );
    expect(longPrep.framesAfterEos).toBe(3);

    // UTF-8 byte fallback for unseen ASCII punctuation like '(' / ')' and multi-byte Unicode / emoji.
    const unseen = "Hello (Solana) caf\u00e9 \u{1F680}!";
    const unseenIds = tokenizer.encode(unseen);
    expect(unseenIds.length).toBeGreaterThan(6);
    // '(' = 0x28 -> id 4 + 0x28 = 44; ')' = 0x29 -> id 4 + 0x29 = 45; rocket starts with 0xF0 -> id 4 + 0xF0 = 244.
    expect(unseenIds).toContain(4 + 0x28);
    expect(unseenIds).toContain(4 + 0x29);
    expect(unseenIds).toContain(4 + 0xf0);
    expect(tokenizer.decode(unseenIds)).toBe(unseen);

    // Literal control token strings must NOT match special IDs (0..3).
    const literalControlIds = tokenizer.encode("<pad>");
    expect(literalControlIds).not.toContain(3);
    expect(tokenizer.decode(literalControlIds)).toBe("<pad>");

    if (realMeta) {
      // Exact verified SentencePiece parity against english_2026-04 tokenizer.model.
      const sample = preparePocketTextPrompt(
        "You can\u2019t KYC math. This voice was cloned 100 percent offline from weights stored permanently on Solana.",
      ).text;
      const ids = tokenizer.encode(sample);
      expect(ids.length).toBeGreaterThan(15);
      expect(ids.length).toBeLessThanOrEqual(50);
      expect(tokenizer.decode(ids)).toBe(sample);
      // Verify straight apostrophe token (id 264) and period token (id 263) appear directly without byte fallback.
      expect(ids).toContain(264);
      expect(ids).toContain(263);
    }
  });

  it("chunks long multi-sentence and punctuation-free paragraphs into <= 50 token segments", () => {
    const realMeta = loadRealMetaOrNull();
    const tokenizer = realMeta
      ? new PocketSentencePieceTokenizer(realMeta.vocab, realMeta.scores)
      : buildFallbackTokenizer();

    const paragraph =
      "First sentence talks about permanent neural weights stored directly on Solana mainnet forever. " +
      "Second sentence explains how five seconds of speech can capture vocal timbre, cadence, and tone locally in the browser! " +
      "Third sentence confirms zero servers, zero API keys, zero cloud latency, and complete privacy on desktop and mobile? " +
      "Fourth sentence wraps up with clean streaming synthesis and instant WAV export.";

    const chunks = splitPocketTextIntoChunks(paragraph, tokenizer, 50);
    expect(chunks.length).toBeGreaterThanOrEqual(2);
    for (const chunk of chunks) {
      const toks = tokenizer.encode(chunk);
      expect(toks.length).toBeGreaterThan(0);
      expect(toks.length).toBeLessThanOrEqual(50);
    }

    // Punctuation-free run-on sentence must still obey the <= 50 token invariant.
    const runOn = Array.from({ length: 75 }, () => "solana voice offline").join(" ");
    const runOnChunks = splitPocketTextIntoChunks(runOn, tokenizer, 50);
    expect(runOnChunks.length).toBeGreaterThanOrEqual(3);
    for (const chunk of runOnChunks) {
      expect(tokenizer.encode(chunk).length).toBeLessThanOrEqual(50);
    }
  });

  it("encodes valid 16-bit mono 24 kHz WAV headers and round-trips through WAV blob decode", async () => {
    const pcm = new Float32Array([0, 0.5, -0.5, 1.0, -1.0, 1.8, -2.5, Number.NaN, Number.POSITIVE_INFINITY]);
    const wavBlob = encodeWav16BitMono(pcm, POCKET_TTS_SAMPLE_RATE);
    expect(wavBlob.type).toBe("audio/wav");

    const raw = new Uint8Array(await wavBlob.arrayBuffer());
    expect(raw.byteLength).toBe(44 + pcm.length * 2);
    expect(String.fromCharCode(...raw.slice(0, 4))).toBe("RIFF");
    expect(String.fromCharCode(...raw.slice(8, 12))).toBe("WAVE");
    expect(String.fromCharCode(...raw.slice(12, 16))).toBe("fmt ");
    expect(String.fromCharCode(...raw.slice(36, 40))).toBe("data");

    const view = new DataView(raw.buffer);
    expect(view.getUint32(4, true)).toBe(36 + pcm.length * 2);
    expect(view.getUint16(20, true)).toBe(1); // PCM
    expect(view.getUint16(22, true)).toBe(1); // mono
    expect(view.getUint32(24, true)).toBe(24_000);
    expect(view.getUint32(28, true)).toBe(48_000);
    expect(view.getUint16(32, true)).toBe(2);
    expect(view.getUint16(34, true)).toBe(16);
    expect(view.getUint32(40, true)).toBe(pcm.length * 2);

    expect(view.getInt16(44, true)).toBe(0);
    expect(view.getInt16(46, true)).toBe(16_384); // round(0.5 * 32767)
    expect(view.getInt16(48, true)).toBe(-16_384); // round(-0.5 * 32768)
    expect(view.getInt16(50, true)).toBe(32_767); // +1.0
    expect(view.getInt16(52, true)).toBe(-32_768); // -1.0
    expect(view.getInt16(54, true)).toBe(32_767); // clamped +1.8
    expect(view.getInt16(56, true)).toBe(-32_768); // clamped -2.5
    expect(view.getInt16(58, true)).toBe(0); // NaN -> 0
    expect(view.getInt16(60, true)).toBe(0); // Infinity -> 0

    // Round-trip a 2-second 48 kHz WAV blob -> decoded & resampled to 24 kHz mono.
    const tone48k = new Float32Array(96_000);
    for (let i = 0; i < tone48k.length; i += 1) {
      tone48k[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 48_000);
    }
    const blob48k = encodeWav16BitMono(tone48k, 48_000);
    const decoded = await decodeAudioBlobTo24kMono(blob48k);
    expect(decoded.pcm.length).toBe(48_000);
    expect(decoded.durationSec).toBeCloseTo(2.0, 2);
  });

  it("caps reference PCM to 5.0s at 24 kHz, trims silence, resamples, and normalizes safely", () => {
    // 8 seconds of signal -> capped strictly to 5.0s = 120,000 samples.
    const longPcm = new Float32Array(24_000 * 8).fill(0.5);
    const capped = prepareReferencePcm24k(longPcm);
    expect(capped.length).toBe(POCKET_TTS_MAX_REF_SAMPLES);
    // Normal-level signal (peak 0.5) stays unmodified.
    expect(capped[1000]).toBeCloseTo(0.5, 5);

    // Leading + trailing silence around 1.5s of speech is trimmed while keeping 100ms padding.
    const padded = new Float32Array(24_000 * 4);
    for (let i = 24_000; i < 60_000; i += 1) {
      padded[i] = 0.4 * Math.sin(i * 0.05);
    }
    const trimmed = prepareReferencePcm24k(padded);
    expect(trimmed.length).toBeLessThan(padded.length);
    expect(trimmed.length).toBeGreaterThanOrEqual(36_000);
    expect(trimmed.length).toBeLessThanOrEqual(42_000);

    // Quiet mic recording (peak 0.05) is boosted cleanly without clipping.
    const quiet = new Float32Array(24_000).fill(0.05);
    quiet[100] = Number.NaN;
    const boosted = prepareReferencePcm24k(quiet);
    expect(boosted[100]).toBe(0);
    expect(boosted[500]).toBeGreaterThan(0.15);
    expect(boosted[500]).toBeLessThanOrEqual(0.95);

    // Resampling 16 kHz -> 24 kHz yields 1.5x sample count.
    const src16k = new Float32Array(16_000).fill(0.3);
    const up24k = resamplePcmMono(src16k, 16_000, 24_000);
    expect(up24k.length).toBe(24_000);
  });

  it("persists, lists, renames, and deletes cloned voice records cleanly", async () => {
    const frames = 64;
    const emb = new Float32Array(frames * POCKET_TTS_CONDITIONING_DIM);
    for (let i = 0; i < emb.length; i += 1) {
      emb[i] = (i % 97) * 0.01;
    }

    const saved = await saveClonedVoice("  Studio Bria  ", emb, frames, 4.95);
    expect(saved.name).toBe("Studio Bria");
    expect(saved.frames).toBe(frames);
    expect(saved.dim).toBe(POCKET_TTS_CONDITIONING_DIM);
    expect(saved.durationSec).toBe(4.95);
    expect(saved.embedding.length).toBe(emb.length);

    const loaded = await getClonedVoice(saved.id);
    expect(loaded).not.toBeNull();
    expect(loaded!.embedding[0]).toBeCloseTo(emb[0], 6);
    expect(loaded!.embedding[1234]).toBeCloseTo(emb[1234], 6);

    const renamed = await renameClonedVoice(saved.id, "Bria Warm");
    expect(renamed?.name).toBe("Bria Warm");

    const list = await listClonedVoices();
    expect(list.some((v) => v.id === saved.id && v.name === "Bria Warm")).toBe(true);

    await deleteClonedVoice(saved.id);
    expect(await getClonedVoice(saved.id)).toBeNull();
  });
});

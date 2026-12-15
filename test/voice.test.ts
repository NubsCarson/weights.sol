import { describe, expect, it } from "vitest";
import { extractReadySentences } from "../src/components/VoiceDock.tsx";
import { MOONSHINE_STT_MODEL, VOICE_TTS_MODELS } from "../src/config.ts";
import { resampleTo16kMono, trimSilencePcm16k } from "../src/voice-mic-recorder.ts";
import {
  normalizeTextForSpeech,
  splitTextIntoSpeechChunks,
  tokenizeKokoroPhonemes,
} from "../src/voice-phonemize.ts";
import {
  encodeWav16Bit,
  getTtsModelSpec,
  getVoicePreset,
  resolveVoiceAssetUrls,
} from "../src/voice-tts-engine.ts";

describe("Neural Voice config & utilities", () => {
  it("defines Kokoro-82M Q8 and KittenTTS Nano 0.8 with verified SHA-256 metadata", () => {
    expect(VOICE_TTS_MODELS.map((m) => m.id)).toEqual(["kokoro-82m-q8", "kitten-nano-0.8-int8"]);
    for (const m of VOICE_TTS_MODELS) {
      expect(m.modelAsset.bytes).toBeGreaterThan(20_000_000);
      expect(m.modelAsset.sha256).toMatch(/^[a-f0-9]{64}$/);
      expect(m.voices.length).toBeGreaterThanOrEqual(7);
      for (const v of m.voices) {
        expect(v.asset.sha256).toMatch(/^[a-f0-9]{64}$/);
        expect(v.asset.bytes).toBeGreaterThan(100_000);
      }
    }
    expect(MOONSHINE_STT_MODEL.encoder.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(MOONSHINE_STT_MODEL.decoder.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(MOONSHINE_STT_MODEL.vocab.sha256).toMatch(/^[a-f0-9]{64}$/);
  });

  it("normalizes currency, decimals, abbreviations, and splits long paragraphs into speakable chunks", () => {
    expect(normalizeTextForSpeech("Dr. Smith paid $12.50 in 2026.")).toBe(
      "Doctor Smith paid 12 dollars and 50 cents in 20 26.",
    );
    const chunks = splitTextIntoSpeechChunks(
      "First short sentence. Second sentence is slightly longer, with a clean comma pause, so it splits cleanly if needed. Third final sentence!",
      70,
    );
    expect(chunks.length).toBeGreaterThanOrEqual(3);
    for (const c of chunks) {
      expect(c.length).toBeLessThanOrEqual(70);
    }
  });

  it("tokenizes Kokoro IPA phonemes wrapped with BOS/EOS zero tokens", () => {
    const ids = tokenizeKokoroPhonemes("hˈeɪ, səlˈɑːnə!");
    expect(ids[0]).toBe(0n);
    expect(ids[ids.length - 1]).toBe(0n);
    expect(ids.length).toBeGreaterThan(6);
  });

  it("encodes valid 16-bit mono 24 kHz RIFF WAVE headers", async () => {
    const pcm = new Float32Array([0, 0.5, -0.5, 1.0, -1.0]);
    const blob = encodeWav16Bit(pcm, 24_000);
    const buf = new Uint8Array(await blob.arrayBuffer());
    expect(buf.byteLength).toBe(44 + pcm.length * 2);
    expect(String.fromCharCode(...buf.slice(0, 4))).toBe("RIFF");
    expect(String.fromCharCode(...buf.slice(8, 12))).toBe("WAVE");
    const view = new DataView(buf.buffer);
    expect(view.getUint32(24, true)).toBe(24_000);
    expect(view.getUint16(34, true)).toBe(16);
  });

  it("resamples 48 kHz audio down to 16 kHz and trims leading/trailing silence", () => {
    const src = new Float32Array(48_000);
    for (let i = 16_000; i < 32_000; i += 1) {
      src[i] = 0.25;
    }
    const down = resampleTo16kMono(src, 48_000);
    expect(down.length).toBe(16_000);
    const trimmed = trimSilencePcm16k(down, 0.05, 100);
    expect(trimmed.length).toBeLessThan(down.length);
    expect(trimmed.length).toBeGreaterThan(5_000);
  });

  it("resolves local preview URLs before gateways when preferLocal is true", () => {
    const spec = getTtsModelSpec("kokoro-82m-q8");
    const preset = getVoicePreset("kokoro-82m-q8", "af_heart");
    expect(preset.label).toBe("Heart");
    const urls = resolveVoiceAssetUrls(
      {
        localPath: spec.modelAsset.localPath,
        sourceSig: "2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6",
      },
      {
        primaryGateway: "https://gateway.solanainternet.com",
        fallbackGateway: "https://gateway.iqlabs.dev",
        preferLocal: true,
        baseURI: "http://127.0.0.1:4173/",
      },
    );
    expect(urls[0]).toBe("http://127.0.0.1:4173/local-models/kokoro/model_quantized.onnx");
    expect(urls[1]).toContain("https://gateway.solanainternet.com/media/");
  });

  it("extracts completed sentences incrementally as LLM text streams", () => {
    const step1 = extractReadySentences("Solana is fast.", 0);
    expect(step1.sentences).toEqual([]);
    const step2 = extractReadySentences("Solana is fast. It runs ", 0);
    expect(step2.sentences).toEqual(["Solana is fast."]);
    const step3 = extractReadySentences("Solana is fast. It runs locally! Cool right? ", step2.nextCursor);
    expect(step3.sentences).toEqual(["It runs locally!", "Cool right?"]);
  });
});

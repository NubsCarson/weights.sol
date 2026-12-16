import { describe, expect, it } from "vitest";
import { detectInlineToolIntent, isAcceptedImageFile } from "../src/attachments.ts";
import {
  ByteLevelBpeTokenizer,
  computeLfm2ImageGrid,
  patchifyLfm2Rgba,
} from "../src/bpe-tokenizer.ts";
import { ClipTokenizer } from "../src/clip-tokenizer.ts";
import { buildFeedImageRow, encodeImageForInscription } from "../src/iq-inscribe.ts";
import { buildSdTurboEulerSchedule } from "../src/sd-turbo-engine.ts";
import {
  UnigramTokenizer,
  computeWaveformPeaks,
  encodeMonoPcmToWavBlob,
} from "../src/unigram-tokenizer.ts";

describe("V2.3 multimodal engines (Vision, SD-Turbo, MusicGen)", () => {
  it("computes aspect-preserving 32px-aligned LFM2-VL image grids within patch budget", () => {
    const sq = computeLfm2ImageGrid(1024, 1024, 576);
    expect(sq.width % 32).toBe(0);
    expect(sq.height % 32).toBe(0);
    expect(sq.numPatches).toBeLessThanOrEqual(576);
    expect(sq.numImageTokens).toBe((sq.patchRows / 2) * (sq.patchCols / 2));

    const wide = computeLfm2ImageGrid(1920, 1080, 576);
    expect(wide.width).toBeGreaterThan(wide.height);
    expect(wide.width % 32).toBe(0);
    expect(wide.height % 32).toBe(0);
    expect(wide.numPatches).toBeLessThanOrEqual(576);
  });

  it("patchifies RGBA pixels into LFM2-VL [-1, 1] interleaved [dy, dx, c] patches", () => {
    const rgba = new Uint8ClampedArray(32 * 32 * 4);
    // Top-left pixel = pure red (255, 0, 0)
    rgba[0] = 255;
    rgba[1] = 0;
    rgba[2] = 0;
    rgba[3] = 255;
    const out = patchifyLfm2Rgba(rgba, 32, 32);
    expect(out.numPatches).toBe(4);
    expect(out.numImageTokens).toBe(1);
    expect(out.pixelValues.length).toBe(4 * 768);
    expect(out.pixelValues[0]).toBeCloseTo(1.0, 5);
    expect(out.pixelValues[1]).toBeCloseTo(-1.0, 5);
    expect(out.pixelValues[2]).toBeCloseTo(-1.0, 5);
    expect(Array.from(out.spatialShapes)).toEqual([2n, 2n]);
  });

  it("encodes and decodes ByteLevel BPE with special added tokens", () => {
    const tok = new ByteLevelBpeTokenizer({
      model: {
        vocab: { h: 10, i: 11, hi: 12, "Ġ": 13 },
        merges: ["h i"],
      },
      added_tokens: [
        { id: 6, content: "<|im_start|>", special: true },
        { id: 7, content: "<|im_end|>", special: true },
      ],
    });
    const ids = tok.encode("<|im_start|>hi<|im_end|>");
    expect(ids).toEqual([6, 12, 7]);
    expect(tok.decode(ids, true)).toBe("hi");
  });

  it("builds exact 4-step trailing SD-Turbo Euler schedule and int32 pad=0 CLIP encoding", () => {
    const sched = buildSdTurboEulerSchedule(4);
    expect(sched.timesteps).toEqual([999, 749, 499, 249]);
    expect(sched.sigmas.length).toBe(5);
    expect(sched.sigmas[0]).toBeCloseTo(14.614647, 3);
    expect(sched.sigmas[4]).toBe(0);

    const clip = new ClipTokenizer(
      { "<|startoftext|>": 49406, "<|endoftext|>": 49407, "cat</w>": 2368, "!": 0 },
      "#version: 0.2\nc a\nca t</w>\n",
      { padTokenId: 0 },
    );
    const ids = clip.encodeInt32("cat");
    expect(ids).toBeInstanceOf(Int32Array);
    expect(ids.length).toBe(77);
    expect(ids[0]).toBe(49406);
    expect(ids[1]).toBe(2368);
    expect(ids[2]).toBe(49407);
    expect(ids[3]).toBe(0);
    expect(ids[76]).toBe(0);
  });

  it("tokenizes Unigram text and encodes valid 32 kHz 16-bit WAV audio + peaks", async () => {
    const tok = new UnigramTokenizer({
      model: {
        vocab: [
          ["<pad>", 0],
          ["</s>", 0],
          ["<unk>", 0],
          ["\u2581", -2.0],
          ["\u2581lofi", -1.5],
          ["\u2581beat", -1.2],
        ],
        unk_id: 2,
      },
    });
    expect(Array.from(tok.encode("lofi beat"))).toEqual([4n, 5n, 1n]);

    const pcm = new Float32Array(3200);
    for (let i = 0; i < pcm.length; i += 1) {
      pcm[i] = Math.sin((2 * Math.PI * 440 * i) / 32000) * 0.5;
    }
    const wav = encodeMonoPcmToWavBlob(pcm, 32000);
    expect(wav.type).toBe("audio/wav");
    expect(wav.size).toBe(44 + pcm.length * 2);

    const peaks = computeWaveformPeaks(pcm, 32);
    expect(peaks.length).toBe(32);
    expect(Math.max(...peaks)).toBeCloseTo(1, 3);

    const encoded = await encodeImageForInscription(wav, 42);
    expect(encoded.mime).toBe("audio/wav");
    expect(encoded.dataUrl.startsWith("data:audio/wav;name=weights-music-42.wav;base64,")).toBe(true);
    expect(buildFeedImageRow(encoded.dataUrl, "owner").row.kind).toBe("audio");
  });

  it("recognizes supported image attachment files and inline image/music intents", () => {
    expect(isAcceptedImageFile({ name: "photo.png", type: "image/png" })).toBe(true);
    expect(isAcceptedImageFile({ name: "chart.webp", type: "" })).toBe(true);
    expect(isAcceptedImageFile({ name: "notes.md", type: "text/markdown" })).toBe(false);

    expect(detectInlineToolIntent("/image cyberpunk shiba")).toEqual({
      tool: "image",
      cleanPrompt: "cyberpunk shiba",
    });
    expect(detectInlineToolIntent("generate an image of a golden solana coin")).toEqual({
      tool: "image",
      cleanPrompt: "a golden solana coin",
    });
    expect(detectInlineToolIntent("make a chill lo-fi beat with warm piano")).toEqual({
      tool: "music",
      cleanPrompt: "chill lo-fi beat with warm piano",
    });
    expect(detectInlineToolIntent("/music retro synthwave night drive")).toEqual({
      tool: "music",
      cleanPrompt: "retro synthwave night drive",
    });
    expect(detectInlineToolIntent("explain how image compression works")).toBeNull();
  });
});

import { describe, expect, it } from "vitest";
import {
  DEFAULT_GATEWAY,
  FALLBACK_GATEWAY,
  POCKET_TTS_CLONE_MODEL,
  REALESRGAN_UPSCALER_MODEL,
  SDXS_FULL_VAE_ASSET,
} from "../src/config.ts";
import { isValidSignature } from "../src/forever-magnet.ts";
import { isPocketTtsAvailable } from "../src/pocket-tts-engine.ts";
import {
  SDXS_FULL_VAE_SCALING_FACTOR,
  isSdxsFullVaeAvailable,
  resolveSdxsAssetUrls,
  resolveSdxsVaeQuality,
  scaleLatentsForFullVae,
} from "../src/sdxs-engine.ts";
import {
  UPSCALE_DESKTOP_TILE_SIZE,
  UPSCALE_MOBILE_TILE_SIZE,
  computeTileRampWeight,
  computeUpscaleTileGrid,
  downsampleRgba2x,
  float16BitsToFloat32,
  float32ToFloat16Bits,
  isUpscalerAvailable,
  resolveDefaultUpscaleTileSize,
  resolveUpscalerAssetUrls,
} from "../src/upscale-engine.ts";

describe("V2.4 HD Images (Full VAE + Real-ESRGAN 4x) & config gating", () => {
  it("registers verified V2.4 Full VAE, Real-ESRGAN 4x, and Pocket-TTS specs with valid mainnet signatures", () => {
    expect(SDXS_FULL_VAE_ASSET.bytes).toBe(49_705_130);
    expect(SDXS_FULL_VAE_ASSET.sha256).toBe(
      "1295d9bb8c10509f7768bc5bfb2e31dbb94790e298b90fe6dbfa2221432178d1",
    );
    expect(SDXS_FULL_VAE_ASSET.localPath).toBe("./local-models/sdxs/vae_decoder_full.onnx");
    expect(isValidSignature(SDXS_FULL_VAE_ASSET.sourceSig ?? "")).toBe(true);

    expect(REALESRGAN_UPSCALER_MODEL.nativeScale).toBe(4);
    expect(REALESRGAN_UPSCALER_MODEL.totalBytes).toBe(17_091_350);
    expect(REALESRGAN_UPSCALER_MODEL.model.bytes).toBe(17_091_350);
    expect(REALESRGAN_UPSCALER_MODEL.model.sha256).toBe(
      "067e8a2774d6232bf3f6e59be5ea2e1a86b9b44936bba4b8a106d44fe3b3f991",
    );
    expect(REALESRGAN_UPSCALER_MODEL.model.localPath).toBe(
      "./local-models/realesrgan/realesrgan_x4.onnx",
    );
    expect(isValidSignature(REALESRGAN_UPSCALER_MODEL.model.sourceSig ?? "")).toBe(true);

    const pocketAssets = [
      POCKET_TTS_CLONE_MODEL.meta,
      POCKET_TTS_CLONE_MODEL.mimiEncoder,
      POCKET_TTS_CLONE_MODEL.textConditioner,
      POCKET_TTS_CLONE_MODEL.flowLmMain,
      POCKET_TTS_CLONE_MODEL.flowLmFlow,
      POCKET_TTS_CLONE_MODEL.mimiDecoder,
    ];
    const sumBytes = pocketAssets.reduce((acc, item) => acc + item.bytes, 0);
    expect(sumBytes).toBe(146_280_086);
    expect(POCKET_TTS_CLONE_MODEL.totalBytes).toBe(sumBytes);
    for (const asset of pocketAssets) {
      expect(asset.sha256).toMatch(/^[0-9a-f]{64}$/);
      expect(isValidSignature(asset.sourceSig ?? "")).toBe(true);
    }
  });

  it("scales SDXS x0 latents by 1 / 0.18215 for Full AutoencoderKL VAE without mutating input", () => {
    expect(SDXS_FULL_VAE_SCALING_FACTOR).toBeCloseTo(0.18215, 6);
    const input = new Float32Array([-0.3643, 0, 0.18215, 0.91075]);
    const scaled = scaleLatentsForFullVae(input);

    expect(scaled).not.toBe(input);
    expect(input[2]).toBeCloseTo(0.18215, 6);
    expect(scaled[0]).toBeCloseTo(-2.0, 4);
    expect(scaled[1]).toBeCloseTo(0.0, 6);
    expect(scaled[2]).toBeCloseTo(1.0, 4);
    expect(scaled[3]).toBeCloseTo(5.0, 4);
  });

  it("gates Full VAE, Real-ESRGAN, and Pocket-TTS cleanly across local preview vs production hosts", () => {
    const unsignedVae = { ...SDXS_FULL_VAE_ASSET, sourceSig: "" };
    const unsignedUpscaler = { ...REALESRGAN_UPSCALER_MODEL.model, sourceSig: "" };
    const unsignedPocket = {
      ...POCKET_TTS_CLONE_MODEL,
      flowLmMain: { ...POCKET_TTS_CLONE_MODEL.flowLmMain, sourceSig: "" },
    };

    // Unsigned assets load only on local preview; production falls back gracefully.
    expect(isSdxsFullVaeAvailable(unsignedVae, { preferLocal: true })).toBe(true);
    expect(isSdxsFullVaeAvailable(unsignedVae, { preferLocal: false })).toBe(false);
    expect(
      resolveSdxsVaeQuality({ fullVae: unsignedVae, preferLocal: false, backend: "webgpu" }),
    ).toBe("fast");
    expect(
      resolveSdxsVaeQuality({ fullVae: unsignedVae, preferLocal: true, backend: "webgpu" }),
    ).toBe("hd");

    expect(isUpscalerAvailable(unsignedUpscaler, { preferLocal: true })).toBe(true);
    expect(isUpscalerAvailable(unsignedUpscaler, { preferLocal: false })).toBe(false);
    expect(
      resolveUpscalerAssetUrls(unsignedUpscaler, {
        preferLocal: false,
        baseURI: "https://weights.sol.site/",
      }),
    ).toEqual([]);

    expect(isPocketTtsAvailable(unsignedPocket, true)).toBe(true);
    expect(isPocketTtsAvailable(unsignedPocket, false)).toBe(false);

    // Signed mainnet assets are available everywhere and resolve local first on loopback, gateways first on prod.
    expect(isSdxsFullVaeAvailable(SDXS_FULL_VAE_ASSET, { preferLocal: false })).toBe(true);
    expect(isUpscalerAvailable(REALESRGAN_UPSCALER_MODEL.model, { preferLocal: false })).toBe(true);
    expect(isPocketTtsAvailable(POCKET_TTS_CLONE_MODEL, false)).toBe(true);

    // Low-memory WASM-only mobile defaults to Fast TAESD unless user explicitly picks HD.
    expect(
      resolveSdxsVaeQuality({
        fullVae: SDXS_FULL_VAE_ASSET,
        preferLocal: false,
        backend: "wasm",
        lowMemory: true,
      }),
    ).toBe("fast");
    expect(
      resolveSdxsVaeQuality({
        requested: "hd",
        fullVae: SDXS_FULL_VAE_ASSET,
        preferLocal: false,
        backend: "wasm",
        lowMemory: true,
      }),
    ).toBe("hd");
    expect(
      resolveSdxsVaeQuality({
        fullVae: SDXS_FULL_VAE_ASSET,
        preferLocal: false,
        backend: "webgpu",
        lowMemory: true,
      }),
    ).toBe("hd");

    const localFirst = resolveSdxsAssetUrls(SDXS_FULL_VAE_ASSET, {
      preferLocal: true,
      baseURI: "http://localhost:4173/",
    });
    expect(localFirst[0]).toBe("http://localhost:4173/local-models/sdxs/vae_decoder_full.onnx");
    expect(localFirst[1]).toBe(`${DEFAULT_GATEWAY}/media/${SDXS_FULL_VAE_ASSET.sourceSig}`);

    const prodFirst = resolveUpscalerAssetUrls(REALESRGAN_UPSCALER_MODEL.model, {
      preferLocal: false,
      baseURI: "https://weights.sol.site/",
    });
    expect(prodFirst[0]).toBe(
      `${DEFAULT_GATEWAY}/media/${REALESRGAN_UPSCALER_MODEL.model.sourceSig}`,
    );
    expect(prodFirst.some((u) => u.startsWith(`${FALLBACK_GATEWAY}/media/`))).toBe(false);

    const customMirror = resolveUpscalerAssetUrls(REALESRGAN_UPSCALER_MODEL.model, {
      fallbackGateway: "https://mirror.example.com",
      preferLocal: false,
      baseURI: "https://weights.sol.site/",
    });
    expect(customMirror[0]).toBe(
      `${DEFAULT_GATEWAY}/media/${REALESRGAN_UPSCALER_MODEL.model.sourceSig}`,
    );
    expect(customMirror[1]).toBe(
      `https://mirror.example.com/media/${REALESRGAN_UPSCALER_MODEL.model.sourceSig}`,
    );
  });

  it("computes seamless Real-ESRGAN tile grids with exact partition-of-unity overlap blending", () => {
    expect(resolveDefaultUpscaleTileSize(false)).toBe(UPSCALE_DESKTOP_TILE_SIZE);
    expect(resolveDefaultUpscaleTileSize(true)).toBe(UPSCALE_MOBILE_TILE_SIZE);

    // Desktop 512x512 -> 2x2 grid of 256px tiles -> 2048x2048 output.
    const desktopGrid = computeUpscaleTileGrid(512, 512, {
      tileSize: UPSCALE_DESKTOP_TILE_SIZE,
      tilePad: 16,
    });
    expect(desktopGrid.tilesX).toBe(2);
    expect(desktopGrid.tilesY).toBe(2);
    expect(desktopGrid.tiles).toHaveLength(4);
    expect(desktopGrid.outWidth).toBe(2048);
    expect(desktopGrid.outHeight).toBe(2048);

    // Mobile 512x512 -> 4x4 grid of 128px tiles -> 2048x2048 output.
    const mobileGrid = computeUpscaleTileGrid(512, 512, {
      tileSize: UPSCALE_MOBILE_TILE_SIZE,
      tilePad: 16,
    });
    expect(mobileGrid.tilesX).toBe(4);
    expect(mobileGrid.tilesY).toBe(4);
    expect(mobileGrid.tiles).toHaveLength(16);

    // Verify exact partition of unity across every single pixel of a 128x128 -> 512x512 tiled canvas.
    const smallGrid = computeUpscaleTileGrid(128, 128, { tileSize: 64, tilePad: 16 });
    const weightAccum = new Float64Array(smallGrid.outWidth * smallGrid.outHeight);
    for (const tile of smallGrid.tiles) {
      for (let dy = 0; dy < tile.outHeight; dy += 1) {
        const wy = computeTileRampWeight(dy, tile.outHeight, tile.topBlendOut, tile.bottomBlendOut);
        const gy = tile.outY0 + dy;
        for (let dx = 0; dx < tile.outWidth; dx += 1) {
          const wx = computeTileRampWeight(
            dx,
            tile.outWidth,
            tile.leftBlendOut,
            tile.rightBlendOut,
          );
          const gx = tile.outX0 + dx;
          weightAccum[gy * smallGrid.outWidth + gx] += wx * wy;
        }
      }
    }
    let minW = Number.POSITIVE_INFINITY;
    let maxW = Number.NEGATIVE_INFINITY;
    for (let i = 0; i < weightAccum.length; i += 1) {
      if (weightAccum[i] < minW) minW = weightAccum[i];
      if (weightAccum[i] > maxW) maxW = weightAccum[i];
    }
    expect(minW).toBeCloseTo(1.0, 6);
    expect(maxW).toBeCloseTo(1.0, 6);
  });

  it("round-trips IEEE-754 float16 bit encodings and preserves solid colors in Lanczos-2 2x downsampling", () => {
    for (const v of [0, 0.25, 0.5, 1.0, -0.75, 3.5]) {
      const bits = float32ToFloat16Bits(v);
      expect(float16BitsToFloat32(bits)).toBeCloseTo(v, 3);
    }

    const w = 16;
    const h = 16;
    const src = new Uint8ClampedArray(w * h * 4);
    for (let i = 0; i < w * h; i += 1) {
      src[i * 4] = 42;
      src[i * 4 + 1] = 158;
      src[i * 4 + 2] = 211;
      src[i * 4 + 3] = 255;
    }
    const down = downsampleRgba2x(src, w, h);
    expect(down.width).toBe(8);
    expect(down.height).toBe(8);
    expect(down.rgba.length).toBe(8 * 8 * 4);
    expect(down.rgba[0]).toBe(42);
    expect(down.rgba[1]).toBe(158);
    expect(down.rgba[2]).toBe(211);
    expect(down.rgba[3]).toBe(255);
  });
});

import type { ModelEntry, SdxsAssetSpec } from "./types.ts";

export const SITE_DOMAIN = "weights.sol";
export const FOREVER_MAGNET_URL = "https://forevermagnet.sol.site";
export const IQLABS_URL = "https://iqlabs.dev";
export const ONCHAIN_SOURCE_URL =
  "https://git.iqlabs.dev/Axo6KLwdT9ecCMMT3DMQTh67xxoiGdpusJwZdVoGJGLW/weights.sol.site";
export const GITHUB_SOURCE_URL = "https://github.com/NubsCarson/weights.sol";
export const DEFAULT_GATEWAY = "https://gateway.solanainternet.com";
export const FALLBACK_GATEWAY = "https://gateway.iqlabs.dev";
export const BOARD_PDA = "H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4";

// Mainnet Solana txv1 signatures for wllama WASM binaries.
// Non-loopback hosts stream WASM from <gateway>/media/<sig>
// so the IQ Git Pages bundle stays ~650 KB without bundling ~27 MiB of WASM.
export const WLLAMA_WASM_SIG = "2DUNwwwJkkpeX5eGnEegwFEJ2UvUhjrpiNUkJHvFeQv47rUh54otmHoPkvbYcDXLanKMtK2dfhq2xPDG4KAfJjZz";
export const WLLAMA_COMPAT_WASM_SIG = "3fgwiACQzAGSYoKHY8B4qXWqiGAkUHVUYLGNPdz3PybinJjb4hD331xP3fWB78nitkFX8jh3JRrFgrUVTeh8MH9k";

// Mainnet Solana txv1 signatures for onnxruntime-web@1.31.1 WASM runtimes.
// prepare-pages-export omits the large .wasm binaries from pages-dist/
// while keeping the tiny same-origin .mjs glue files for COOP/COEP worker safety.
export const ORT_WASM_SIG =
  "531JRUxxcrDZgJGanK2WcjHGRG4VDf2UFYj8BNVrgHtUGzj1TfthUzpfDaJ2D6oSZMJoFMP14orWFCEefD5sYnPz";
export const ORT_ASYNCIFY_WASM_BYTES = 28_747_738;
export const ORT_ASYNCIFY_WASM_SHA256 =
  "ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec";
export const ORT_JSPI_WASM_SIG =
  "zs8mH3DpvRqzFnShtBE8iEDES9drB4uuPPQutoXYLQXukbWD3fM2ygNtEFUuMusqv8ZmSuDm7FN7wyhrtCtcyVG";
export const ORT_JSPI_WASM_BYTES = 17_920_659;
export const ORT_JSPI_WASM_SHA256 =
  "b89a3efceeb6df2ba29a66fef59f48fd7b7c22a62af54c3cfe05e63863a07fd5";
export const ORT_BASIC_WASM_SIG =
  "3AU2t5zSoMQKU7y63mb67rvF6L6CEYebJR3axNC84jtH6cV27AuZUiQ1peLqeZDHzhedGJgmefWsFL2mR5cNM5vb";
export const ORT_BASIC_WASM_BYTES = 14_848_852;
export const ORT_BASIC_WASM_SHA256 =
  "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d";

export const SDXS_IMAGE_MODEL = {
  id: "sdxs-512-dreamshaper-int8",
  displayName: "SDXS-512 DreamShaper (INT8)",
  shortName: "SDXS-512",
  resolution: 512,
  steps: 1,
  totalBytes: 444_195_832,
  summary: "1-step 512x512 diffusion model (per-channel INT8 weight-only) running locally via WebGPU or WASM.",
  assets: [
    {
      key: "vocab",
      filename: "vocab.json",
      label: "CLIP tokenizer vocab",
      bytes: 1_059_962,
      sha256: "e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349",
      localPath: "./local-models/sdxs/vocab.json",
      sourceSig: "29pN9wNnhhXDnpr6qUtzwZxHd7zKwgsewzsiwN76xxayYeTaCArtK3YS8KCRnWLxZizCEs66i6XgSr3XU858r39Q",
    },
    {
      key: "merges",
      filename: "merges.txt",
      label: "CLIP BPE merges",
      bytes: 524_619,
      sha256: "9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a",
      localPath: "./local-models/sdxs/merges.txt",
      sourceSig: "2DiBTWueqg66ZKxd5WurK8H5qVnGE9wk3Lmi4Q4a94GAiU6T5hWumkZ7gvnfrMzTWF9KfXWowubQqb4murQFDLNs",
    },
    {
      key: "vaeDecoder",
      filename: "vae_decoder.onnx",
      label: "TAESD VAE decoder",
      bytes: 2_467_568,
      sha256: "75c5e431703b1d87bcc44f5610b49f6b73594b09857a2263958123afe0be7190",
      localPath: "./local-models/sdxs/vae_decoder.onnx",
      sourceSig: "oqwiSHrg7ekU6TFaqwpYxjpCEZPDKBZCoyb39raGEbtVLFJqwzFWV6tPBeBSV1BZouv92ywSrfRTcM263JZtrRa",
    },
    {
      key: "textEncoder",
      filename: "cm_text_encoder.onnx",
      label: "CLIP text encoder (INT8)",
      bytes: 123_618_150,
      sha256: "61a0e2ce88d383e17cbb9be044a2bf01d5c3c1200095f4824c10ca4e2f1de374",
      localPath: "./local-models/sdxs/cm_text_encoder.onnx",
      sourceSig: "MdYymus2vfhRTmSrZb8JN2v6mdcv3ckSfiJyrFG5yKfbSLwMtpWwEk5j1qBXr6DE7MEsS7pab2oKwjFiof9ZJBR",
    },
    {
      key: "unet",
      filename: "cm_unet.onnx",
      label: "SDXS UNet (INT8)",
      bytes: 316_525_533,
      sha256: "a802eb2183e734ed338077e31ba679e69a54eb1e29bb06752fe5d11fef6df08b",
      localPath: "./local-models/sdxs/cm_unet.onnx",
      sourceSig: "4pe6jguWm74qdAVKenES2H8LUYSMjxTEfAagdxsqGQkyQh4LDoMeQerMGX4NGvDtAnYAt2CFnqTHNVMKrxCvxGXQ",
    },
  ] as readonly SdxsAssetSpec[],
} as const;

export const MOBILE_SAFE_MAX_BYTES = 350 * 1024 * 1024;
export const DEFAULT_N_CTX = 2048;
export const DEFAULT_REASONING_BUDGET_TOKENS = 256;
export const DEFAULT_MAX_TOKENS_FAST = 768;
export const DEFAULT_MAX_TOKENS_THINKING = 768;

export function resolveDefaultThreads(
  hardwareConcurrency = typeof navigator !== "undefined" ? navigator.hardwareConcurrency : 4,
  isMobile = typeof window !== "undefined" &&
    (window.innerWidth <= 820 || (typeof navigator !== "undefined" && navigator.maxTouchPoints > 0)),
): number {
  const cores =
    typeof hardwareConcurrency === "number" &&
    Number.isFinite(hardwareConcurrency) &&
    hardwareConcurrency > 0
      ? hardwareConcurrency
      : 4;
  const maxThreads = isMobile ? 4 : 6;
  return Math.min(maxThreads, Math.max(2, Math.floor(cores / 2)));
}

export const VERIFIED_MODELS: readonly ModelEntry[] = [
  {
    id: "lfm2-350m-q4-k-m",
    name: "LFM2-350M-Q4_K_M.gguf",
    displayName: "LFM2 350M (Q4_K_M)",
    shortName: "LFM2 350M",
    family: "Liquid LFM2",
    quantization: "Q4_K_M",
    bytes: 229_309_376,
    sha256: "a4d000c7064bd3b2e42c6845836286a899a4e79cf1791da1a6797b58d575957d",
    sourceSig: "2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6",
    manifestSig: "5af4QiQBbyUGGS3m8JFHrtHec3CPkmRb7NjSUfnD1U2vcpUuVyMvarXfu4QyRH7ajwqCuKXfmsiAJ6kVZk32Kk5r",
    infoHash: "7be10741018ceeb1791ea46309b7361bcf70e5eb",
    verified: true,
    origin: "verified",
    supportsThinking: false,
    summary: "Compact hybrid-attention model tuned for instant browser and phone inference.",
    localPath: "./local-models/LFM2-350M-Q4_K_M.gguf",
  },
  {
    id: "huihui-qwen3.5-0.8b-abliterated-q4-k-m",
    name: "Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf",
    displayName: "Qwen3.5 0.8B Abliterated (Q4_K_M)",
    shortName: "Qwen3.5 0.8B Uncensored",
    family: "Qwen3.5 (Abliterated)",
    quantization: "Q4_K_M",
    bytes: 527_503_840,
    sha256: "411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0",
    sourceSig: "3XMJhJnk5r53e33f8is93KPQyFaHxMQU3MiYA6GVGc9GAcDDSw93sBUBvwPsBGj884oNnGYHAHGZWtHvRykHDTjM",
    manifestSig: "5d37E3F4YY3p1Vo6KzrpwQkwyNpfVXbCdpF37okGBPSMMfKTRDT71FfakyLPLKA24A4TGxyx8akNhvhP2YFhwmuW",
    infoHash: "863a40f1ceb0ba7c296ad89dede2aa5c9407ea8c",
    verified: true,
    origin: "verified",
    supportsThinking: true,
    summary: "Uncensored abliterated 0.8B Qwen3.5 with Thinking mode and 256K native context.",
    localPath: "./local-models/Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf",
  },
];

import type { ModelEntry } from "./types.ts";

export const BRAND_NAME = "Weights";
export const SITE_DOMAIN = "weights.sol";
export const SITE_HOST = "weights.sol.site";
export const FOREVER_MAGNET_URL = "https://forevermagnet.sol.site";
export const IQLABS_URL = "https://iqlabs.dev";
export const ONCHAIN_SOURCE_URL =
  "https://git.iqlabs.dev/Axo6KLwdT9ecCMMT3DMQTh67xxoiGdpusJwZdVoGJGLW/weights.sol.site";
export const GITHUB_SOURCE_URL = "https://github.com/NubsCarson/weights-sol";
export const DEFAULT_GATEWAY = "https://gateway.solanainternet.com";
export const FALLBACK_GATEWAY = "https://gateway.iqlabs.dev";
export const BOARD_PDA = "H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4";

// Optional mainnet Solana txv1 signatures for wllama WASM binaries.
// When populated, non-loopback hosts stream WASM from <gateway>/media/<sig>
// so the IQ Git Pages bundle stays ~600 KB without bundling ~27 MiB of WASM.
export const WLLAMA_WASM_SIG = "";
export const WLLAMA_COMPAT_WASM_SIG = "";

export const MOBILE_SAFE_MAX_BYTES = 350 * 1024 * 1024;
export const DEFAULT_N_CTX = 2048;
export const DEFAULT_N_THREADS = 1;
export const DEFAULT_MAX_TOKENS_FAST = 768;
export const DEFAULT_MAX_TOKENS_THINKING = 1024;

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
    verified: true,
    origin: "verified",
    supportsThinking: false,
    summary: "Compact hybrid-attention model tuned for instant browser and phone inference.",
    localPath: "./local-models/LFM2-350M-Q4_K_M.gguf",
  },
  {
    id: "smollm2-360m-instruct-q4-k-m",
    name: "SmolLM2-360M-Instruct-Q4_K_M.gguf",
    displayName: "SmolLM2 360M Instruct (Q4_K_M)",
    shortName: "SmolLM2 360M",
    family: "HuggingFace SmolLM2",
    quantization: "Q4_K_M",
    bytes: 270_590_880,
    sha256: "2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2",
    verified: true,
    origin: "verified",
    supportsThinking: false,
    summary: "Lightweight instruction-following model within mobile browser RAM budgets.",
    localPath: "./local-models/SmolLM2-360M-Instruct-Q4_K_M.gguf",
  },
  {
    id: "qwen3-0.6b-q4-k-m",
    name: "Qwen3-0.6B-Q4_K_M.gguf",
    displayName: "Qwen3 0.6B (Q4_K_M)",
    shortName: "Qwen3 0.6B",
    family: "Qwen3",
    quantization: "Q4_K_M",
    bytes: 396_705_472,
    sha256: "ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a",
    verified: true,
    origin: "verified",
    supportsThinking: true,
    summary: "General-purpose 0.6B model with strong instruction following on desktop browsers.",
    localPath: "./local-models/Qwen3-0.6B-Q4_K_M.gguf",
  },
  {
    id: "qwen3.5-0.8b-q4-k-m",
    name: "Qwen3.5-0.8B-Q4_K_M.gguf",
    displayName: "Qwen3.5 0.8B (Q4_K_M)",
    shortName: "Qwen3.5 0.8B",
    family: "Qwen3.5",
    quantization: "Q4_K_M",
    bytes: 532_517_120,
    sha256: "bd258782e35f7f458f8aced1adc053e6e92e89bc735ba3be89d38a06121dc517",
    verified: true,
    origin: "verified",
    supportsThinking: true,
    summary: "Higher-capacity 0.8B quantized weights recommended for desktop RAM budgets.",
    localPath: "./local-models/Qwen3.5-0.8B-Q4_K_M.gguf",
  },
  {
    id: "lfm2.5-1.2b-instruct-q4-k-m",
    name: "LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
    displayName: "LFM2.5 1.2B Instruct (Q4_K_M)",
    shortName: "LFM2.5 1.2B",
    family: "Liquid LFM2.5",
    quantization: "Q4_K_M",
    bytes: 730_895_168,
    sha256: "b1b3de114215d9507409a662a501a631095a479a419584e8a2ded6304b19b4f5",
    verified: true,
    origin: "verified",
    supportsThinking: false,
    summary: "Fast 1.2B hybrid-attention instruct model with tiny KV cache for desktop browsers.",
    localPath: "./local-models/LFM2.5-1.2B-Instruct-Q4_K_M.gguf",
  },
  {
    id: "qwen3.5-2b-q4-k-m",
    name: "Qwen3.5-2B-Q4_K_M.gguf",
    displayName: "Qwen3.5 2B (Q4_K_M)",
    shortName: "Qwen3.5 2B",
    family: "Qwen3.5",
    quantization: "Q4_K_M",
    bytes: 1_280_835_840,
    sha256: "aaf42c8b7c3cab2bf3d69c355048d4a0ee9973d48f16c731c0520ee914699223",
    verified: true,
    origin: "verified",
    supportsThinking: true,
    summary: "Sub-2B flagship for desktop coding, reasoning, and 262K context length.",
    localPath: "./local-models/Qwen3.5-2B-Q4_K_M.gguf",
  },
  {
    id: "lfm2.5-350m-abliterated-q4-k-m",
    name: "LFM2.5-350M-abliterated.Q4_K_M.gguf",
    displayName: "LFM2.5 350M Abliterated (Q4_K_M)",
    shortName: "LFM2.5 350M Uncensored",
    family: "Liquid LFM2.5 (Abliterated)",
    quantization: "Q4_K_M",
    bytes: 229_312_736,
    sha256: "88e3b606242dca684f36c5dffa7551de8a4e3ae4e0192fad341f655ad7f87c9a",
    verified: true,
    origin: "verified",
    supportsThinking: false,
    summary: "Uncensored abliterated 350M model tuned for phones and all browsers.",
    localPath: "./local-models/LFM2.5-350M-abliterated.Q4_K_M.gguf",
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
    verified: true,
    origin: "verified",
    supportsThinking: true,
    summary: "Uncensored abliterated 0.8B Qwen3.5 with Thinking mode and 256K native context.",
    localPath: "./local-models/Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf",
  },
  {
    id: "huihui-lfm2.5-1.2b-instruct-abliterated-q4-k-m",
    name: "Huihui-LFM2.5-1.2B-Instruct-abliterated.Q4_K_M.gguf",
    displayName: "LFM2.5 1.2B Abliterated (Q4_K_M)",
    shortName: "LFM2.5 1.2B Uncensored",
    family: "Liquid LFM2.5 (Abliterated)",
    quantization: "Q4_K_M",
    bytes: 730_896_000,
    sha256: "11731cb404b6267b63dac25710379425e2c1f42b41d0f24b7002fa6f5175530a",
    verified: true,
    origin: "verified",
    supportsThinking: false,
    summary: "Fast uncensored abliterated 1.2B hybrid-attention instruct model for desktop browsers.",
    localPath: "./local-models/Huihui-LFM2.5-1.2B-Instruct-abliterated.Q4_K_M.gguf",
  },
];

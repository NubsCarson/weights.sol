import type { ModelEntry } from "./types.ts";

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

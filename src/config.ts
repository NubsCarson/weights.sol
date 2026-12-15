import type { ModelEntry, SdxsAssetSpec, VoiceAssetSpec, VoiceTtsModelSpec } from "./types.ts";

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

export const VOICE_TTS_MODELS: readonly VoiceTtsModelSpec[] = [
  {
    id: "kokoro-82m-q8",
    displayName: "Kokoro-82M (Q8)",
    shortName: "Kokoro-82M",
    tagline: "Best natural studio voice quality · ~2.3x realtime on WASM",
    sampleRate: 24_000,
    modelAsset: {
      key: "kokoro_model",
      filename: "kokoro-82m-q8.onnx",
      label: "Kokoro-82M Q8 ONNX",
      bytes: 92_361_116,
      sha256: "fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478",
      localPath: "./local-models/kokoro/model_quantized.onnx",
      sourceSig: "3xHgRqyyZAAD152QKbXruAswkCgeRg6RLUAvyk5L6skNzcvdghM4N2DLpfGniJd7u8KcY6XtEggeyYvKhu9yG9zd",
    },
    voices: [
      {
        id: "af_heart",
        label: "Heart",
        accent: "US",
        gender: "female",
        asset: {
          key: "kokoro_af_heart",
          filename: "kokoro-af_heart.bin",
          label: "Heart voice embedding",
          bytes: 522_240,
          sha256: "d583ccff3cdca2f7fae535cb998ac07e9fcb90f09737b9a41fa2734ec44a8f0b",
          localPath: "./local-models/kokoro/voices/af_heart.bin",
      sourceSig: "5DAF4nhiaPxtoTSJU3PVkH5YvhqhvpZWgaGhYVqbwkZbt4Qu14ez561sizQsef1iQxhfChkUCKbRvVvmvYZd5DnE",
        },
      },
      {
        id: "af_bella",
        label: "Bella",
        accent: "US",
        gender: "female",
        asset: {
          key: "kokoro_af_bella",
          filename: "kokoro-af_bella.bin",
          label: "Bella voice embedding",
          bytes: 522_240,
          sha256: "f69d836209b78eb8c66e75e3cda491e26ea838a3674257e9d4e5703cbaf55c8b",
          localPath: "./local-models/kokoro/voices/af_bella.bin",
      sourceSig: "5HxZUXkSTmEzLh8KeV5rK1ewdCSpCfehGskrFvy42v1mrNPcaWADJRRwzfm4SXWjL93AFUduRxHKqVTc8vzfXALB",
        },
      },
      {
        id: "af_sky",
        label: "Sky",
        accent: "US",
        gender: "female",
        asset: {
          key: "kokoro_af_sky",
          filename: "kokoro-af_sky.bin",
          label: "Sky voice embedding",
          bytes: 522_240,
          sha256: "4435255c9744f3f31659e0d714ab7689bf65d9e77ec1cce060f083912614f0b9",
          localPath: "./local-models/kokoro/voices/af_sky.bin",
      sourceSig: "HXgBiCHPMJA6YW7qAG9fivS6sszLUiRyKAPWC44raTmWZW9mNditvqa13TbRQg9QYEbfsfdaSTYgKHHWoqusS38",
        },
      },
      {
        id: "am_michael",
        label: "Michael",
        accent: "US",
        gender: "male",
        asset: {
          key: "kokoro_am_michael",
          filename: "kokoro-am_michael.bin",
          label: "Michael voice embedding",
          bytes: 522_240,
          sha256: "1d1f21dd8da39c30705cd4c75d039d265e9bc4a2a93ed09bc9e1b1225eb95ba1",
          localPath: "./local-models/kokoro/voices/am_michael.bin",
      sourceSig: "5FAXzVwiDzVYTsEFv4SsM6Vka49jjRpAGxquBWHBKeos8xT9hv2KR3rZkiMhXcND8bWFnTPqH6aqWrucgW3LSMr1",
        },
      },
      {
        id: "am_adam",
        label: "Adam",
        accent: "US",
        gender: "male",
        asset: {
          key: "kokoro_am_adam",
          filename: "kokoro-am_adam.bin",
          label: "Adam voice embedding",
          bytes: 522_240,
          sha256: "162b035ed91cfc48b6046982184c645f72edcdd1b82843347f605d7bf7b15716",
          localPath: "./local-models/kokoro/voices/am_adam.bin",
      sourceSig: "3bR4WapVeFEhg3Ro9cYUqdkzNJGkuJXzXqHm7ZwevFJHo9w6y4b9QSrbRBZHgGPCFmsXn55Sx11o439JrXnVSEe8",
        },
      },
      {
        id: "bf_emma",
        label: "Emma",
        accent: "UK",
        gender: "female",
        asset: {
          key: "kokoro_bf_emma",
          filename: "kokoro-bf_emma.bin",
          label: "Emma voice embedding",
          bytes: 522_240,
          sha256: "669fe0647f9dd04fcab92f1439a40eeb4c8b4ab1f82e4996fe3d918ce4a63b73",
          localPath: "./local-models/kokoro/voices/bf_emma.bin",
      sourceSig: "Kk64tpbKsCDcb7KZAK1Ch3ctLEesYSP6YC7hAS1rMx8PKsvjE5LQsgLemHfbenfCBam5XzUAXP9pQ44vMckJ1hz",
        },
      },
      {
        id: "bm_george",
        label: "George",
        accent: "UK",
        gender: "male",
        asset: {
          key: "kokoro_bm_george",
          filename: "kokoro-bm_george.bin",
          label: "George voice embedding",
          bytes: 522_240,
          sha256: "c4b235a4c1f2cd3b939fed08b899ce9385638b763f7b73a59616c4fc9bd6c9bc",
          localPath: "./local-models/kokoro/voices/bm_george.bin",
      sourceSig: "3NVknSsYpENS8aycEwkKCj57VBi7U3M93yZokfQAdWkp2afimKZuHFVfKT1XTPdznKfsysm9S8GswSng3Fw4VMZp",
        },
      },
    ],
  },
  {
    id: "kitten-nano-0.8-int8",
    displayName: "KittenTTS Nano 0.8 (INT8)",
    shortName: "KittenTTS Nano",
    tagline: "Fastest tiny voice (23 MiB) · ~7.2x realtime on WASM",
    sampleRate: 24_000,
    modelAsset: {
      key: "kitten_model",
      filename: "kitten-tts-nano-0.8-int8.onnx",
      label: "KittenTTS Nano 0.8 INT8",
      bytes: 24_369_971,
      sha256: "f7b0afcbee92870b32b8e0276d855b954dc25470c9f051b376ac7eee537c76fc",
      localPath: "./local-models/kitten08/kitten_tts_nano_v0_8.onnx",
      sourceSig: "32iuNkhP6ZpRXrxmWo13xFY2g6MdPsbXCWKibJEuzDFTxRTZNpMN4Qeyk2fu4Tk8yHYshmwiX5eeABQ1ELH3Keov",
    },
    voices: [
      {
        id: "bella",
        label: "Bella",
        accent: "US",
        gender: "female",
        speedPrior: 0.8,
        asset: {
          key: "kitten_bella",
          filename: "kitten-bella.bin",
          label: "Bella voice embedding",
          bytes: 409_600,
          sha256: "0f56274d033abbb4103140ff346e4f343c31dd0d2d3a45269a0988245291330e",
          localPath: "./local-models/kitten08/voices/bella.bin",
      sourceSig: "2saZnj3UJhGAdsdf4kbtePHRd12tHXxfnBpFxThvsAzMVi5k4yaCxpPye5Wk2CwtvYqLcPHEJ4rtUha6yCp46qYq",
        },
      },
      {
        id: "jasper",
        label: "Jasper",
        accent: "US",
        gender: "male",
        speedPrior: 0.8,
        asset: {
          key: "kitten_jasper",
          filename: "kitten-jasper.bin",
          label: "Jasper voice embedding",
          bytes: 409_600,
          sha256: "5e0b649453ac74ca91dfc6730fb318567fc34a24bca9e910cdb39f07e611a83f",
          localPath: "./local-models/kitten08/voices/jasper.bin",
      sourceSig: "T6QDyFduvi9Mi6H2qnwB18q9QkD7NtZbgzD7SQxrKDDS1Zw2PENtj4y47JYWG9T3YkCY4pgnBMwMZC2sb1upqKZ",
        },
      },
      {
        id: "luna",
        label: "Luna",
        accent: "US",
        gender: "female",
        speedPrior: 0.8,
        asset: {
          key: "kitten_luna",
          filename: "kitten-luna.bin",
          label: "Luna voice embedding",
          bytes: 409_600,
          sha256: "33c236c8ae79ba95c257c7b47196f22ec9d81a392e96aa0fb3a6397ac4294f29",
          localPath: "./local-models/kitten08/voices/luna.bin",
      sourceSig: "4XvJEMfm7Lqbn57w1u7MrEDwRRu2qdJ83sEh14xgZNaTdUaHHcwhQTKQM4Co9pCkCXG99jAGpz5KXBy4eqPsFDN3",
        },
      },
      {
        id: "bruno",
        label: "Bruno",
        accent: "US",
        gender: "male",
        speedPrior: 0.8,
        asset: {
          key: "kitten_bruno",
          filename: "kitten-bruno.bin",
          label: "Bruno voice embedding",
          bytes: 409_600,
          sha256: "388af21b8452d723738e1cc625838182cd306e36cbffc3ab2e9f310644783a18",
          localPath: "./local-models/kitten08/voices/bruno.bin",
      sourceSig: "2QEJpyAsddSz1XafHsf63i1h2MA58vXsbF5evTXftT4ZBe4y9spJ6rBW4gNgy9bJyxg5SXeWrJsT521cht8Knrg6",
        },
      },
      {
        id: "rosie",
        label: "Rosie",
        accent: "US",
        gender: "female",
        speedPrior: 0.8,
        asset: {
          key: "kitten_rosie",
          filename: "kitten-rosie.bin",
          label: "Rosie voice embedding",
          bytes: 409_600,
          sha256: "ae9a2bc901bfd2ca906e3be4996cbb5618b5a3724bef574f828cb1c1d94f7da9",
          localPath: "./local-models/kitten08/voices/rosie.bin",
      sourceSig: "2xWx3SaGQW8erVcymRkYKXbqVT6hp3qdbQx81zuyHcM2KcE9uhnLSF5eFGyZivf7HVNXKzMW5rELxgGRqNaVLu1V",
        },
      },
      {
        id: "hugo",
        label: "Hugo",
        accent: "US",
        gender: "male",
        speedPrior: 0.9,
        asset: {
          key: "kitten_hugo",
          filename: "kitten-hugo.bin",
          label: "Hugo voice embedding",
          bytes: 409_600,
          sha256: "1e036f1166acf869ba42d20a6f77ee13433f3959b44600af210e67b332cb53ca",
          localPath: "./local-models/kitten08/voices/hugo.bin",
      sourceSig: "56agRhYiW9thpYdEeBftxVUbu6XdyRJNXytWNppJV4azyNghdPasQEFeJAbZScTJL8yGvEQMwnS1CNxdhabtJYBF",
        },
      },
      {
        id: "kiki",
        label: "Kiki",
        accent: "US",
        gender: "female",
        speedPrior: 0.8,
        asset: {
          key: "kitten_kiki",
          filename: "kitten-kiki.bin",
          label: "Kiki voice embedding",
          bytes: 409_600,
          sha256: "4038768964607180b8e11e510056b9922b30b765a0f151517047143c56ff700b",
          localPath: "./local-models/kitten08/voices/kiki.bin",
      sourceSig: "4162BBvLmZ2vpyMviqMqyFWFWH6YkpQH5NKvbVdhvjKJeTxoKgX4rdjRpXFaz1tYWj7MZ3VCd8fxph31AwbZzNNj",
        },
      },
      {
        id: "leo",
        label: "Leo",
        accent: "US",
        gender: "male",
        speedPrior: 0.8,
        asset: {
          key: "kitten_leo",
          filename: "kitten-leo.bin",
          label: "Leo voice embedding",
          bytes: 409_600,
          sha256: "106a8a5a8a02b82220cca9f467d638c8558e6e3d8f54b59ea54b326cbc91502d",
          localPath: "./local-models/kitten08/voices/leo.bin",
      sourceSig: "4CyGgFLNw9xqj7NstVHHf7wUmEj3DNvMUhVoRYzLUF5dt8w9LpjRSvUaTo1JhvoQyqr7FC51YExW7RmCE48jSP8v",
        },
      },
    ],
  },
] as const;

export const MOONSHINE_STT_MODEL = {
  id: "moonshine-tiny-int8",
  displayName: "Moonshine-Tiny (INT8)",
  shortName: "Moonshine-Tiny",
  sampleRate: 16_000,
  numLayers: 6,
  numHeads: 8,
  headDim: 36,
  bosTokenId: 1,
  eosTokenId: 2,
  totalBytes: 7_919_835 + 20_189_512 + 307_260,
  encoder: {
    key: "moonshine_encoder",
    filename: "moonshine-tiny-encoder-int8.onnx",
    label: "Moonshine-Tiny encoder (INT8)",
    bytes: 7_919_835,
    sha256: "2981b85cfd6a4647ec37fe139e268cbc2c8a24102bf1fbb70dedeb7964995be8",
    localPath: "./local-models/moonshine/encoder_model_int8.onnx",
      sourceSig: "3UZwPtqCRshwwbeHsaXoF9LiLFwZin7CBQpqk2kf7PyH8ok7Bs1jgmS6mvpd8NjbavjUFNAac9EyKwtzYhz6pGU1",
  } satisfies VoiceAssetSpec,
  decoder: {
    key: "moonshine_decoder",
    filename: "moonshine-tiny-decoder-int8.onnx",
    label: "Moonshine-Tiny decoder (INT8)",
    bytes: 20_189_512,
    sha256: "bd126e9e95c62b2236116f676f80877ddde488599631014149f92196cd8ae3a7",
    localPath: "./local-models/moonshine/decoder_model_merged_int8.onnx",
      sourceSig: "3xnFHx8khq5trNpLiKmTfArE6Nzqf6qoKJkFdZUZCa1uNrU5dp5xJZ9xCFayfsWp1W2MrWjNSHKwcE1CS9Y4ZrTi",
  } satisfies VoiceAssetSpec,
  vocab: {
    key: "moonshine_vocab",
    filename: "moonshine-tiny-vocab.json",
    label: "Moonshine-Tiny tokenizer vocab",
    bytes: 307_260,
    sha256: "608ca83fc874507e0ff72d0505dc39d9cc95b100e0ce979dbc1625aedd94b532",
    localPath: "./local-models/moonshine/vocab.json",
      sourceSig: "2aa7b9JoowLneAiKAToiW3skR5kRo2g8Nz85yoscvZ7P7Gdcutfx28uyWYT6k8fH9Lyc9SuGDAXHbdXByVk54EjH",
  } satisfies VoiceAssetSpec,
} as const;

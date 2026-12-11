export type NeuralVoiceId = "af_heart" | "am_michael" | "bf_emma";

interface WarmupRequest {
  readonly type: "warmup";
  readonly id: number;
  readonly origin: string;
}

interface TranscribeRequest {
  readonly type: "transcribe";
  readonly id: number;
  readonly origin: string;
  readonly audio: Float32Array;
}

interface SpeakRequest {
  readonly type: "speak";
  readonly id: number;
  readonly origin: string;
  readonly text: string;
  readonly voice: NeuralVoiceId;
  readonly speed?: number;
}

type WorkerRequest = WarmupRequest | TranscribeRequest | SpeakRequest;

const KOKORO_MODEL_ID = "onnx-community/Kokoro-82M-v1.0-ONNX";
const WHISPER_MODEL_ID = "onnx-community/whisper-tiny.en";

let modelOrigin = "";
let fetchPatched = false;

type KokoroInstance = {
  generate: (
    text: string,
    opts?: { voice?: NeuralVoiceId; speed?: number },
  ) => Promise<{ audio: Float32Array; sampling_rate: number }>;
};

type AsrPipeline = (
  audio: Float32Array,
  options?: Record<string, unknown>,
) => Promise<{ text?: string } | Array<{ text?: string }>>;

let kokoroPromise: Promise<{ tts: KokoroInstance; backend: "webgpu" | "wasm" }> | null = null;
let whisperPromise: Promise<AsrPipeline> | null = null;

function installLocalFetchProxy(origin: string) {
  if (origin) {
    modelOrigin = origin.replace(/\/+$/, "");
  }
  if (fetchPatched) return;
  fetchPatched = true;

  const nativeFetch = globalThis.fetch.bind(globalThis);
  globalThis.fetch = (input: RequestInfo | URL, init?: RequestInit): Promise<Response> => {
    const rawUrl =
      typeof input === "string"
        ? input
        : input instanceof URL
          ? input.href
          : input.url;

    const hfMatch = /^https:\/\/huggingface\.co\/(onnx-community\/[^/]+)\/resolve\/main\/(.+)$/.exec(
      rawUrl,
    );
    if (hfMatch && modelOrigin) {
      const localUrl = `${modelOrigin}/local-models/${hfMatch[1]}/${hfMatch[2]}`;
      return nativeFetch(localUrl, init);
    }

    return nativeFetch(input, init);
  };
}

function postProgress(stage: "tts" | "stt", label: string, pct: number) {
  self.postMessage({
    type: "progress",
    stage,
    label,
    pct: Math.max(0, Math.min(100, Math.round(pct))),
  });
}

async function hasWebGpu(): Promise<boolean> {
  try {
    const nav = globalThis.navigator as Navigator & {
      gpu?: { requestAdapter?: () => Promise<unknown | null> };
    };
    if (!nav?.gpu?.requestAdapter) return false;
    const adapter = await nav.gpu.requestAdapter();
    return Boolean(adapter);
  } catch {
    return false;
  }
}

async function getKokoro(): Promise<{ tts: KokoroInstance; backend: "webgpu" | "wasm" }> {
  if (!kokoroPromise) {
    kokoroPromise = (async () => {
      const kokoroMod = await import("kokoro-js");
      if (await hasWebGpu()) {
        try {
          postProgress("tts", "Loading Kokoro-82M WebGPU (fp32)...", 10);
          const tts = await kokoroMod.KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
            dtype: "fp32",
            device: "webgpu",
            progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
              if (typeof info?.progress === "number") {
                postProgress(
                  "tts",
                  `Loading Kokoro-82M WebGPU (${info.file ? info.file.split("/").pop() : "weights"})...`,
                  info.progress,
                );
              }
            },
          });
          postProgress("tts", "Kokoro-82M WebGPU ready", 100);
          return { tts: tts as unknown as KokoroInstance, backend: "webgpu" as const };
        } catch (err) {
          console.warn("[weights.sol] Kokoro WebGPU fp32 failed, falling back to WASM q8:", err);
        }
      }

      postProgress("tts", "Loading Kokoro-82M q8 (88 MiB local WASM)...", 10);
      const tts = await kokoroMod.KokoroTTS.from_pretrained(KOKORO_MODEL_ID, {
        dtype: "q8",
        device: "wasm",
        progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
          if (typeof info?.progress === "number") {
            postProgress(
              "tts",
              `Loading Kokoro-82M q8 (${info.file ? info.file.split("/").pop() : "weights"})...`,
              info.progress,
            );
          }
        },
      });
      postProgress("tts", "Kokoro-82M q8 ready", 100);
      return { tts: tts as unknown as KokoroInstance, backend: "wasm" as const };
    })().catch((error) => {
      kokoroPromise = null;
      throw error;
    });
  }
  return kokoroPromise;
}

async function getWhisper(): Promise<AsrPipeline> {
  if (!whisperPromise) {
    whisperPromise = (async () => {
      postProgress("stt", "Loading Whisper-tiny.en STT (39 MiB local ONNX)...", 8);
      const tf = await import("@huggingface/transformers");
      tf.env.allowLocalModels = false;
      tf.env.allowRemoteModels = true;
      if (tf.env.backends?.onnx?.wasm) {
        tf.env.backends.onnx.wasm.numThreads = 1;
      }
      const asr = await tf.pipeline("automatic-speech-recognition", WHISPER_MODEL_ID, {
        dtype: "q8",
        device: "wasm",
        progress_callback: (info: { status?: string; progress?: number; file?: string }) => {
          if (typeof info?.progress === "number") {
            postProgress(
              "stt",
              `Loading Whisper-tiny.en (${info.file ? info.file.split("/").pop() : "weights"})...`,
              info.progress,
            );
          }
        },
      });
      postProgress("stt", "Whisper-tiny.en STT ready", 100);
      return asr as unknown as AsrPipeline;
    })().catch((error) => {
      whisperPromise = null;
      throw error;
    });
  }
  return whisperPromise;
}

self.onmessage = async (event: MessageEvent<WorkerRequest>) => {
  const msg = event.data;
  installLocalFetchProxy(msg.origin);

  try {
    if (msg.type === "warmup") {
      const { backend } = await getKokoro();
      await getWhisper();
      self.postMessage({ type: "response", id: msg.id, ok: true, backend });
      return;
    }

    if (msg.type === "transcribe") {
      const asr = await getWhisper();
      const startedAt = performance.now();
      const out = await asr(msg.audio, {
        chunk_length_s: 30,
        stride_length_s: 5,
      });
      const latencyMs = Math.round(performance.now() - startedAt);
      const rawText = Array.isArray(out) ? out[0]?.text ?? "" : out?.text ?? "";
      const text = rawText.replace(/\[BLANK_AUDIO\]/gi, "").trim();
      self.postMessage({
        type: "response",
        id: msg.id,
        ok: true,
        text,
        latencyMs,
      });
      return;
    }

    if (msg.type === "speak") {
      const { tts, backend } = await getKokoro();
      const startedAt = performance.now();
      const result = await tts.generate(msg.text, {
        voice: msg.voice,
        speed: msg.speed ?? 1.05,
      });
      const latencyMs = Math.round(performance.now() - startedAt);
      const audioCopy = new Float32Array(result.audio);
      self.postMessage(
        {
          type: "response",
          id: msg.id,
          ok: true,
          audio: audioCopy,
          sampleRate: result.sampling_rate || 24000,
          latencyMs,
          backend,
        },
        { transfer: [audioCopy.buffer] },
      );
    }
  } catch (error) {
    self.postMessage({
      type: "response",
      id: msg.id,
      ok: false,
      error: error instanceof Error ? error.message : String(error),
    });
  }
};

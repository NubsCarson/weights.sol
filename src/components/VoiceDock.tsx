import { useCallback, useEffect, useRef, useState } from "react";
import {
  NEURAL_VOICES,
  cleanTextForVoice,
  decodeAudioBlobTo16kMono,
  getSharedNeuralVoiceClient,
  isLikelyWhisperHallucination,
  playPcmAudio,
  splitVoiceSentences,
  type NeuralVoiceId,
  type NeuralVoiceProgress,
  type VoiceEngineMode,
} from "../voice-engine.ts";
import { VolumeIcon } from "./Icons.tsx";

export interface VoiceTurnResult {
  readonly replyText: string;
  readonly tokensPerSecond: number;
  readonly modelName: string;
}

export type VoicePhase =
  | "idle"
  | "loading"
  | "listening"
  | "transcribing"
  | "thinking"
  | "generating"
  | "speaking";

interface SpeechRecognitionAlternativeLike {
  readonly transcript: string;
}

interface SpeechRecognitionResultLike {
  readonly isFinal: boolean;
  readonly [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  readonly results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionInstanceLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: ((event: { error?: string }) => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
  abort: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstanceLike;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition ?? win.webkitSpeechRecognition ?? null;
}

const SAMPLE_VOICE_LINE =
  "Hey, I am running locally in your browser from permanent Solana weights.";

interface UseVoiceSessionOptions {
  readonly active: boolean;
  readonly onRunVoiceTurn: (
    spokenText: string,
    signal: AbortSignal,
  ) => Promise<VoiceTurnResult | null>;
}

export function useVoiceSession({ active, onRunVoiceTurn }: UseVoiceSessionOptions) {
  const [mode, setMode] = useState<VoiceEngineMode>("browser");
  const [neuralVoice, setNeuralVoice] = useState<NeuralVoiceId>("af_heart");
  const [phase, setPhase] = useState<VoicePhase>("idle");
  const [muted, setMuted] = useState(false);
  const [orbLevel, setOrbLevel] = useState(0);
  const [loadProgress, setLoadProgress] = useState<NeuralVoiceProgress | null>(null);
  const [interimText, setInterimText] = useState("");
  const [metricsText, setMetricsText] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [speechDetected, setSpeechDetected] = useState(false);

  const activeRef = useRef(active);
  const modeRef = useRef(mode);
  const voiceRef = useRef(neuralVoice);
  const mutedRef = useRef(muted);
  const runTurnRef = useRef(onRunVoiceTurn);
  const sessionTokenRef = useRef(0);

  const browserRecRef = useRef<SpeechRecognitionInstanceLike | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const micAudioCtxRef = useRef<AudioContext | null>(null);
  const vadTimerRef = useRef<number | null>(null);
  const abortTurnRef = useRef<AbortController | null>(null);
  const browserSpeakTimerRef = useRef<number | null>(null);

  activeRef.current = active;
  modeRef.current = mode;
  voiceRef.current = neuralVoice;
  mutedRef.current = muted;
  runTurnRef.current = onRunVoiceTurn;

  const stopAudioAndMic = useCallback(() => {
    abortTurnRef.current?.abort();
    abortTurnRef.current = null;

    if (browserRecRef.current) {
      try {
        browserRecRef.current.onresult = null;
        browserRecRef.current.onerror = null;
        browserRecRef.current.onend = null;
        browserRecRef.current.abort();
      } catch {
        // ignore
      }
      browserRecRef.current = null;
    }

    if (vadTimerRef.current !== null) {
      window.clearInterval(vadTimerRef.current);
      vadTimerRef.current = null;
    }

    if (mediaRecorderRef.current) {
      try {
        mediaRecorderRef.current.ondataavailable = null;
        mediaRecorderRef.current.onstop = null;
        if (mediaRecorderRef.current.state !== "inactive") {
          mediaRecorderRef.current.stop();
        }
      } catch {
        // ignore
      }
      mediaRecorderRef.current = null;
    }

    if (mediaStreamRef.current) {
      for (const track of mediaStreamRef.current.getTracks()) {
        track.stop();
      }
      mediaStreamRef.current = null;
    }

    if (micAudioCtxRef.current) {
      void micAudioCtxRef.current.close().catch(() => {});
      micAudioCtxRef.current = null;
    }

    if (browserSpeakTimerRef.current !== null) {
      window.clearInterval(browserSpeakTimerRef.current);
      browserSpeakTimerRef.current = null;
    }

    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }

    setSpeechDetected(false);
    setInterimText("");
    setOrbLevel(0);
  }, []);

  const speakBrowserText = useCallback(async (text: string, signal: AbortSignal) => {
    if (
      signal.aborted ||
      typeof window === "undefined" ||
      !("speechSynthesis" in window) ||
      typeof SpeechSynthesisUtterance === "undefined"
    ) {
      return;
    }

    const clean = cleanTextForVoice(text);
    if (!clean) return;

    window.speechSynthesis.cancel();

    return new Promise<void>((resolve) => {
      let settled = false;

      const finish = () => {
        if (settled) return;
        settled = true;
        if (browserSpeakTimerRef.current !== null) {
          window.clearInterval(browserSpeakTimerRef.current);
          browserSpeakTimerRef.current = null;
        }
        setOrbLevel(0);
        signal.removeEventListener("abort", onAbort);
        resolve();
      };

      const onAbort = () => {
        window.speechSynthesis.cancel();
        finish();
      };
      signal.addEventListener("abort", onAbort, { once: true });

      const utterance = new SpeechSynthesisUtterance(clean);
      const voices = window.speechSynthesis.getVoices();
      const preferredVoice =
        voices.find((v) => v.localService && /samantha|ava|zoe|allison|daniel|alex/i.test(v.name)) ??
        voices.find((v) => v.localService && /^en/i.test(v.lang)) ??
        voices.find((v) => /^en/i.test(v.lang));
      if (preferredVoice) {
        utterance.voice = preferredVoice;
      }
      utterance.rate = 1.04;
      utterance.onstart = () => {
        browserSpeakTimerRef.current = window.setInterval(() => {
          setOrbLevel(0.25 + Math.random() * 0.45);
        }, 90);
      };
      utterance.onend = finish;
      utterance.onerror = finish;
      window.speechSynthesis.speak(utterance);
    });
  }, []);

  const speakNeuralSmooth = useCallback(
    async (
      text: string,
      voice: NeuralVoiceId,
      signal: AbortSignal,
      onAudioStart: () => void,
    ): Promise<{ latencyMs: number; backend: "webgpu" | "wasm" }> => {
      const cleaned = cleanTextForVoice(text);
      if (!cleaned) return { latencyMs: 0, backend: "wasm" };

      const client = getSharedNeuralVoiceClient();
      const backend = client.getBackend();

      // On CPU WASM, synthesize the whole concise reply in ONE continuous buffer
      // so there is NEVER an awkward pause between sentences.
      // On WebGPU (10x faster than real-time), stream sentences with zero gaps!
      if (backend !== "webgpu") {
        const synth = await client.speak(cleaned, voice, 1.05);
        if (signal.aborted) return { latencyMs: synth.latencyMs, backend: synth.backend };
        onAudioStart();
        await playPcmAudio({
          audio: synth.audio,
          sampleRate: synth.sampleRate,
          onLevel: (lvl) => setOrbLevel(lvl),
          signal,
        });
        return { latencyMs: synth.latencyMs, backend: synth.backend };
      }

      const sentences = splitVoiceSentences(cleaned);
      if (sentences.length === 0) return { latencyMs: 0, backend };

      let firstLatencyMs = 0;
      let nextSynthPromise: Promise<{
        audio: Float32Array;
        sampleRate: number;
        latencyMs: number;
        backend: "webgpu" | "wasm";
      }> | null = client.speak(sentences[0], voice, 1.05);

      for (let i = 0; i < sentences.length; i += 1) {
        if (signal.aborted || !nextSynthPromise) break;
        const synth = await nextSynthPromise;
        if (signal.aborted) break;
        if (i === 0) {
          firstLatencyMs = synth.latencyMs;
          onAudioStart();
        }
        nextSynthPromise =
          i + 1 < sentences.length ? client.speak(sentences[i + 1], voice, 1.05) : null;

        await playPcmAudio({
          audio: synth.audio,
          sampleRate: synth.sampleRate,
          onLevel: (lvl) => setOrbLevel(lvl),
          signal,
        });
      }

      return { latencyMs: firstLatencyMs, backend };
    },
    [],
  );

  const startListeningRef = useRef<() => void>(() => {});

  const processUserUtterance = useCallback(
    async (spokenText: string, sttMs: number | null, token: number) => {
      const cleanedInput = spokenText.trim();
      if (!cleanedInput || token !== sessionTokenRef.current || !activeRef.current) {
        if (token === sessionTokenRef.current && activeRef.current && !mutedRef.current) {
          startListeningRef.current();
        }
        return;
      }

      const controller = new AbortController();
      abortTurnRef.current = controller;

      setInterimText("");
      setVoiceError(null);
      setPhase("thinking");
      setOrbLevel(0.18);

      try {
        const result = await runTurnRef.current(cleanedInput, controller.signal);
        if (controller.signal.aborted || token !== sessionTokenRef.current || !activeRef.current) {
          return;
        }
        if (!result || !result.replyText.trim()) {
          if (!mutedRef.current) {
            startListeningRef.current();
          } else {
            setPhase("idle");
          }
          return;
        }

        const parts: string[] = [];
        parts.push(sttMs !== null ? `Whisper ${sttMs}ms` : "Browser STT");
        if (result.tokensPerSecond > 0) {
          parts.push(`${result.modelName} ${result.tokensPerSecond.toFixed(0)} tok/s`);
        }

        if (modeRef.current === "neural") {
          const client = getSharedNeuralVoiceClient();
          if (!client.isReady()) {
            setPhase("loading");
            await client.warmup();
            setLoadProgress(null);
            if (controller.signal.aborted || token !== sessionTokenRef.current) return;
          }
          setPhase("generating");
          setMetricsText(`${parts.join(" · ")} · Kokoro...`);
          const { latencyMs, backend } = await speakNeuralSmooth(
            result.replyText,
            voiceRef.current,
            controller.signal,
            () => setPhase("speaking"),
          );
          if (!controller.signal.aborted) {
            parts.push(`Kokoro ${backend.toUpperCase()} ${latencyMs}ms`);
            setMetricsText(parts.join(" · "));
          }
        } else {
          setPhase("speaking");
          parts.push("Browser TTS");
          setMetricsText(parts.join(" · "));
          await speakBrowserText(result.replyText, controller.signal);
        }

        if (controller.signal.aborted || token !== sessionTokenRef.current || !activeRef.current) {
          return;
        }

        if (!mutedRef.current) {
          startListeningRef.current();
        } else {
          setPhase("idle");
        }
      } catch (error) {
        if (controller.signal.aborted || token !== sessionTokenRef.current) {
          return;
        }
        setVoiceError(
          error instanceof Error ? error.message : "Voice turn failed. Try speaking again.",
        );
        setPhase("idle");
      }
    },
    [speakBrowserText, speakNeuralSmooth],
  );

  const startBrowserListening = useCallback(
    (token: number) => {
      const Ctor = getSpeechRecognitionCtor();
      if (!Ctor) {
        setVoiceError("Web Speech STT unavailable here. Switch to Voice B · Neural in Voice settings.");
        setPhase("idle");
        return;
      }

      setPhase("listening");
      setVoiceError(null);
      setSpeechDetected(false);
      setInterimText("");

      const rec = new Ctor();
      rec.continuous = false;
      rec.interimResults = true;
      rec.lang = navigator.language || "en-US";

      let latestFinal = "";
      let latestInterim = "";
      let fatalError = false;
      let handedOff = false;

      rec.onresult = (event) => {
        if (token !== sessionTokenRef.current) return;
        let finalText = "";
        let interim = "";
        for (let i = 0; i < event.results.length; i += 1) {
          const chunk = event.results[i][0]?.transcript ?? "";
          if (event.results[i].isFinal) {
            finalText += chunk;
          } else {
            interim += chunk;
          }
        }
        latestFinal = finalText.trim();
        latestInterim = interim.trim();
        const preview = `${latestFinal} ${latestInterim}`.trim();
        if (preview) {
          setSpeechDetected(true);
          setInterimText(preview);
          setOrbLevel(0.45);
        }
      };

      rec.onerror = (event) => {
        if (token !== sessionTokenRef.current) return;
        const code = event?.error || "";
        if (code === "no-speech" || code === "aborted") {
          return;
        }
        fatalError = true;
        if (code === "network") {
          setVoiceError(
            "Browser cloud SpeechRecognition blocked (common in Brave). Switch to Voice B · Neural in top-right sliders for 100% local Whisper.",
          );
          setMuted(true);
          mutedRef.current = true;
          setPhase("idle");
          return;
        }
        if (code === "not-allowed" || code === "service-not-allowed") {
          setVoiceError("Microphone permission denied.");
          setMuted(true);
          mutedRef.current = true;
          setPhase("idle");
          return;
        }
        setVoiceError(`Browser speech error (${code || "unknown"}). Try Voice B · Neural.`);
        setPhase("idle");
      };

      rec.onend = () => {
        if (token !== sessionTokenRef.current || !activeRef.current) return;
        browserRecRef.current = null;
        setOrbLevel(0);
        if (fatalError) return;

        const spoken = (latestFinal || latestInterim).trim();
        if (spoken && !handedOff) {
          handedOff = true;
          void processUserUtterance(spoken, null, token);
          return;
        }
        if (!mutedRef.current && modeRef.current === "browser") {
          window.setTimeout(() => {
            if (token === sessionTokenRef.current && activeRef.current && !mutedRef.current) {
              startListeningRef.current();
            }
          }, 300);
        } else {
          setPhase("idle");
        }
      };

      browserRecRef.current = rec;
      try {
        rec.start();
      } catch {
        setVoiceError("Could not start microphone listener.");
        setPhase("idle");
      }
    },
    [processUserUtterance],
  );

  const startNeuralListening = useCallback(
    async (token: number) => {
      const client = getSharedNeuralVoiceClient();
      if (!client.isReady()) {
        setPhase("loading");
        setVoiceError(null);
        try {
          await client.warmup();
        } catch (error) {
          if (token !== sessionTokenRef.current) return;
          setVoiceError(
            error instanceof Error
              ? error.message
              : "Could not load local Whisper + Kokoro ONNX weights.",
          );
          setPhase("idle");
          return;
        }
        setLoadProgress(null);
      }

      if (token !== sessionTokenRef.current || !activeRef.current || mutedRef.current) {
        setPhase("idle");
        return;
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        setVoiceError("Microphone capture is unavailable in this browser.");
        setPhase("idle");
        return;
      }

      let stream: MediaStream;
      try {
        stream = await navigator.mediaDevices.getUserMedia({
          audio: {
            echoCancellation: true,
            noiseSuppression: true,
            autoGainControl: true,
          },
        });
      } catch {
        if (token !== sessionTokenRef.current) return;
        setVoiceError("Microphone permission denied.");
        setMuted(true);
        mutedRef.current = true;
        setPhase("idle");
        return;
      }

      if (token !== sessionTokenRef.current || !activeRef.current || mutedRef.current) {
        for (const track of stream.getTracks()) track.stop();
        return;
      }

      mediaStreamRef.current = stream;
      setPhase("listening");
      setVoiceError(null);
      setSpeechDetected(false);

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const audioCtx = new AudioCtx();
      micAudioCtxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 512;
      source.connect(analyser);
      const timeData = new Float32Array(analyser.fftSize);

      const chunks: Blob[] = [];
      const mimeType =
        typeof MediaRecorder !== "undefined" &&
        MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
          ? "audio/webm;codecs=opus"
          : typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported("audio/webm")
            ? "audio/webm"
            : "";

      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunks.push(ev.data);
        }
      };

      let hasSpoken = false;
      let speechFrames = 0;
      let lastSpeechAt = 0;
      let peakRms = 0;
      let floorSum = 0;
      let floorSamples = 0;
      let noiseFloor = 0.012;
      let userTriggeredStop = false;
      const startedAt = performance.now();

      (recorder as unknown as { __markManualStop?: () => void }).__markManualStop = () => {
        userTriggeredStop = true;
      };

      recorder.onstop = async () => {
        if (vadTimerRef.current !== null) {
          window.clearInterval(vadTimerRef.current);
          vadTimerRef.current = null;
        }
        for (const track of stream.getTracks()) track.stop();
        if (mediaStreamRef.current === stream) mediaStreamRef.current = null;
        void audioCtx.close().catch(() => {});
        if (micAudioCtxRef.current === audioCtx) micAudioCtxRef.current = null;
        if (mediaRecorderRef.current === recorder) mediaRecorderRef.current = null;

        if (token !== sessionTokenRef.current || !activeRef.current) return;

        // If nobody actually spoke, never send silence to Whisper - just keep listening cleanly!
        if (!hasSpoken && !userTriggeredStop) {
          if (!mutedRef.current) {
            startListeningRef.current();
          } else {
            setPhase("idle");
          }
          return;
        }

        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        if (blob.size < 1600) {
          if (!mutedRef.current) {
            startListeningRef.current();
          } else {
            setPhase("idle");
          }
          return;
        }

        setPhase("transcribing");
        setOrbLevel(0.16);
        try {
          const pcm = await decodeAudioBlobTo16kMono(blob);
          if (token !== sessionTokenRef.current || !activeRef.current) return;
          const res = await client.transcribe(pcm);
          if (token !== sessionTokenRef.current || !activeRef.current) return;
          if (isLikelyWhisperHallucination(res.text, peakRms)) {
            if (!mutedRef.current) {
              startListeningRef.current();
            } else {
              setPhase("idle");
            }
            return;
          }
          await processUserUtterance(res.text, res.latencyMs, token);
        } catch (error) {
          if (token !== sessionTokenRef.current) return;
          setVoiceError(
            error instanceof Error ? error.message : "Local Whisper transcription failed.",
          );
          setPhase("idle");
        }
      };

      recorder.start(150);

      vadTimerRef.current = window.setInterval(() => {
        if (token !== sessionTokenRef.current || !activeRef.current) return;
        analyser.getFloatTimeDomainData(timeData);
        let sum = 0;
        for (let i = 0; i < timeData.length; i += 1) {
          sum += timeData[i] * timeData[i];
        }
        const rms = Math.sqrt(sum / timeData.length);
        const now = performance.now();
        const elapsedMs = now - startedAt;

        // Calibrate room noise floor for first 360ms
        if (elapsedMs < 360) {
          floorSum += rms;
          floorSamples += 1;
          noiseFloor = Math.min(0.035, Math.max(0.008, floorSum / Math.max(1, floorSamples)));
          setOrbLevel(Math.min(0.15, rms * 4));
          return;
        }

        const threshold = Math.max(0.024, noiseFloor * 2.5);
        setOrbLevel(Math.min(1, Math.max(0, (rms - noiseFloor * 0.8) * 9)));

        if (rms > peakRms) peakRms = rms;
        if (rms > threshold) {
          speechFrames += 1;
          lastSpeechAt = now;
          if (speechFrames >= 4 && !hasSpoken) {
            hasSpoken = true;
            setSpeechDetected(true);
          }
        }

        const silenceMs = hasSpoken ? now - lastSpeechAt : 0;
        // Stop automatically after 1.15s of silence once user finishes speaking, or refresh rolling buffer if quiet for 12s
        if ((hasSpoken && silenceMs >= 1150) || (!hasSpoken && elapsedMs >= 12000) || elapsedMs >= 20000) {
          if (recorder.state === "recording") {
            recorder.stop();
          }
        }
      }, 60);
    },
    [processUserUtterance],
  );

  const startListening = useCallback(() => {
    stopAudioAndMic();
    sessionTokenRef.current += 1;
    const token = sessionTokenRef.current;

    if (!activeRef.current || mutedRef.current) {
      setPhase("idle");
      return;
    }

    if (modeRef.current === "neural") {
      void startNeuralListening(token);
    } else {
      startBrowserListening(token);
    }
  }, [startBrowserListening, startNeuralListening, stopAudioAndMic]);

  startListeningRef.current = startListening;

  useEffect(() => {
    const client = getSharedNeuralVoiceClient();
    return client.onProgress((ev) => setLoadProgress(ev));
  }, []);

  useEffect(() => {
    if (!active) {
      sessionTokenRef.current += 1;
      stopAudioAndMic();
      setPhase("idle");
      setVoiceError(null);
      setMetricsText("");
      return;
    }

    setMuted(false);
    mutedRef.current = false;
    setVoiceError(null);
    startListening();

    return () => {
      sessionTokenRef.current += 1;
      stopAudioAndMic();
    };
  }, [active, mode, startListening, stopAudioAndMic]);

  const submitTypedVoicePrompt = useCallback(
    (text: string) => {
      if (!activeRef.current || !text.trim()) return;
      stopAudioAndMic();
      sessionTokenRef.current += 1;
      const token = sessionTokenRef.current;
      void processUserUtterance(text, null, token);
    },
    [processUserUtterance, stopAudioAndMic],
  );

  const sampleVoice = useCallback(async () => {
    stopAudioAndMic();
    sessionTokenRef.current += 1;
    const token = sessionTokenRef.current;
    const controller = new AbortController();
    abortTurnRef.current = controller;

    setVoiceError(null);

    try {
      if (modeRef.current === "neural") {
        const client = getSharedNeuralVoiceClient();
        if (!client.isReady()) {
          setPhase("loading");
          await client.warmup();
          setLoadProgress(null);
        }
        if (controller.signal.aborted || token !== sessionTokenRef.current) return;
        setPhase("generating");
        const synth = await client.speak(SAMPLE_VOICE_LINE, voiceRef.current, 1.05);
        if (controller.signal.aborted || token !== sessionTokenRef.current) return;
        setPhase("speaking");
        const label =
          NEURAL_VOICES.find((v) => v.id === voiceRef.current)?.label ?? voiceRef.current;
        setMetricsText(`Kokoro ${synth.backend.toUpperCase()} (${label}) · ${synth.latencyMs}ms`);
        await playPcmAudio({
          audio: synth.audio,
          sampleRate: synth.sampleRate,
          onLevel: (lvl) => setOrbLevel(lvl),
          signal: controller.signal,
        });
      } else {
        setPhase("speaking");
        setMetricsText("Browser TTS (0 SOL)");
        await speakBrowserText(SAMPLE_VOICE_LINE, controller.signal);
      }

      if (!controller.signal.aborted && token === sessionTokenRef.current && activeRef.current) {
        if (!mutedRef.current) {
          startListening();
        } else {
          setPhase("idle");
        }
      }
    } catch (error) {
      if (!controller.signal.aborted && token === sessionTokenRef.current) {
        setVoiceError(error instanceof Error ? error.message : "Could not play voice sample.");
        setPhase("idle");
      }
    }
  }, [speakBrowserText, startListening, stopAudioAndMic]);

  const handleOrbClick = useCallback(() => {
    if (phase === "speaking" || phase === "thinking" || phase === "generating") {
      setMuted(false);
      mutedRef.current = false;
      startListening();
      return;
    }
    if (phase === "listening") {
      if (modeRef.current === "neural" && mediaRecorderRef.current?.state === "recording") {
        const rec = mediaRecorderRef.current as unknown as {
          __markManualStop?: () => void;
          stop: () => void;
        };
        rec.__markManualStop?.();
        rec.stop();
        return;
      }
      if (modeRef.current === "browser" && browserRecRef.current) {
        browserRecRef.current.stop();
        return;
      }
    }
    if (phase === "idle") {
      setMuted(false);
      mutedRef.current = false;
      startListening();
    }
  }, [phase, startListening]);

  const toggleMute = useCallback(() => {
    if (mutedRef.current) {
      setMuted(false);
      mutedRef.current = false;
      startListening();
    } else {
      setMuted(true);
      mutedRef.current = true;
      sessionTokenRef.current += 1;
      stopAudioAndMic();
      setPhase("idle");
    }
  }, [startListening, stopAudioAndMic]);

  return {
    mode,
    setMode,
    neuralVoice,
    setNeuralVoice,
    phase,
    muted,
    orbLevel,
    loadProgress,
    interimText,
    metricsText,
    voiceError,
    speechDetected,
    toggleMute,
    handleOrbClick,
    sampleVoice,
    submitTypedVoicePrompt,
  };
}

interface VoiceOrbDockProps {
  readonly phase: VoicePhase;
  readonly muted: boolean;
  readonly orbLevel: number;
  readonly mode: VoiceEngineMode;
  readonly loadProgress: NeuralVoiceProgress | null;
  readonly interimText: string;
  readonly voiceError: string | null;
  readonly speechDetected: boolean;
  readonly onOrbClick: () => void;
  readonly onSwitchToNeural: () => void;
}

export function VoiceOrbDock({
  phase,
  muted,
  orbLevel,
  mode,
  loadProgress,
  interimText,
  voiceError,
  speechDetected,
  onOrbClick,
  onSwitchToNeural,
}: VoiceOrbDockProps) {
  const orbScale = (1 + orbLevel * 0.16).toFixed(3);

  const phaseLabel = (() => {
    if (phase === "loading") {
      return loadProgress
        ? `${loadProgress.label} (${loadProgress.pct}%)`
        : "Loading Whisper + Kokoro...";
    }
    if (phase === "transcribing") return "Transcribing...";
    if (phase === "thinking") return "Thinking...";
    if (phase === "generating") return "Generating voice...";
    if (phase === "speaking") return "Speaking";
    if (phase === "listening") {
      return speechDetected && mode === "neural"
        ? "Listening... pause or tap to send"
        : "Listening";
    }
    return muted ? "Mic muted" : "Tap orb to talk";
  })();

  const orbAriaLabel =
    phase === "speaking"
      ? "Speaking - tap to interrupt"
      : phase === "listening"
        ? "Listening - tap to send"
        : muted
          ? "Microphone muted - tap to unmute"
          : "Voice orb";

  return (
    <div className="voice-dock" data-phase={phase}>
      {voiceError ? (
        <div className="voice-dock-alert" role="alert">
          <span>{voiceError}</span>
          {mode === "browser" ? (
            <button
              type="button"
              className="voice-dock-switch-btn"
              onClick={onSwitchToNeural}
            >
              Use Voice B (Local)
            </button>
          ) : null}
        </div>
      ) : interimText ? (
        <div className="voice-dock-hint" aria-live="polite">
          “{interimText}”
        </div>
      ) : null}

      <button
        type="button"
        className="voice-sphere-btn"
        data-phase={phase}
        data-muted={muted ? "true" : "false"}
        aria-label={orbAriaLabel}
        title={orbAriaLabel}
        onClick={onOrbClick}
        style={{ transform: `scale(${orbScale})` }}
      >
        <span className="voice-sphere-cloud voice-sphere-cloud-a" />
        <span className="voice-sphere-cloud voice-sphere-cloud-b" />
        <span className="voice-sphere-glow" />
      </button>

      <span className="voice-phase-label" aria-live="polite">
        {phaseLabel}
      </span>
    </div>
  );
}

interface VoiceSettingsPopoverProps {
  readonly open: boolean;
  readonly mode: VoiceEngineMode;
  readonly neuralVoice: NeuralVoiceId;
  readonly phase: VoicePhase;
  readonly metricsText: string;
  readonly onChangeMode: (mode: VoiceEngineMode) => void;
  readonly onChangeNeuralVoice: (voice: NeuralVoiceId) => void;
  readonly onSampleVoice: () => void;
  readonly onClose: () => void;
}

export function VoiceSettingsPopover({
  open,
  mode,
  neuralVoice,
  phase,
  metricsText,
  onChangeMode,
  onChangeNeuralVoice,
  onSampleVoice,
  onClose,
}: VoiceSettingsPopoverProps) {
  const ref = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!open) return;
    function onPointerDown(event: MouseEvent) {
      if (ref.current && !ref.current.contains(event.target as Node)) {
        const target = event.target as HTMLElement | null;
        if (target?.closest('[data-voice-settings-trigger="true"]')) return;
        onClose();
      }
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    window.addEventListener("mousedown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    return () => {
      window.removeEventListener("mousedown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div ref={ref} className="voice-settings-popover" role="dialog" aria-label="Voice settings">
      <div className="voice-settings-section">
        <span className="voice-settings-label">Voice engine</span>
        <div className="voice-settings-options">
          <button
            type="button"
            className="voice-settings-option"
            data-active={mode === "browser" ? "true" : "false"}
            onClick={() => onChangeMode("browser")}
          >
            <span className="voice-opt-title">Voice A · Browser</span>
            <span className="voice-opt-desc">0 SOL · Native OS speech</span>
          </button>
          <button
            type="button"
            className="voice-settings-option"
            data-active={mode === "neural" ? "true" : "false"}
            onClick={() => onChangeMode("neural")}
          >
            <span className="voice-opt-title">Voice B · Neural</span>
            <span className="voice-opt-desc">~0.27 SOL · Local Whisper + Kokoro-82M</span>
          </button>
        </div>
      </div>

      {mode === "neural" ? (
        <div className="voice-settings-section">
          <span className="voice-settings-label">Kokoro voice</span>
          <div className="voice-picker-pills">
            {NEURAL_VOICES.map((v) => (
              <button
                key={v.id}
                type="button"
                className="voice-pill-btn"
                data-active={neuralVoice === v.id ? "true" : "false"}
                onClick={() => onChangeNeuralVoice(v.id)}
              >
                <span>{v.label}</span>
                <span className="voice-pill-accent">{v.accent}</span>
              </button>
            ))}
          </div>
        </div>
      ) : null}

      <div className="voice-settings-footer">
        <button
          type="button"
          className="voice-sample-btn"
          disabled={
            phase === "loading" ||
            phase === "transcribing" ||
            phase === "thinking" ||
            phase === "generating"
          }
          onClick={onSampleVoice}
        >
          <VolumeIcon size={14} />
          <span>Sample voice</span>
        </button>
        {metricsText ? <span className="voice-settings-metrics">{metricsText}</span> : null}
      </div>
    </div>
  );
}

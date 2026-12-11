import { useCallback, useEffect, useRef, useState } from "react";
import {
  NEURAL_VOICES,
  cleanTextForVoice,
  decodeAudioBlobTo16kMono,
  getSharedNeuralVoiceClient,
  playPcmAudio,
  type NeuralVoiceId,
  type NeuralVoiceProgress,
  type VoiceEngineMode,
} from "../voice-engine.ts";
import {
  AudioLinesIcon,
  CloseIcon,
  MicIcon,
  MicOffIcon,
  StopSquareIcon,
  VolumeIcon,
} from "./Icons.tsx";

export interface VoiceTurnResult {
  readonly replyText: string;
  readonly tokensPerSecond: number;
  readonly modelName: string;
}

interface VoiceModalProps {
  readonly open: boolean;
  readonly activeModelName: string;
  readonly isModelLoaded: boolean;
  readonly onClose: () => void;
  readonly onRunVoiceTurn: (
    spokenText: string,
    signal: AbortSignal,
  ) => Promise<VoiceTurnResult | null>;
}

type VoicePhase =
  | "idle"
  | "loading"
  | "listening"
  | "transcribing"
  | "thinking"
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
  "Hey! I am running completely locally in your browser from permanent Solana weights.";

export function VoiceModal({
  open,
  activeModelName,
  isModelLoaded,
  onClose,
  onRunVoiceTurn,
}: VoiceModalProps) {
  const [mode, setMode] = useState<VoiceEngineMode>("browser");
  const [neuralVoice, setNeuralVoice] = useState<NeuralVoiceId>("af_heart");
  const [phase, setPhase] = useState<VoicePhase>("idle");
  const [muted, setMuted] = useState(false);
  const [orbLevel, setOrbLevel] = useState(0);
  const [loadProgress, setLoadProgress] = useState<NeuralVoiceProgress | null>(null);
  const [userCaption, setUserCaption] = useState("");
  const [assistantCaption, setAssistantCaption] = useState("");
  const [metricsText, setMetricsText] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [speechDetected, setSpeechDetected] = useState(false);

  const openRef = useRef(open);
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

  openRef.current = open;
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
    setOrbLevel(0);
  }, []);

  const speakBrowserText = useCallback(
    async (text: string, signal: AbortSignal): Promise<number> => {
      if (
        signal.aborted ||
        typeof window === "undefined" ||
        !("speechSynthesis" in window) ||
        typeof SpeechSynthesisUtterance === "undefined"
      ) {
        return 0;
      }

      const clean = cleanTextForVoice(text);
      if (!clean) return 0;

      const startedAt = performance.now();
      window.speechSynthesis.cancel();

      return new Promise<number>((resolve) => {
        let settled = false;
        let firstSoundMs = 0;

        const finish = () => {
          if (settled) return;
          settled = true;
          if (browserSpeakTimerRef.current !== null) {
            window.clearInterval(browserSpeakTimerRef.current);
            browserSpeakTimerRef.current = null;
          }
          setOrbLevel(0);
          signal.removeEventListener("abort", onAbort);
          resolve(firstSoundMs || Math.round(performance.now() - startedAt));
        };

        const onAbort = () => {
          window.speechSynthesis.cancel();
          finish();
        };
        signal.addEventListener("abort", onAbort, { once: true });

        const utterance = new SpeechSynthesisUtterance(clean);
        utterance.rate = 1.03;
        utterance.onstart = () => {
          firstSoundMs = Math.round(performance.now() - startedAt);
          browserSpeakTimerRef.current = window.setInterval(() => {
            setOrbLevel(0.28 + Math.random() * 0.45);
          }, 95);
        };
        utterance.onend = finish;
        utterance.onerror = finish;
        window.speechSynthesis.speak(utterance);
      });
    },
    [],
  );

  const startListeningRef = useRef<() => void>(() => {});

  const processUserUtterance = useCallback(
    async (spokenText: string, sttMs: number | null, token: number) => {
      const cleanedInput = spokenText.trim();
      if (!cleanedInput || token !== sessionTokenRef.current || !openRef.current) {
        if (token === sessionTokenRef.current && openRef.current && !mutedRef.current) {
          startListeningRef.current();
        }
        return;
      }

      const controller = new AbortController();
      abortTurnRef.current = controller;

      setUserCaption(cleanedInput);
      setAssistantCaption("");
      setVoiceError(null);
      setPhase("thinking");
      setOrbLevel(0.18);

      try {
        const result = await runTurnRef.current(cleanedInput, controller.signal);
        if (controller.signal.aborted || token !== sessionTokenRef.current || !openRef.current) {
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

        const spokenReply = cleanTextForVoice(result.replyText);
        setAssistantCaption(result.replyText);
        setPhase("speaking");

        const parts: string[] = [];
        if (sttMs !== null) {
          parts.push(`STT ${sttMs} ms`);
        } else {
          parts.push("Browser STT");
        }
        if (result.tokensPerSecond > 0) {
          parts.push(`${result.modelName} ${result.tokensPerSecond.toFixed(0)} tok/s`);
        }

        if (modeRef.current === "neural") {
          const client = getSharedNeuralVoiceClient();
          const synth = await client.speak(spokenReply, voiceRef.current, 1.05);
          if (controller.signal.aborted || token !== sessionTokenRef.current || !openRef.current) {
            return;
          }
          parts.push(`Kokoro ${synth.latencyMs} ms`);
          setMetricsText(parts.join(" · "));
          await playPcmAudio({
            audio: synth.audio,
            sampleRate: synth.sampleRate,
            onLevel: (lvl) => setOrbLevel(lvl),
            signal: controller.signal,
          });
        } else {
          parts.push("Browser TTS");
          setMetricsText(parts.join(" · "));
          await speakBrowserText(spokenReply, controller.signal);
        }

        if (controller.signal.aborted || token !== sessionTokenRef.current || !openRef.current) {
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
    [speakBrowserText],
  );

  const startBrowserListening = useCallback(
    (token: number) => {
      const Ctor = getSpeechRecognitionCtor();
      if (!Ctor) {
        setVoiceError(
          "This browser does not expose Web SpeechRecognition. Switch to Voice B (Neural) for local Whisper STT.",
        );
        setPhase("idle");
        return;
      }

      setPhase("listening");
      setVoiceError(null);
      setSpeechDetected(false);

      const rec = new Ctor();
      rec.continuous = false;
      rec.interimResults = true;
      rec.lang = navigator.language || "en-US";

      let latestFinal = "";
      let latestInterim = "";
      let handedOff = false;

      rec.onresult = (event) => {
        if (token !== sessionTokenRef.current) return;
        let finalText = "";
        let interimText = "";
        for (let i = 0; i < event.results.length; i += 1) {
          const chunk = event.results[i][0]?.transcript ?? "";
          if (event.results[i].isFinal) {
            finalText += chunk;
          } else {
            interimText += chunk;
          }
        }
        latestFinal = finalText.trim();
        latestInterim = interimText.trim();
        const preview = `${latestFinal} ${latestInterim}`.trim();
        if (preview) {
          setSpeechDetected(true);
          setUserCaption(preview);
          setOrbLevel(0.42);
        }
      };

      rec.onerror = (event) => {
        if (token !== sessionTokenRef.current) return;
        const code = event?.error || "";
        if (code === "no-speech" || code === "aborted") {
          return;
        }
        if (code === "not-allowed" || code === "service-not-allowed") {
          setVoiceError(
            "Microphone permission denied. Allow mic access or click Sample voice to hear TTS.",
          );
          setMuted(true);
          setPhase("idle");
          return;
        }
        setVoiceError(`Speech recognition error (${code || "unknown"}).`);
      };

      rec.onend = () => {
        if (token !== sessionTokenRef.current || !openRef.current) return;
        browserRecRef.current = null;
        setOrbLevel(0);
        const spoken = (latestFinal || latestInterim).trim();
        if (spoken && !handedOff) {
          handedOff = true;
          void processUserUtterance(spoken, null, token);
          return;
        }
        if (!mutedRef.current && modeRef.current === "browser") {
          window.setTimeout(() => {
            if (token === sessionTokenRef.current && openRef.current && !mutedRef.current) {
              startListeningRef.current();
            }
          }, 260);
        } else {
          setPhase("idle");
        }
      };

      browserRecRef.current = rec;
      try {
        rec.start();
      } catch {
        setVoiceError("Could not start browser microphone listener.");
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

      if (token !== sessionTokenRef.current || !openRef.current || mutedRef.current) {
        setPhase("idle");
        return;
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        setVoiceError("Microphone capture is unavailable in this browser context.");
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
        setVoiceError(
          "Microphone permission denied. Allow mic access or click Sample voice to hear Kokoro-82M.",
        );
        setMuted(true);
        setPhase("idle");
        return;
      }

      if (token !== sessionTokenRef.current || !openRef.current || mutedRef.current) {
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
        typeof MediaRecorder !== "undefined" && MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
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
      const startedAt = performance.now();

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

        if (token !== sessionTokenRef.current || !openRef.current) return;

        const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
        if (blob.size < 1200) {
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
          if (token !== sessionTokenRef.current || !openRef.current) return;
          const res = await client.transcribe(pcm);
          if (token !== sessionTokenRef.current || !openRef.current) return;
          if (!res.text) {
            setUserCaption("(Did not catch that - try speaking again)");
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
        if (token !== sessionTokenRef.current || !openRef.current) return;
        analyser.getFloatTimeDomainData(timeData);
        let sum = 0;
        for (let i = 0; i < timeData.length; i += 1) {
          sum += timeData[i] * timeData[i];
        }
        const rms = Math.sqrt(sum / timeData.length);
        setOrbLevel(Math.min(1, rms * 8));

        const now = performance.now();
        if (rms > 0.018) {
          speechFrames += 1;
          lastSpeechAt = now;
          if (speechFrames >= 3 && !hasSpoken) {
            hasSpoken = true;
            setSpeechDetected(true);
          }
        }

        const silenceMs = hasSpoken ? now - lastSpeechAt : 0;
        const elapsedMs = now - startedAt;
        if ((hasSpoken && silenceMs >= 1250) || elapsedMs >= 18000) {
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

    if (!openRef.current || mutedRef.current) {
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
    if (!open) {
      sessionTokenRef.current += 1;
      stopAudioAndMic();
      setPhase("idle");
      setVoiceError(null);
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
  }, [open, mode, startListening, stopAudioAndMic]);

  useEffect(() => {
    if (!open) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        onClose();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  async function handleSampleVoice() {
    stopAudioAndMic();
    sessionTokenRef.current += 1;
    const token = sessionTokenRef.current;
    const controller = new AbortController();
    abortTurnRef.current = controller;

    setVoiceError(null);
    setUserCaption("");
    setAssistantCaption(SAMPLE_VOICE_LINE);

    try {
      if (mode === "neural") {
        const client = getSharedNeuralVoiceClient();
        if (!client.isReady()) {
          setPhase("loading");
          await client.warmup();
          setLoadProgress(null);
        }
        if (controller.signal.aborted || token !== sessionTokenRef.current) return;
        setPhase("speaking");
        const synth = await client.speak(SAMPLE_VOICE_LINE, neuralVoice, 1.05);
        if (controller.signal.aborted || token !== sessionTokenRef.current) return;
        const voiceLabel =
          NEURAL_VOICES.find((v) => v.id === neuralVoice)?.label ?? neuralVoice;
        setMetricsText(`Kokoro-82M (${voiceLabel}) · synthesized in ${synth.latencyMs} ms`);
        await playPcmAudio({
          audio: synth.audio,
          sampleRate: synth.sampleRate,
          onLevel: (lvl) => setOrbLevel(lvl),
          signal: controller.signal,
        });
      } else {
        setPhase("speaking");
        setMetricsText("Voice A · Browser native Web Speech API (0 SOL)");
        await speakBrowserText(SAMPLE_VOICE_LINE, controller.signal);
      }

      if (!controller.signal.aborted && token === sessionTokenRef.current && openRef.current) {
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
  }

  function handleOrbClick() {
    if (phase === "speaking" || phase === "thinking") {
      // Barge-in interrupt -> immediately listen again
      setMuted(false);
      mutedRef.current = false;
      startListening();
      return;
    }
    if (phase === "listening") {
      if (mode === "neural" && mediaRecorderRef.current?.state === "recording") {
        mediaRecorderRef.current.stop();
        return;
      }
      if (mode === "browser" && browserRecRef.current) {
        browserRecRef.current.stop();
        return;
      }
    }
    if (phase === "idle") {
      setMuted(false);
      mutedRef.current = false;
      startListening();
    }
  }

  function handleToggleMute() {
    if (muted) {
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
  }

  if (!open) return null;

  const statusHeading = (() => {
    if (phase === "loading") return loadProgress?.label || "Loading local Whisper + Kokoro...";
    if (phase === "listening") {
      if (mode === "neural") {
        return speechDetected
          ? "Listening... pause or tap orb to send"
          : "Listening (Whisper-tiny.en)... start speaking";
      }
      return "Listening... speak naturally";
    }
    if (phase === "transcribing") return "Transcribing locally with Whisper-tiny.en...";
    if (phase === "thinking") {
      return isModelLoaded
        ? `Thinking with ${activeModelName}...`
        : `Loading ${activeModelName}...`;
    }
    if (phase === "speaking") {
      return mode === "neural"
        ? "Speaking with Kokoro-82M (tap orb to interrupt)"
        : "Speaking with Browser TTS (tap orb to interrupt)";
    }
    return muted ? "Microphone paused" : "Tap orb to speak";
  })();

  const orbScale = (1 + orbLevel * 0.22).toFixed(3);

  return (
    <div className="voice-overlay" role="dialog" aria-modal="true" aria-label="Voice mode">
      <div className="voice-topbar">
        <div className="voice-mode-group">
          <div className="segmented-control" role="tablist" aria-label="Voice engine">
            <button
              type="button"
              role="tab"
              aria-selected={mode === "browser"}
              className="seg-btn"
              data-active={mode === "browser" ? "true" : "false"}
              onClick={() => setMode("browser")}
            >
              Voice A · Browser (0 SOL)
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={mode === "neural"}
              className="seg-btn"
              data-active={mode === "neural" ? "true" : "false"}
              onClick={() => setMode("neural")}
            >
              Voice B · Neural (~0.27 SOL)
            </button>
          </div>
          <span className="voice-model-pill">{activeModelName}</span>
        </div>

        <button
          type="button"
          className="icon-btn"
          title="Close voice mode"
          aria-label="Close voice mode"
          onClick={onClose}
        >
          <CloseIcon size={19} />
        </button>
      </div>

      <div className="voice-subbar">
        {mode === "neural" ? (
          <div className="voice-picker-pills" role="group" aria-label="Kokoro voice">
            {NEURAL_VOICES.map((voice) => (
              <button
                key={voice.id}
                type="button"
                className="voice-pill-btn"
                data-active={neuralVoice === voice.id ? "true" : "false"}
                onClick={() => setNeuralVoice(voice.id)}
              >
                <span>{voice.label}</span>
                <span className="voice-pill-accent">{voice.accent}</span>
              </button>
            ))}
          </div>
        ) : (
          <span className="voice-engine-note">
            Built-in browser SpeechRecognition + SpeechSynthesis (instant, 0 downloads)
          </span>
        )}

        <button
          type="button"
          className="voice-sample-btn"
          disabled={phase === "loading" || phase === "transcribing" || phase === "thinking"}
          onClick={() => void handleSampleVoice()}
        >
          <VolumeIcon size={14} />
          <span>Sample voice</span>
        </button>
      </div>

      <div className="voice-stage">
        <button
          type="button"
          className="voice-orb-btn"
          data-phase={phase}
          aria-label={statusHeading}
          onClick={handleOrbClick}
        >
          <span className="voice-orb-ring" style={{ transform: `scale(${orbScale})` }} />
          <span className="voice-orb-core" style={{ transform: `scale(${orbScale})` }}>
            <AudioLinesIcon size={34} />
          </span>
        </button>

        <p className="voice-status-text">{statusHeading}</p>

        {phase === "loading" && loadProgress ? (
          <div className="voice-progress-wrap">
            <div className="load-progress-track">
              <div
                className="load-progress-fill"
                style={{ width: `${Math.max(5, loadProgress.pct)}%` }}
              />
            </div>
            <span className="voice-progress-pct">{loadProgress.pct}%</span>
          </div>
        ) : null}

        {voiceError ? <p className="voice-error-text">{voiceError}</p> : null}

        <div className="voice-captions" aria-live="polite">
          {userCaption ? (
            <p className="voice-caption-user">“{userCaption}”</p>
          ) : null}
          {assistantCaption ? (
            <p className="voice-caption-assistant">{assistantCaption}</p>
          ) : null}
          {metricsText ? <span className="voice-metrics-badge">{metricsText}</span> : null}
        </div>
      </div>

      <div className="voice-controls">
        <button
          type="button"
          className="voice-ctrl-btn"
          data-active={muted ? "true" : "false"}
          title={muted ? "Unmute microphone" : "Mute microphone"}
          aria-label={muted ? "Unmute microphone" : "Mute microphone"}
          onClick={handleToggleMute}
        >
          {muted ? <MicOffIcon size={20} /> : <MicIcon size={20} />}
        </button>

        {phase === "speaking" || phase === "thinking" ? (
          <button
            type="button"
            className="voice-ctrl-btn"
            title="Interrupt"
            aria-label="Interrupt"
            onClick={handleOrbClick}
          >
            <StopSquareIcon size={16} />
          </button>
        ) : null}

        <button
          type="button"
          className="voice-ctrl-btn voice-end-btn"
          title="End voice session"
          aria-label="End voice session"
          onClick={onClose}
        >
          <CloseIcon size={20} />
        </button>
      </div>
    </div>
  );
}

import { useCallback, useEffect, useRef, useState } from "react";
import { VOICE_TTS_MODELS } from "../config.ts";
import type { VoiceTtsModelId } from "../types.ts";
import {
  cleanTextForVoice,
  getSpeechRecognitionCtor,
  isSpeechSynthesisSupported,
  listEnglishSpeechVoices,
  type SpeechRecognitionInstanceLike,
} from "../voice-engine.ts";
import { OfflineMicCapture } from "../voice-mic-recorder.ts";
import {
  clearVoiceCache,
  getTtsModelSpec,
  getVoicePreset,
  neuralVoiceRuntime,
  type VoiceLoadProgress,
} from "../voice-tts-engine.ts";
import { RefreshIcon, VolumeIcon } from "./Icons.tsx";

export interface VoiceTurnResult {
  readonly replyText: string;
  readonly tokensPerSecond: number;
  readonly modelName: string;
}

export type VoicePhase = "idle" | "loading" | "listening" | "thinking" | "speaking";

export type VoiceEngineMode = "neural" | "browser";

const SAMPLE_VOICE_LINE =
  "Hey, I am running locally in your browser from permanent Solana weights.";

// Extract complete speakable sentences (or an early first clause) incrementally from streaming LLM text.
export function extractReadySentences(
  fullCleanText: string,
  alreadyEmittedChars: number,
): { readonly sentences: string[]; readonly nextCursor: number } {
  const tail = fullCleanText.slice(alreadyEmittedChars);
  if (!tail) return { sentences: [], nextCursor: alreadyEmittedChars };

  const sentences: string[] = [];
  let consumed = 0;

  // For the very first chunk only, allow flushing at a comma/semicolon once >= 40 chars
  // so voice playback starts fast even if the LLM writes a long single sentence.
  if (alreadyEmittedChars === 0 && tail.length >= 44) {
    const firstSentenceEnd = /[.!?]+(?:\s+)/.exec(tail);
    if (!firstSentenceEnd || firstSentenceEnd.index > 70) {
      const clauseMatch = /[,;:]\s+/.exec(tail.slice(36));
      if (clauseMatch) {
        const splitAt = 36 + clauseMatch.index + clauseMatch[0].length;
        const firstClause = tail.slice(0, splitAt).trim();
        if (firstClause.length >= 20) {
          sentences.push(firstClause);
          consumed = splitAt;
        }
      }
    }
  }

  const remaining = tail.slice(consumed);
  const re = /[.!?]+(?:\s+|$)/g;
  let match: RegExpExecArray | null;
  let localConsumed = 0;
  while ((match = re.exec(remaining)) !== null) {
    const endIdx = match.index + match[0].length;
    const isAtEnd = endIdx === remaining.length;
    if (isAtEnd && !/\s$/.test(match[0])) break;
    const piece = remaining.slice(localConsumed, endIdx).trim();
    if (piece.length >= 2) {
      sentences.push(piece);
    }
    localConsumed = endIdx;
  }

  return { sentences, nextCursor: alreadyEmittedChars + consumed + localConsumed };
}

export function useVoiceSession({
  active,
  isLocalPreview,
  primaryGateway,
  fallbackGateway,
  strictSha256,
  ttsModelId,
  voicePresetId,
  speed,
  onRunVoiceTurn,
}: {
  readonly active: boolean;
  readonly isLocalPreview: boolean;
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly strictSha256: boolean;
  readonly ttsModelId: VoiceTtsModelId;
  readonly voicePresetId: string;
  readonly speed: number;
  readonly onRunVoiceTurn: (
    spokenText: string,
    signal: AbortSignal,
    onStreamingText?: (partialReply: string) => void,
  ) => Promise<VoiceTurnResult | null>;
}) {
  const [engineMode, setEngineMode] = useState<VoiceEngineMode>("neural");
  const [phase, setPhase] = useState<VoicePhase>("idle");
  const [muted, setMuted] = useState(false);
  const [orbLevel, setOrbLevel] = useState(0);
  const [interimText, setInterimText] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [loadProgress, setLoadProgress] = useState<VoiceLoadProgress | null>(null);
  const [lastMetrics, setLastMetrics] = useState<string>("");
  const [availableVoices, setAvailableVoices] = useState<SpeechSynthesisVoice[]>(() =>
    listEnglishSpeechVoices(),
  );
  const [selectedVoiceUri, setSelectedVoiceUri] = useState<string>("");

  const activeRef = useRef(active);
  const mutedRef = useRef(muted);
  const engineModeRef = useRef(engineMode);
  const ttsModelIdRef = useRef(ttsModelId);
  const voicePresetIdRef = useRef(voicePresetId);
  const speedRef = useRef(speed);
  const selectedVoiceUriRef = useRef(selectedVoiceUri);
  const runTurnRef = useRef(onRunVoiceTurn);
  const runtimeCfgRef = useRef({
    primaryGateway,
    fallbackGateway,
    preferLocal: isLocalPreview,
    strictSha256,
  });
  const sessionTokenRef = useRef(0);
  const liveSttBusyRef = useRef(false);

  const browserRecRef = useRef<SpeechRecognitionInstanceLike | null>(null);
  const offlineMicRef = useRef<OfflineMicCapture | null>(null);
  const abortTurnRef = useRef<AbortController | null>(null);
  const speakPulseTimerRef = useRef<number | null>(null);

  activeRef.current = active;
  mutedRef.current = muted;
  engineModeRef.current = engineMode;
  ttsModelIdRef.current = ttsModelId;
  voicePresetIdRef.current = voicePresetId;
  speedRef.current = speed;
  selectedVoiceUriRef.current = selectedVoiceUri;
  runTurnRef.current = onRunVoiceTurn;
  runtimeCfgRef.current = {
    primaryGateway,
    fallbackGateway,
    preferLocal: isLocalPreview,
    strictSha256,
  };

  useEffect(() => {
    if (!isSpeechSynthesisSupported()) return;
    const refresh = () => {
      const list = listEnglishSpeechVoices();
      setAvailableVoices(list);
      setSelectedVoiceUri((prev) => prev || list[0]?.voiceURI || "");
    };
    refresh();
    window.speechSynthesis.addEventListener?.("voiceschanged", refresh);
    return () => {
      window.speechSynthesis.removeEventListener?.("voiceschanged", refresh);
    };
  }, []);

  const stopAudioAndMic = useCallback(() => {
    abortTurnRef.current?.abort();
    abortTurnRef.current = null;
    liveSttBusyRef.current = false;
    neuralVoiceRuntime.stopPlayback();

    if (offlineMicRef.current) {
      offlineMicRef.current.cancel();
      offlineMicRef.current = null;
    }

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

    if (speakPulseTimerRef.current !== null) {
      window.clearInterval(speakPulseTimerRef.current);
      speakPulseTimerRef.current = null;
    }

    if (isSpeechSynthesisSupported()) {
      window.speechSynthesis.cancel();
    }

    setInterimText("");
    setOrbLevel(0);
    setLoadProgress(null);
  }, []);

  const speakBrowserText = useCallback(async (text: string, signal: AbortSignal) => {
    if (signal.aborted || !isSpeechSynthesisSupported()) return;
    const clean = cleanTextForVoice(text);
    if (!clean) return;

    window.speechSynthesis.cancel();

    return new Promise<void>((resolve) => {
      let settled = false;
      const finish = () => {
        if (settled) return;
        settled = true;
        if (speakPulseTimerRef.current !== null) {
          window.clearInterval(speakPulseTimerRef.current);
          speakPulseTimerRef.current = null;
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
      const list = listEnglishSpeechVoices();
      const chosen =
        list.find((v) => v.voiceURI === selectedVoiceUriRef.current) ?? list[0];
      if (chosen) utterance.voice = chosen;
      utterance.rate = speedRef.current;
      utterance.onstart = () => {
        speakPulseTimerRef.current = window.setInterval(() => {
          setOrbLevel(0.25 + Math.random() * 0.45);
        }, 90);
      };
      utterance.onend = finish;
      utterance.onerror = finish;
      window.speechSynthesis.speak(utterance);
    });
  }, []);

  const startListeningRef = useRef<() => void>(() => {});

  const processUserUtterance = useCallback(
    async (spokenText: string, token: number) => {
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
      setOrbLevel(0.16);

      const useNeural = engineModeRef.current === "neural";
      let emittedCursor = 0;
      let streamedAny = false;

      const speaker = useNeural
        ? neuralVoiceRuntime.createStreamingSpeaker({
            modelId: ttsModelIdRef.current,
            voiceId: voicePresetIdRef.current,
            speed: speedRef.current,
            options: {
              ...runtimeCfgRef.current,
              onProgress: (ev) => {
                if (!controller.signal.aborted) setLoadProgress(ev);
              },
            },
            signal: controller.signal,
            onLevel: (lvl) => setOrbLevel(lvl),
            onPlaybackStart: () => {
              if (!controller.signal.aborted && token === sessionTokenRef.current) {
                setLoadProgress(null);
                setPhase("speaking");
              }
            },
            onFirstAudio: (ms) => {
              const spec = getTtsModelSpec(ttsModelIdRef.current);
              setLastMetrics(`${spec.shortName} · ${ms} ms`);
            },
          })
        : null;

      try {
        const result = await runTurnRef.current(
          cleanedInput,
          controller.signal,
          speaker
            ? (partialReply) => {
                if (controller.signal.aborted) return;
                const clean = cleanTextForVoice(partialReply);
                const { sentences, nextCursor } = extractReadySentences(clean, emittedCursor);
                if (sentences.length > 0) {
                  emittedCursor = nextCursor;
                  streamedAny = true;
                  for (const s of sentences) {
                    speaker.pushSentence(s);
                  }
                }
              }
            : undefined,
        );

        if (controller.signal.aborted || token !== sessionTokenRef.current || !activeRef.current) {
          return;
        }
        if (!result || !result.replyText.trim()) {
          if (!mutedRef.current) startListeningRef.current();
          else setPhase("idle");
          return;
        }

        if (speaker) {
          const finalClean = cleanTextForVoice(result.replyText);
          const remainder = finalClean.slice(emittedCursor).trim();
          if (remainder) {
            speaker.pushSentence(remainder);
            streamedAny = true;
          }
          if (streamedAny) {
            await speaker.finish();
          }
        } else {
          setPhase("speaking");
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
    [speakBrowserText],
  );

  const transcribeFinalBuffer = useCallback(
    async (pcm16k: Float32Array, token: number) => {
      if (token !== sessionTokenRef.current || !activeRef.current) return;
      if (pcm16k.length < 1_600) {
        setInterimText("");
        if (!mutedRef.current) startListeningRef.current();
        else setPhase("idle");
        return;
      }

      setPhase("thinking");
      setOrbLevel(0.18);

      try {
        const res = await neuralVoiceRuntime.transcribePcm16k(pcm16k, runtimeCfgRef.current);
        if (token !== sessionTokenRef.current || !activeRef.current) return;
        const transcript = res.text.trim();
        if (!transcript) {
          setInterimText("");
          if (!mutedRef.current) startListeningRef.current();
          else setPhase("idle");
          return;
        }
        await processUserUtterance(transcript, token);
      } catch (err) {
        if (token !== sessionTokenRef.current) return;
        setVoiceError(err instanceof Error ? err.message : "Speech recognition failed.");
        setPhase("idle");
      }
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

    if (engineModeRef.current === "neural") {
      void (async () => {
        try {
          setVoiceError(null);
          if (!neuralVoiceRuntime.isSttLoaded()) {
            setPhase("loading");
            await neuralVoiceRuntime.ensureSttLoaded({
              ...runtimeCfgRef.current,
              onProgress: (ev) => {
                if (token === sessionTokenRef.current) setLoadProgress(ev);
              },
            });
            setLoadProgress(null);
            if (token !== sessionTokenRef.current || !activeRef.current || mutedRef.current) {
              return;
            }
          }

          // Pre-warm TTS + phonemizer quietly in background while user speaks.
          void neuralVoiceRuntime.preloadPhonemizer();
          if (neuralVoiceRuntime.getLoadedTtsModelId() !== ttsModelIdRef.current) {
            void neuralVoiceRuntime
              .ensureTtsLoaded(ttsModelIdRef.current, runtimeCfgRef.current)
              .catch(() => {});
          }

          setPhase("listening");
          setInterimText("");

          const capture = new OfflineMicCapture({
            vadAutoStop: true,
            liveSnapshotIntervalMs: 420,
            onLevel: (lvl) => {
              if (token === sessionTokenRef.current) setOrbLevel(lvl);
            },
            onLiveSnapshot: (pcm16k) => {
              if (
                token !== sessionTokenRef.current ||
                liveSttBusyRef.current ||
                pcm16k.length < 2_400
              ) {
                return;
              }
              liveSttBusyRef.current = true;
              void neuralVoiceRuntime
                .transcribePcm16k(pcm16k, runtimeCfgRef.current)
                .then((res) => {
                  if (token === sessionTokenRef.current && res.text.trim()) {
                    setInterimText(res.text.trim());
                  }
                })
                .catch(() => {})
                .finally(() => {
                  liveSttBusyRef.current = false;
                });
            },
            onAutoStop: (pcm16k) => {
              if (offlineMicRef.current === capture) {
                offlineMicRef.current = null;
              }
              void transcribeFinalBuffer(pcm16k, token);
            },
          });
          offlineMicRef.current = capture;
          await capture.start();
        } catch (err) {
          setLoadProgress(null);
          if (token !== sessionTokenRef.current) return;
          setVoiceError(
            err instanceof Error
              ? err.message
              : "Microphone unavailable. Type below to hear spoken replies.",
          );
          setMuted(true);
          mutedRef.current = true;
          setPhase("idle");
        }
      })();
      return;
    }

    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setVoiceError("Browser speech unavailable. Switch to Neural Voice.");
      setPhase("idle");
      return;
    }

    setPhase("listening");
    setVoiceError(null);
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
        if (event.results[i].isFinal) finalText += chunk;
        else interim += chunk;
      }
      latestFinal = finalText.trim();
      latestInterim = interim.trim();
      const preview = `${latestFinal} ${latestInterim}`.trim();
      if (preview) {
        setInterimText(preview);
        setOrbLevel(0.45);
      }
    };

    rec.onerror = (event) => {
      if (token !== sessionTokenRef.current) return;
      const code = event?.error || "";
      if (code === "no-speech" || code === "aborted") return;
      fatalError = true;
      setVoiceError(
        code === "network"
          ? "Browser speech blocked offline. Switch to Neural Voice."
          : `Browser speech error (${code || "unknown"}).`,
      );
      setMuted(true);
      mutedRef.current = true;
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
        void processUserUtterance(spoken, token);
        return;
      }
      if (!mutedRef.current) {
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
      setVoiceError("Could not start microphone.");
      setPhase("idle");
    }
  }, [processUserUtterance, stopAudioAndMic, transcribeFinalBuffer]);

  startListeningRef.current = startListening;

  useEffect(() => {
    if (!active) {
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
  }, [active, engineMode, startListening, stopAudioAndMic]);

  const submitTypedVoicePrompt = useCallback(
    (text: string) => {
      if (!activeRef.current || !text.trim()) return;
      stopAudioAndMic();
      sessionTokenRef.current += 1;
      const token = sessionTokenRef.current;
      void processUserUtterance(text, token);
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
    setPhase("speaking");
    try {
      if (engineModeRef.current === "browser") {
        await speakBrowserText(SAMPLE_VOICE_LINE, controller.signal);
      } else {
        await neuralVoiceRuntime.speakStreaming({
          text: SAMPLE_VOICE_LINE,
          modelId: ttsModelIdRef.current,
          voiceId: voicePresetIdRef.current,
          speed: speedRef.current,
          options: {
            ...runtimeCfgRef.current,
            onProgress: (ev) => {
              if (!controller.signal.aborted) setLoadProgress(ev);
            },
          },
          signal: controller.signal,
          onLevel: (lvl) => setOrbLevel(lvl),
          onFirstAudio: (ms) => {
            setLoadProgress(null);
            const spec = getTtsModelSpec(ttsModelIdRef.current);
            setLastMetrics(`${spec.shortName} · ${ms} ms`);
          },
        });
        setLoadProgress(null);
      }
    } catch (err) {
      setLoadProgress(null);
      if (!controller.signal.aborted) {
        setVoiceError(err instanceof Error ? err.message : "Could not play sample.");
      }
    }

    if (!controller.signal.aborted && token === sessionTokenRef.current && activeRef.current) {
      if (!mutedRef.current) startListening();
      else setPhase("idle");
    }
  }, [speakBrowserText, startListening, stopAudioAndMic]);

  const handleOrbClick = useCallback(() => {
    if (phase === "speaking" || phase === "thinking") {
      setMuted(false);
      mutedRef.current = false;
      startListening();
      return;
    }
    if (phase === "listening") {
      if (offlineMicRef.current) {
        const cap = offlineMicRef.current;
        offlineMicRef.current = null;
        const pcm = cap.stopAndGetPcm16k();
        void transcribeFinalBuffer(pcm, sessionTokenRef.current);
        return;
      }
      if (browserRecRef.current) {
        browserRecRef.current.stop();
        return;
      }
    }
    if (phase === "idle") {
      setMuted(false);
      mutedRef.current = false;
      startListening();
    }
  }, [phase, startListening, transcribeFinalBuffer]);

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
    engineMode,
    setEngineMode,
    phase,
    muted,
    orbLevel,
    interimText,
    voiceError,
    loadProgress,
    lastMetrics,
    availableVoices,
    selectedVoiceUri,
    setSelectedVoiceUri,
    toggleMute,
    handleOrbClick,
    sampleVoice,
    submitTypedVoicePrompt,
  };
}

export function VoiceOrbDock({
  phase,
  muted,
  orbLevel,
  interimText,
  voiceError,
  loadProgress,
  cameraActive = false,
  cameraVideoRef,
  onFlipCamera,
  onSnapCamera,
  onOrbClick,
}: {
  readonly phase: VoicePhase;
  readonly muted: boolean;
  readonly orbLevel: number;
  readonly interimText: string;
  readonly voiceError: string | null;
  readonly loadProgress: VoiceLoadProgress | null;
  readonly cameraActive?: boolean;
  readonly cameraVideoRef?: React.RefObject<HTMLVideoElement | null>;
  readonly onFlipCamera?: () => void;
  readonly onSnapCamera?: () => void;
  readonly onOrbClick: () => void;
}) {
  const orbScale = (1 + orbLevel * 0.16).toFixed(3);

  const phaseLabel = (() => {
    if (phase === "loading") {
      if (loadProgress && loadProgress.total > 0) {
        const pct = Math.min(100, Math.round((loadProgress.loaded / loadProgress.total) * 100));
        return `Loading voice (${pct}%)`;
      }
      return "Loading voice...";
    }
    if (phase === "thinking") return "Thinking";
    if (phase === "speaking") return "Speaking";
    if (phase === "listening") return "Listening";
    return muted ? "Muted" : "Tap to talk";
  })();

  const orbAriaLabel =
    phase === "speaking"
      ? "Speaking - tap to interrupt"
      : phase === "listening"
        ? "Listening - tap to send"
        : muted
          ? "Muted - tap to unmute"
          : "Voice orb";

  return (
    <div className="voice-dock" data-phase={phase} data-camera={cameraActive ? "true" : "false"}>
      {cameraActive ? (
        <div className="voice-camera-card">
          <video
            ref={cameraVideoRef}
            className="voice-camera-video"
            autoPlay
            playsInline
            muted
            onClick={onSnapCamera}
            title="Tap to describe what the camera sees"
          />
          <span className="voice-camera-live-pill">
            <span className="voice-camera-dot" aria-hidden="true" />
            <span>Live</span>
          </span>
          {onFlipCamera ? (
            <button
              type="button"
              className="voice-camera-flip-btn"
              title="Switch camera"
              aria-label="Switch camera"
              onClick={onFlipCamera}
            >
              <RefreshIcon size={13} />
            </button>
          ) : null}
        </div>
      ) : null}

      {voiceError ? (
        <div className="voice-dock-alert" role="alert">
          <span>{voiceError}</span>
        </div>
      ) : interimText ? (
        <div className="voice-dock-hint" aria-live="polite">
          &ldquo;{interimText}&rdquo;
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

export function VoiceSettingsPopover({
  open,
  engineMode,
  ttsModelId,
  voicePresetId,
  speed,
  voices,
  selectedVoiceUri,
  phase,
  lastMetrics,
  onChangeEngineMode,
  onChangeTtsModelId,
  onChangeVoicePresetId,
  onChangeSpeed,
  onChangeVoiceUri,
  onSampleVoice,
  onClose,
}: {
  readonly open: boolean;
  readonly engineMode: VoiceEngineMode;
  readonly ttsModelId: VoiceTtsModelId;
  readonly voicePresetId: string;
  readonly speed: number;
  readonly voices: readonly SpeechSynthesisVoice[];
  readonly selectedVoiceUri: string;
  readonly phase: VoicePhase;
  readonly lastMetrics: string;
  readonly onChangeEngineMode: (mode: VoiceEngineMode) => void;
  readonly onChangeTtsModelId: (id: VoiceTtsModelId) => void;
  readonly onChangeVoicePresetId: (id: string) => void;
  readonly onChangeSpeed: (speed: number) => void;
  readonly onChangeVoiceUri: (uri: string) => void;
  readonly onSampleVoice: () => void;
  readonly onClose: () => void;
}) {
  const ref = useRef<HTMLDivElement | null>(null);
  const [clearedNotice, setClearedNotice] = useState(false);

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

  const modelSpec = getTtsModelSpec(ttsModelId);
  const activePreset = getVoicePreset(ttsModelId, voicePresetId);
  const topVoices = voices.slice(0, 6);

  return (
    <div ref={ref} className="voice-settings-popover" role="dialog" aria-label="Voice settings">
      <div className="voice-settings-section">
        <span className="voice-settings-label">Model</span>
        <div className="voice-picker-pills">
          {VOICE_TTS_MODELS.map((m) => (
            <button
              key={m.id}
              type="button"
              className="voice-pill-btn"
              data-active={engineMode === "neural" && ttsModelId === m.id ? "true" : "false"}
              onClick={() => {
                onChangeEngineMode("neural");
                onChangeTtsModelId(m.id);
                onChangeVoicePresetId(m.voices[0].id);
              }}
            >
              <span>{m.shortName}</span>
            </button>
          ))}
          <button
            type="button"
            className="voice-pill-btn"
            data-active={engineMode === "browser" ? "true" : "false"}
            onClick={() => onChangeEngineMode("browser")}
          >
            <span>System</span>
          </button>
        </div>
      </div>

      {engineMode === "neural" ? (
        <>
          <div className="voice-settings-section">
            <span className="voice-settings-label">Voice</span>
            <div className="voice-picker-pills">
              {modelSpec.voices.map((v) => (
                <button
                  key={v.id}
                  type="button"
                  className="voice-pill-btn"
                  data-active={activePreset.id === v.id ? "true" : "false"}
                  onClick={() => onChangeVoicePresetId(v.id)}
                >
                  <span>{v.label}</span>
                  <span className="voice-pill-accent">{v.accent}</span>
                </button>
              ))}
            </div>
          </div>

          <div className="voice-settings-section">
            <label htmlFor="voice-popover-speed" className="voice-settings-label">
              Speed · <strong>{speed.toFixed(2)}x</strong>
            </label>
            <input
              id="voice-popover-speed"
              type="range"
              className="voice-speed-slider"
              min={0.7}
              max={1.5}
              step={0.05}
              value={speed}
              aria-valuetext={`${speed.toFixed(2)} times normal speed`}
              style={
                {
                  "--attr-min": "0.7",
                  "--attr-max": "1.5",
                  "--control-value": String(speed),
                } as React.CSSProperties
              }
              onChange={(e) => onChangeSpeed(Number(e.target.value))}
            />
          </div>
        </>
      ) : (
        <div className="voice-settings-section">
          <span className="voice-settings-label">Voice</span>
          <div className="voice-settings-options">
            {topVoices.map((voice) => (
              <button
                key={voice.voiceURI}
                type="button"
                className="voice-settings-option"
                data-active={selectedVoiceUri === voice.voiceURI ? "true" : "false"}
                onClick={() => onChangeVoiceUri(voice.voiceURI)}
              >
                <span className="voice-opt-title">{voice.name}</span>
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="voice-settings-footer">
        <div className="voice-settings-footer-actions">
          <button
            type="button"
            className="voice-sample-btn"
            disabled={phase === "thinking" || phase === "loading"}
            onClick={onSampleVoice}
          >
            <VolumeIcon size={14} />
            <span>Sample</span>
          </button>
          {engineMode === "neural" ? (
            <button
              type="button"
              className="voice-sample-btn subtle"
              disabled={phase === "thinking" || phase === "loading"}
              onClick={() => {
                void (async () => {
                  await neuralVoiceRuntime.unloadAll();
                  await clearVoiceCache();
                  setClearedNotice(true);
                  window.setTimeout(() => setClearedNotice(false), 1500);
                })();
              }}
            >
              <span>{clearedNotice ? "Cleared" : "Reset cache"}</span>
            </button>
          ) : null}
        </div>
        {lastMetrics ? <span className="voice-settings-metrics">{lastMetrics}</span> : null}
      </div>
    </div>
  );
}

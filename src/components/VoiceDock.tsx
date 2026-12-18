import { useCallback, useEffect, useRef, useState } from "react";
import { POCKET_TTS_CLONE_MODEL, VOICE_TTS_MODELS } from "../config.ts";
import {
  POCKET_TTS_MAX_REF_SEC,
  clearPocketTtsCache,
  cloneVoiceFromBlob,
  cloneVoiceFromPcm,
  createPocketStreamingSpeaker,
  deleteClonedVoice,
  isPocketTtsAvailable,
  listClonedVoices,
  pocketTtsEngine,
  speakStream,
  stopPocketPlayback,
  unloadPocketTts,
  type ClonedVoiceRecord,
  type PocketProgressEvent,
} from "../pocket-tts-engine.ts";
import type { GeneratedAudioPayload, InscribedMediaRecord, VoiceTtsModelId } from "../types.ts";
import { computeWaveformPeaks } from "../unigram-tokenizer.ts";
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
import {
  CheckIcon,
  CloseIcon,
  DownloadIcon,
  MicIcon,
  PauseIcon,
  PlayIcon,
  RefreshIcon,
  StopSquareIcon,
  UploadIcon,
  VolumeIcon,
} from "./Icons.tsx";

export interface VoiceTurnResult {
  readonly replyText: string;
  readonly tokensPerSecond: number;
  readonly modelName: string;
}

export type VoicePhase = "idle" | "loading" | "listening" | "thinking" | "speaking";

export type VoiceEngineMode = "neural" | "clone" | "browser";

const SAMPLE_VOICE_LINE =
  "Hey, I am running locally in your browser from permanent Solana weights.";

const DEFAULT_CLONE_TEST_PHRASE =
  "Hello, this is my cloned voice running completely offline in the browser.";

const CLONED_VOICE_STORAGE_KEY = "weights.sol.selectedClonedVoiceId";

function readStoredClonedVoiceId(): string {
  try {
    return typeof localStorage !== "undefined"
      ? (localStorage.getItem(CLONED_VOICE_STORAGE_KEY) ?? "")
      : "";
  } catch {
    return "";
  }
}

function writeStoredClonedVoiceId(id: string): void {
  try {
    if (typeof localStorage === "undefined") return;
    if (id) localStorage.setItem(CLONED_VOICE_STORAGE_KEY, id);
    else localStorage.removeItem(CLONED_VOICE_STORAGE_KEY);
  } catch {
    // Ignore storage quota or privacy-mode errors.
  }
}

function mapPocketProgressToVoiceLoad(ev: PocketProgressEvent): VoiceLoadProgress {
  const phase: VoiceLoadProgress["phase"] =
    ev.phase === "encoding" || ev.phase === "synthesizing" ? "initializing" : ev.phase;
  return {
    phase,
    loaded: ev.loaded,
    total: ev.total,
    message: ev.message,
    fromCache: ev.fromCache,
  };
}

function deriveVoiceNameFromFile(filename: string): string {
  const stem = filename.replace(/\.[^/.]+$/, "").replace(/[_-]+/g, " ").replace(/\s+/g, " ").trim();
  return (stem || "Cloned Voice").slice(0, 48);
}

function slugifyVoiceName(name: string): string {
  const slug = name
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return slug || "voice";
}

function randomClipSeed(): number {
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    return (buf[0] & 0x7fffffff) || 1;
  }
  return Math.max(1, Math.floor(Math.random() * 0x7fffffff));
}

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
  const canCloneVoice = isPocketTtsAvailable(POCKET_TTS_CLONE_MODEL, isLocalPreview);

  const [engineMode, setEngineModeState] = useState<VoiceEngineMode>("neural");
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
  const [clonedVoices, setClonedVoices] = useState<ClonedVoiceRecord[]>([]);
  const [selectedClonedVoiceId, setSelectedClonedVoiceIdState] = useState<string>(() =>
    readStoredClonedVoiceId(),
  );

  const activeRef = useRef(active);
  const mutedRef = useRef(muted);
  const engineModeRef = useRef(engineMode);
  const ttsModelIdRef = useRef(ttsModelId);
  const voicePresetIdRef = useRef(voicePresetId);
  const speedRef = useRef(speed);
  const selectedVoiceUriRef = useRef(selectedVoiceUri);
  const selectedClonedVoiceIdRef = useRef(selectedClonedVoiceId);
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
  selectedClonedVoiceIdRef.current = selectedClonedVoiceId;
  runTurnRef.current = onRunVoiceTurn;
  runtimeCfgRef.current = {
    primaryGateway,
    fallbackGateway,
    preferLocal: isLocalPreview,
    strictSha256,
  };

  const setEngineMode = useCallback(
    (mode: VoiceEngineMode) => {
      if (mode === "clone" && !canCloneVoice) return;
      setVoiceError(null);
      setEngineModeState(mode);
    },
    [canCloneVoice],
  );

  const selectClonedVoice = useCallback((id: string) => {
    selectedClonedVoiceIdRef.current = id;
    setSelectedClonedVoiceIdState(id);
    writeStoredClonedVoiceId(id);
  }, []);

  const refreshClonedVoices = useCallback(
    async (preferredId?: string) => {
      try {
        const list = await listClonedVoices();
        setClonedVoices(list);
        const current = preferredId ?? selectedClonedVoiceIdRef.current;
        if (current && list.some((v) => v.id === current)) {
          selectClonedVoice(current);
        } else {
          selectClonedVoice(list[0]?.id ?? "");
        }
      } catch {
        // Ignore IDB read issues.
      }
    },
    [selectClonedVoice],
  );

  const removeClonedVoice = useCallback(
    async (id: string) => {
      await deleteClonedVoice(id);
      const list = await listClonedVoices();
      setClonedVoices(list);
      if (selectedClonedVoiceIdRef.current === id) {
        selectClonedVoice(list[0]?.id ?? "");
      }
    },
    [selectClonedVoice],
  );

  useEffect(() => {
    if (!canCloneVoice) return;
    if (active || engineMode === "clone") {
      void refreshClonedVoices();
    }
  }, [active, canCloneVoice, engineMode, refreshClonedVoices]);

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
    stopPocketPlayback();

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

  const pauseHandsFree = useCallback(() => {
    sessionTokenRef.current += 1;
    stopAudioAndMic();
    setMuted(true);
    mutedRef.current = true;
    setVoiceError(null);
    setPhase("idle");
  }, [stopAudioAndMic]);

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

      const mode = engineModeRef.current;
      const cloneVoiceId = selectedClonedVoiceIdRef.current;
      let emittedCursor = 0;
      let streamedAny = false;

      const speaker: {
        pushSentence(sentence: string): void;
        finish(): Promise<unknown>;
      } | null =
        mode === "clone" && cloneVoiceId
          ? createPocketStreamingSpeaker(cloneVoiceId, {
              ...runtimeCfgRef.current,
              modelSpec: POCKET_TTS_CLONE_MODEL,
              signal: controller.signal,
              onProgress: (ev) => {
                if (!controller.signal.aborted) {
                  setLoadProgress(mapPocketProgressToVoiceLoad(ev));
                }
              },
              onLevel: (lvl) => setOrbLevel(lvl),
              onPlaybackStart: () => {
                if (!controller.signal.aborted && token === sessionTokenRef.current) {
                  setLoadProgress(null);
                  setPhase("speaking");
                }
              },
              onFirstAudio: (ms) => {
                setLastMetrics(`${POCKET_TTS_CLONE_MODEL.shortName} · ${ms} ms`);
              },
            })
          : mode === "neural"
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
        } else if (mode === "clone") {
          setVoiceError("Record or upload a 5s clip to hear replies in your cloned voice.");
          setPhase("idle");
          return;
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

    if (engineModeRef.current === "clone" && !selectedClonedVoiceIdRef.current) {
      setPhase("idle");
      return;
    }

    if (engineModeRef.current === "neural" || engineModeRef.current === "clone") {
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

          if (engineModeRef.current === "clone") {
            if (!pocketTtsEngine.isLoaded()) {
              void pocketTtsEngine
                .ensureSynthLoaded({
                  ...runtimeCfgRef.current,
                  modelSpec: POCKET_TTS_CLONE_MODEL,
                })
                .catch(() => {});
            }
          } else {
            // Pre-warm TTS + phonemizer quietly in background while user speaks.
            void neuralVoiceRuntime.preloadPhonemizer();
            if (neuralVoiceRuntime.getLoadedTtsModelId() !== ttsModelIdRef.current) {
              void neuralVoiceRuntime
                .ensureTtsLoaded(ttsModelIdRef.current, runtimeCfgRef.current)
                .catch(() => {});
            }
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

    if (engineMode === "clone") {
      // Keep hands-free mic paused when entering Clone Voice studio so 5s mic capture
      // and test synthesis never collide with continuous STT; tapping the orb starts listening.
      sessionTokenRef.current += 1;
      stopAudioAndMic();
      setMuted(true);
      mutedRef.current = true;
      setVoiceError(null);
      setPhase("idle");
      return () => {
        sessionTokenRef.current += 1;
        stopAudioAndMic();
      };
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
      } else if (engineModeRef.current === "clone") {
        if (!selectedClonedVoiceIdRef.current) {
          setVoiceError("Record or upload a 5s voice clip first.");
          setPhase("idle");
          return;
        }
        await speakStream(SAMPLE_VOICE_LINE, selectedClonedVoiceIdRef.current, {
          ...runtimeCfgRef.current,
          modelSpec: POCKET_TTS_CLONE_MODEL,
          signal: controller.signal,
          onProgress: (ev) => {
            if (!controller.signal.aborted) {
              setLoadProgress(mapPocketProgressToVoiceLoad(ev));
            }
          },
          onLevel: (lvl) => setOrbLevel(lvl),
          onFirstAudio: (ms) => {
            setLoadProgress(null);
            setLastMetrics(`${POCKET_TTS_CLONE_MODEL.shortName} · ${ms} ms`);
          },
        });
        setLoadProgress(null);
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
      if (engineModeRef.current === "clone" && !selectedClonedVoiceIdRef.current) {
        setVoiceError("Record or upload a 5s voice clip above first.");
        return;
      }
      setMuted(false);
      mutedRef.current = false;
      startListening();
    }
  }, [phase, startListening, transcribeFinalBuffer]);

  const toggleMute = useCallback(() => {
    if (mutedRef.current) {
      if (engineModeRef.current === "clone" && !selectedClonedVoiceIdRef.current) {
        setVoiceError("Record or upload a 5s voice clip above first.");
        return;
      }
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
    canCloneVoice,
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
    clonedVoices,
    selectedClonedVoiceId,
    selectClonedVoice,
    refreshClonedVoices,
    removeClonedVoice,
    pauseHandsFree,
    toggleMute,
    handleOrbClick,
    sampleVoice,
    submitTypedVoicePrompt,
  };
}

interface ClonedTestClip {
  readonly id: string;
  readonly voiceName: string;
  readonly prompt: string;
  readonly seed: number;
  readonly durationSec: number;
  readonly elapsedMs: number;
  readonly firstAudioMs: number;
  readonly blob: Blob;
  readonly objectUrl: string;
  readonly peaks: readonly number[];
  readonly inscription?: InscribedMediaRecord;
}

function VoiceCloneStudio({
  isLocalPreview,
  primaryGateway,
  fallbackGateway,
  strictSha256,
  clonedVoices,
  selectedClonedVoiceId,
  onSelectClonedVoice,
  onRefreshClonedVoices,
  onDeleteClonedVoice,
  onBeforeCloneAction,
  onInscribeClip,
  onOpenVoiceSettings,
}: {
  readonly isLocalPreview: boolean;
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly strictSha256: boolean;
  readonly clonedVoices: readonly ClonedVoiceRecord[];
  readonly selectedClonedVoiceId: string;
  readonly onSelectClonedVoice: (id: string) => void;
  readonly onRefreshClonedVoices: (preferredId?: string) => Promise<void>;
  readonly onDeleteClonedVoice: (id: string) => Promise<void>;
  readonly onBeforeCloneAction: () => void;
  readonly onInscribeClip?: (
    clip: GeneratedAudioPayload,
    onInscribed: (record: InscribedMediaRecord) => void,
  ) => void;
  readonly onOpenVoiceSettings?: () => void;
}) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const micCaptureRef = useRef<OfflineMicCapture | null>(null);
  const recTimerRef = useRef<number | null>(null);
  const cloneAbortRef = useRef<AbortController | null>(null);
  const speakAbortRef = useRef<AbortController | null>(null);
  const replayAudioRef = useRef<HTMLAudioElement | null>(null);
  const lastClipUrlRef = useRef<string | null>(null);

  const [collapsed, setCollapsed] = useState(false);
  const [voiceName, setVoiceName] = useState("");
  const [recording, setRecording] = useState(false);
  const [recordElapsedMs, setRecordElapsedMs] = useState(0);
  const [cloning, setCloning] = useState(false);
  const [cloneProgress, setCloneProgress] = useState<{ label: string; percent: number } | null>(
    null,
  );
  const [cloneNotice, setCloneNotice] = useState<string | null>(null);
  const [cloneError, setCloneError] = useState<string | null>(null);

  const [testPhrase, setTestPhrase] = useState(DEFAULT_CLONE_TEST_PHRASE);
  const [speakingTest, setSpeakingTest] = useState(false);
  const [synthProgress, setSynthProgress] = useState<{ label: string; percent: number } | null>(
    null,
  );
  const [lastClip, setLastClip] = useState<ClonedTestClip | null>(null);
  const [replaying, setReplaying] = useState(false);

  const selectedVoice =
    clonedVoices.find((v) => v.id === selectedClonedVoiceId) ?? clonedVoices[0] ?? null;

  useEffect(() => {
    if (!selectedVoice && collapsed) {
      setCollapsed(false);
    }
  }, [collapsed, selectedVoice]);

  useEffect(() => {
    return () => {
      if (recTimerRef.current !== null) {
        window.clearInterval(recTimerRef.current);
        recTimerRef.current = null;
      }
      if (micCaptureRef.current) {
        micCaptureRef.current.cancel();
        micCaptureRef.current = null;
      }
      cloneAbortRef.current?.abort();
      speakAbortRef.current?.abort();
      if (replayAudioRef.current) {
        replayAudioRef.current.pause();
      }
      if (lastClipUrlRef.current) {
        URL.revokeObjectURL(lastClipUrlRef.current);
        lastClipUrlRef.current = null;
      }
    };
  }, []);

  const stopRecordingTimer = useCallback(() => {
    if (recTimerRef.current !== null) {
      window.clearInterval(recTimerRef.current);
      recTimerRef.current = null;
    }
  }, []);

  const formatProgressPct = (ev: PocketProgressEvent): number => {
    if (ev.total > 0) {
      return Math.max(4, Math.min(100, Math.round((ev.loaded / ev.total) * 100)));
    }
    return ev.phase === "ready" ? 100 : 25;
  };

  const finishMicClone = useCallback(
    async (pcm16k: Float32Array) => {
      stopRecordingTimer();
      setRecording(false);
      setRecordElapsedMs(0);

      if (pcm16k.length < 1_600) {
        setCloneError("Recording was too short. Speak clearly for 3 to 5 seconds.");
        return;
      }

      const targetName =
        voiceName.trim() || `My Voice ${clonedVoices.length + 1}`;
      cloneAbortRef.current?.abort();
      const controller = new AbortController();
      cloneAbortRef.current = controller;

      setCloning(true);
      setCloneError(null);
      setCloneNotice(null);
      setCloneProgress({ label: "Encoding 5s voice clip...", percent: 18 });

      try {
        const res = await cloneVoiceFromPcm(pcm16k, targetName, {
          sampleRate: 16_000,
          primaryGateway,
          fallbackGateway,
          preferLocal: isLocalPreview,
          strictSha256,
          modelSpec: POCKET_TTS_CLONE_MODEL,
          signal: controller.signal,
          onProgress: (ev) => {
            if (!controller.signal.aborted) {
              setCloneProgress({ label: ev.message, percent: formatProgressPct(ev) });
            }
          },
        });
        if (controller.signal.aborted) return;
        await onRefreshClonedVoices(res.voice.id);
        setVoiceName("");
        setCloneNotice(
          `Saved "${res.voice.name}" (${res.durationSec.toFixed(1)}s · ${res.encodeMs} ms)`,
        );
      } catch (err) {
        if (!controller.signal.aborted) {
          setCloneError(err instanceof Error ? err.message : "Could not encode voice recording.");
        }
      } finally {
        if (cloneAbortRef.current === controller) {
          cloneAbortRef.current = null;
        }
        setCloning(false);
        setCloneProgress(null);
      }
    },
    [
      clonedVoices.length,
      fallbackGateway,
      isLocalPreview,
      onRefreshClonedVoices,
      primaryGateway,
      stopRecordingTimer,
      strictSha256,
      voiceName,
    ],
  );

  async function handleToggleRecord() {
    if (cloning) return;
    if (recording && micCaptureRef.current) {
      const cap = micCaptureRef.current;
      micCaptureRef.current = null;
      const pcm = cap.stopAndGetPcm16k();
      await finishMicClone(pcm);
      return;
    }

    onBeforeCloneAction();
    setCloneError(null);
    setCloneNotice(null);
    setRecordElapsedMs(0);

    const maxMs = Math.round(POCKET_TTS_MAX_REF_SEC * 1_000);
    const startedAt = performance.now();
    const capture = new OfflineMicCapture({
      vadAutoStop: false,
      maxRecordMs: maxMs,
      onAutoStop: (pcm16k) => {
        if (micCaptureRef.current === capture) {
          micCaptureRef.current = null;
        }
        void finishMicClone(pcm16k);
      },
    });
    micCaptureRef.current = capture;

    try {
      await capture.start();
      setRecording(true);
      stopRecordingTimer();
      recTimerRef.current = window.setInterval(() => {
        const elapsed = Math.min(maxMs, performance.now() - startedAt);
        setRecordElapsedMs(elapsed);
      }, 60);
    } catch (err) {
      micCaptureRef.current = null;
      stopRecordingTimer();
      setRecording(false);
      setCloneError(
        err instanceof Error ? err.message : "Microphone unavailable. Upload an audio clip instead.",
      );
    }
  }

  async function handleUploadClip(file: File | null) {
    if (!file || cloning || recording) return;
    onBeforeCloneAction();
    setCloneError(null);
    setCloneNotice(null);

    const targetName = voiceName.trim() || deriveVoiceNameFromFile(file.name);
    cloneAbortRef.current?.abort();
    const controller = new AbortController();
    cloneAbortRef.current = controller;

    setCloning(true);
    setCloneProgress({ label: `Decoding ${file.name}...`, percent: 12 });

    try {
      const res = await cloneVoiceFromBlob(file, targetName, {
        primaryGateway,
        fallbackGateway,
        preferLocal: isLocalPreview,
        strictSha256,
        modelSpec: POCKET_TTS_CLONE_MODEL,
        signal: controller.signal,
        onProgress: (ev) => {
          if (!controller.signal.aborted) {
            setCloneProgress({ label: ev.message, percent: formatProgressPct(ev) });
          }
        },
      });
      if (controller.signal.aborted) return;
      await onRefreshClonedVoices(res.voice.id);
      setVoiceName("");
      setCloneNotice(
        `Saved "${res.voice.name}" (${res.durationSec.toFixed(1)}s · ${res.encodeMs} ms)`,
      );
    } catch (err) {
      if (!controller.signal.aborted) {
        setCloneError(
          err instanceof Error ? err.message : "Could not decode or clone that audio file.",
        );
      }
    } finally {
      if (cloneAbortRef.current === controller) {
        cloneAbortRef.current = null;
      }
      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
      setCloning(false);
      setCloneProgress(null);
    }
  }

  async function handleSpeakTestPhrase() {
    if (!selectedVoice) {
      setCloneError("Record or upload a 5s clip first.");
      return;
    }

    if (speakingTest) {
      speakAbortRef.current?.abort();
      speakAbortRef.current = null;
      stopPocketPlayback();
      setSpeakingTest(false);
      setSynthProgress(null);
      return;
    }

    const phrase = testPhrase.trim();
    if (!phrase) return;

    onBeforeCloneAction();
    if (replayAudioRef.current) {
      replayAudioRef.current.pause();
      setReplaying(false);
    }

    speakAbortRef.current?.abort();
    const controller = new AbortController();
    speakAbortRef.current = controller;

    setCloneError(null);
    setSpeakingTest(true);
    setSynthProgress({ label: "Preparing Pocket-TTS...", percent: 10 });

    try {
      const seed = randomClipSeed();
      const res = await speakStream(phrase, selectedVoice.id, {
        primaryGateway,
        fallbackGateway,
        preferLocal: isLocalPreview,
        strictSha256,
        modelSpec: POCKET_TTS_CLONE_MODEL,
        voiceRecord: selectedVoice,
        seed,
        signal: controller.signal,
        onProgress: (ev) => {
          if (!controller.signal.aborted) {
            setSynthProgress({ label: ev.message, percent: formatProgressPct(ev) });
          }
        },
        onPlaybackStart: () => {
          if (!controller.signal.aborted) {
            setSynthProgress({ label: "Speaking...", percent: 100 });
          }
        },
      });
      if (controller.signal.aborted) return;

      if (lastClipUrlRef.current) {
        URL.revokeObjectURL(lastClipUrlRef.current);
      }
      const objectUrl = URL.createObjectURL(res.wavBlob);
      lastClipUrlRef.current = objectUrl;

      setLastClip({
        id: `vclone-${Date.now()}-${seed}`,
        voiceName: res.voiceName,
        prompt: phrase,
        seed,
        durationSec: res.durationSec,
        elapsedMs: res.elapsedMs,
        firstAudioMs: res.firstAudioMs,
        blob: res.wavBlob,
        objectUrl,
        peaks: computeWaveformPeaks(res.pcm24k, 32),
      });
    } catch (err) {
      if (!controller.signal.aborted) {
        setCloneError(err instanceof Error ? err.message : "Could not synthesize cloned voice.");
      }
    } finally {
      if (speakAbortRef.current === controller) {
        speakAbortRef.current = null;
      }
      setSpeakingTest(false);
      setSynthProgress(null);
    }
  }

  function handleReplayClip() {
    const el = replayAudioRef.current;
    if (!el || !lastClip) return;
    if (replaying) {
      el.pause();
      setReplaying(false);
      return;
    }
    el.currentTime = 0;
    setReplaying(true);
    void el.play().catch(() => setReplaying(false));
  }

  function handleDownloadClip() {
    if (!lastClip) return;
    const link = document.createElement("a");
    link.href = lastClip.objectUrl;
    link.download = `weights-voice-${slugifyVoiceName(lastClip.voiceName)}-${lastClip.seed}.wav`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  function handleInscribeClip() {
    if (!lastClip || !onInscribeClip) return;
    const payload: GeneratedAudioPayload = {
      id: lastClip.id,
      prompt: `${lastClip.voiceName}: ${lastClip.prompt}`,
      seed: lastClip.seed,
      durationSec: lastClip.durationSec,
      elapsedMs: lastClip.elapsedMs,
      backend: "wasm",
      blob: lastClip.blob,
      objectUrl: lastClip.objectUrl,
      peaks: lastClip.peaks,
      inscription: lastClip.inscription,
    };
    onInscribeClip(payload, (record) => {
      setLastClip((prev) => (prev && prev.id === lastClip.id ? { ...prev, inscription: record } : prev));
    });
  }

  const remainingSec = Math.max(0, POCKET_TTS_MAX_REF_SEC - recordElapsedMs / 1_000);
  const recordPct = Math.min(100, (recordElapsedMs / (POCKET_TTS_MAX_REF_SEC * 1_000)) * 100);

  if (collapsed && selectedVoice) {
    return (
      <div className="voice-clone-compact" data-testid="voice-clone-compact">
        <span className="voice-clone-compact-label">
          Cloned: <strong>{selectedVoice.name}</strong>
        </span>
        <button
          type="button"
          className="voice-pill-btn"
          onClick={() => setCollapsed(false)}
        >
          <span>Edit voice</span>
        </button>
      </div>
    );
  }

  return (
    <div className="voice-clone-panel" data-testid="voice-clone-panel">
      <div className="voice-clone-header">
        <div className="voice-clone-title-group">
          <span className="voice-clone-title">Clone Voice (Pocket-TTS)</span>
          <span className="voice-clone-badge">5s offline</span>
        </div>
        <div className="voice-clone-header-actions">
          {onOpenVoiceSettings ? (
            <button
              type="button"
              className="voice-clone-link-btn"
              data-voice-settings-trigger="true"
              onClick={onOpenVoiceSettings}
            >
              Engines
            </button>
          ) : null}
          {selectedVoice ? (
            <button
              type="button"
              className="voice-clone-link-btn"
              onClick={() => setCollapsed(true)}
            >
              Hide
            </button>
          ) : null}
        </div>
      </div>

      <div className="voice-clone-capture-row">
        <input
          type="text"
          className="voice-clone-input"
          value={voiceName}
          maxLength={48}
          disabled={recording || cloning}
          placeholder="Voice name (optional)"
          aria-label="Voice name"
          data-testid="clone-voice-name-input"
          onChange={(e) => setVoiceName(e.target.value)}
        />
        <div className="voice-clone-capture-btns">
          <button
            type="button"
            className="voice-pill-btn voice-clone-action-btn"
            data-active={recording ? "true" : "false"}
            disabled={cloning || speakingTest}
            data-testid="btn-clone-record"
            onClick={() => void handleToggleRecord()}
          >
            {recording ? <StopSquareIcon size={11} /> : <MicIcon size={13} />}
            <span>{recording ? `Stop (${remainingSec.toFixed(1)}s)` : "Record 5s"}</span>
          </button>
          <button
            type="button"
            className="voice-pill-btn voice-clone-action-btn"
            disabled={recording || cloning || speakingTest}
            data-testid="btn-clone-upload"
            onClick={() => fileInputRef.current?.click()}
          >
            <UploadIcon size={13} />
            <span>Upload clip</span>
          </button>
          <input
            ref={fileInputRef}
            type="file"
            accept="audio/*"
            className="visually-hidden"
            aria-label="Upload 5 second reference voice clip"
            data-testid="clone-voice-file-input"
            onChange={(e) => void handleUploadClip(e.target.files?.[0] ?? null)}
          />
        </div>
      </div>

      {recording ? (
        <div className="voice-clone-progress" role="status" aria-live="polite">
          <div className="voice-clone-progress-head">
            <span>Recording reference clip...</span>
            <span>{remainingSec.toFixed(1)}s</span>
          </div>
          <div className="load-progress-track">
            <div className="load-progress-fill" style={{ width: `${Math.max(3, recordPct)}%` }} />
          </div>
        </div>
      ) : cloneProgress ? (
        <div className="voice-clone-progress" role="status" aria-live="polite" data-testid="clone-encode-progress">
          <div className="voice-clone-progress-head">
            <span>{cloneProgress.label}</span>
            <span>{cloneProgress.percent}%</span>
          </div>
          <div className="load-progress-track">
            <div
              className="load-progress-fill"
              style={{ width: `${Math.max(5, cloneProgress.percent)}%` }}
            />
          </div>
        </div>
      ) : null}

      {cloneNotice ? (
        <div className="voice-clone-notice" role="status" data-testid="clone-status-notice">
          {cloneNotice}
        </div>
      ) : null}

      {clonedVoices.length > 0 ? (
        <div className="voice-clone-saved" data-testid="cloned-voices-list">
          <span className="voice-settings-label">Saved voices</span>
          <div className="voice-picker-pills">
            {clonedVoices.map((v) => {
              const isSelected = selectedVoice?.id === v.id;
              return (
                <span key={v.id} className="voice-clone-saved-chip" data-active={isSelected ? "true" : "false"}>
                  <button
                    type="button"
                    className="voice-clone-saved-select"
                    data-testid="cloned-voice-pill"
                    data-voice-id={v.id}
                    aria-pressed={isSelected}
                    onClick={() => onSelectClonedVoice(v.id)}
                  >
                    <span>{v.name}</span>
                    <span className="voice-pill-accent">{v.durationSec.toFixed(1)}s</span>
                  </button>
                  <button
                    type="button"
                    className="voice-clone-saved-delete"
                    aria-label={`Delete ${v.name}`}
                    title={`Delete ${v.name}`}
                    data-testid="btn-delete-cloned-voice"
                    onClick={() => void onDeleteClonedVoice(v.id)}
                  >
                    <CloseIcon size={11} />
                  </button>
                </span>
              );
            })}
          </div>
        </div>
      ) : null}

      {selectedVoice ? (
        <div className="voice-clone-test" data-testid="clone-test-section">
          <div className="voice-clone-test-row">
            <input
              type="text"
              className="voice-clone-input"
              value={testPhrase}
              disabled={speakingTest}
              placeholder="Test phrase to speak..."
              aria-label="Test phrase"
              data-testid="clone-test-phrase-input"
              onChange={(e) => setTestPhrase(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter") {
                  e.preventDefault();
                  void handleSpeakTestPhrase();
                }
              }}
            />
            <button
              type="button"
              className="voice-pill-btn voice-clone-speak-btn"
              data-active={speakingTest ? "true" : "false"}
              disabled={recording || cloning || (!speakingTest && !testPhrase.trim())}
              data-testid="btn-clone-speak"
              onClick={() => void handleSpeakTestPhrase()}
            >
              {speakingTest ? <StopSquareIcon size={11} /> : <VolumeIcon size={13} />}
              <span>{speakingTest ? "Stop" : "Speak"}</span>
            </button>
          </div>

          {synthProgress ? (
            <div className="voice-clone-progress" role="status" aria-live="polite" data-testid="clone-synth-progress">
              <div className="voice-clone-progress-head">
                <span>{synthProgress.label}</span>
                <span>{synthProgress.percent}%</span>
              </div>
              <div className="load-progress-track">
                <div
                  className="load-progress-fill"
                  style={{ width: `${Math.max(5, synthProgress.percent)}%` }}
                />
              </div>
            </div>
          ) : null}

          {lastClip ? (
            <div
              className="voice-clone-clip-bar"
              data-testid="clone-clip-result"
              data-wav-bytes={lastClip.blob.size}
              data-duration-sec={lastClip.durationSec.toFixed(2)}
            >
              <audio
                ref={replayAudioRef}
                src={lastClip.objectUrl}
                preload="metadata"
                className="visually-hidden"
                data-testid="clone-audio-element"
                onEnded={() => setReplaying(false)}
              />
              <button
                type="button"
                className="voice-pill-btn"
                data-testid="btn-clone-replay"
                onClick={handleReplayClip}
              >
                {replaying ? <PauseIcon size={12} /> : <PlayIcon size={12} />}
                <span>{replaying ? "Pause" : "Replay"}</span>
              </button>
              <span className="voice-clone-clip-meta">
                {lastClip.durationSec.toFixed(1)}s · {lastClip.firstAudioMs} ms
              </span>
              <div className="voice-clone-clip-actions">
                <button
                  type="button"
                  className="voice-pill-btn"
                  data-testid="btn-clone-download-wav"
                  onClick={handleDownloadClip}
                >
                  <DownloadIcon size={12} />
                  <span>WAV</span>
                </button>
                {onInscribeClip ? (
                  <button
                    type="button"
                    className="voice-pill-btn"
                    data-active={lastClip.inscription ? "true" : "false"}
                    data-testid="btn-clone-inscribe"
                    onClick={handleInscribeClip}
                  >
                    {lastClip.inscription ? <CheckIcon size={12} /> : <UploadIcon size={12} />}
                    <span>{lastClip.inscription ? "Inscribed" : "Inscribe"}</span>
                  </button>
                ) : null}
              </div>
            </div>
          ) : null}
        </div>
      ) : null}

      {cloneError ? (
        <div className="voice-clone-error" role="alert" data-testid="clone-error">
          {cloneError}
        </div>
      ) : null}
    </div>
  );
}

export function VoiceOrbDock({
  phase,
  muted,
  orbLevel,
  interimText,
  voiceError,
  loadProgress,
  engineMode = "neural",
  ttsModelId = "kokoro-82m-q8",
  voicePresetId = "af_heart",
  canCloneVoice = false,
  isLocalPreview = false,
  primaryGateway = "",
  fallbackGateway = "",
  strictSha256 = true,
  clonedVoices = [],
  selectedClonedVoiceId = "",
  onChangeEngineMode,
  onSelectClonedVoice,
  onRefreshClonedVoices,
  onDeleteClonedVoice,
  onBeforeCloneAction,
  onInscribeClonedClip,
  onOpenVoiceSettings,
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
  readonly engineMode?: VoiceEngineMode;
  readonly ttsModelId?: VoiceTtsModelId;
  readonly voicePresetId?: string;
  readonly canCloneVoice?: boolean;
  readonly isLocalPreview?: boolean;
  readonly primaryGateway?: string;
  readonly fallbackGateway?: string;
  readonly strictSha256?: boolean;
  readonly clonedVoices?: readonly ClonedVoiceRecord[];
  readonly selectedClonedVoiceId?: string;
  readonly onChangeEngineMode?: (mode: VoiceEngineMode) => void;
  readonly onSelectClonedVoice?: (id: string) => void;
  readonly onRefreshClonedVoices?: (preferredId?: string) => Promise<void>;
  readonly onDeleteClonedVoice?: (id: string) => Promise<void>;
  readonly onBeforeCloneAction?: () => void;
  readonly onInscribeClonedClip?: (
    clip: GeneratedAudioPayload,
    onInscribed: (record: InscribedMediaRecord) => void,
  ) => void;
  readonly onOpenVoiceSettings?: () => void;
  readonly cameraActive?: boolean;
  readonly cameraVideoRef?: React.RefObject<HTMLVideoElement | null>;
  readonly onFlipCamera?: () => void;
  readonly onSnapCamera?: () => void;
  readonly onOrbClick: () => void;
}) {
  const orbScale = (1 + orbLevel * 0.16).toFixed(3);
  const activeClonedVoice =
    clonedVoices.find((v) => v.id === selectedClonedVoiceId) ?? clonedVoices[0] ?? null;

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
    if (engineMode === "clone") {
      return activeClonedVoice ? `Tap to talk · ${activeClonedVoice.name}` : "Clone a 5s voice above";
    }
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

  const activeEngineLabel = (() => {
    if (engineMode === "browser") return "System Voice";
    if (engineMode === "clone") {
      return activeClonedVoice ? `Clone · ${activeClonedVoice.name}` : "Clone Voice";
    }
    const spec = getTtsModelSpec(ttsModelId);
    const preset = getVoicePreset(ttsModelId, voicePresetId);
    return `${spec.shortName} · ${preset.label}`;
  })();

  return (
    <div
      className="voice-dock"
      data-phase={phase}
      data-camera={cameraActive ? "true" : "false"}
      data-clone={engineMode === "clone" ? "true" : "false"}
    >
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

      {engineMode === "clone" && canCloneVoice && onSelectClonedVoice && onRefreshClonedVoices && onDeleteClonedVoice && onBeforeCloneAction ? (
        <VoiceCloneStudio
          isLocalPreview={isLocalPreview}
          primaryGateway={primaryGateway}
          fallbackGateway={fallbackGateway}
          strictSha256={strictSha256}
          clonedVoices={clonedVoices}
          selectedClonedVoiceId={selectedClonedVoiceId}
          onSelectClonedVoice={onSelectClonedVoice}
          onRefreshClonedVoices={onRefreshClonedVoices}
          onDeleteClonedVoice={onDeleteClonedVoice}
          onBeforeCloneAction={onBeforeCloneAction}
          onInscribeClip={onInscribeClonedClip}
          onOpenVoiceSettings={onOpenVoiceSettings}
        />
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

      {engineMode !== "clone" && canCloneVoice && onChangeEngineMode ? (
        <div className="voice-dock-engine-bar">
          {onOpenVoiceSettings ? (
            <button
              type="button"
              className="voice-pill-btn"
              data-voice-settings-trigger="true"
              onClick={onOpenVoiceSettings}
            >
              <span>{activeEngineLabel}</span>
            </button>
          ) : null}
          <button
            type="button"
            className="voice-pill-btn"
            data-testid="btn-dock-clone-voice"
            onClick={() => onChangeEngineMode("clone")}
          >
            <span>Clone Voice (Pocket-TTS)</span>
          </button>
        </div>
      ) : null}
    </div>
  );
}

export function VoiceSettingsPopover({
  open,
  engineMode,
  canCloneVoice = false,
  ttsModelId,
  voicePresetId,
  speed,
  voices,
  selectedVoiceUri,
  clonedVoices = [],
  selectedClonedVoiceId = "",
  phase,
  lastMetrics,
  onChangeEngineMode,
  onChangeTtsModelId,
  onChangeVoicePresetId,
  onSelectClonedVoice,
  onChangeSpeed,
  onChangeVoiceUri,
  onSampleVoice,
  onClose,
}: {
  readonly open: boolean;
  readonly engineMode: VoiceEngineMode;
  readonly canCloneVoice?: boolean;
  readonly ttsModelId: VoiceTtsModelId;
  readonly voicePresetId: string;
  readonly speed: number;
  readonly voices: readonly SpeechSynthesisVoice[];
  readonly selectedVoiceUri: string;
  readonly clonedVoices?: readonly ClonedVoiceRecord[];
  readonly selectedClonedVoiceId?: string;
  readonly phase: VoicePhase;
  readonly lastMetrics: string;
  readonly onChangeEngineMode: (mode: VoiceEngineMode) => void;
  readonly onChangeTtsModelId: (id: VoiceTtsModelId) => void;
  readonly onChangeVoicePresetId: (id: string) => void;
  readonly onSelectClonedVoice?: (id: string) => void;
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
          {canCloneVoice ? (
            <button
              type="button"
              className="voice-pill-btn"
              data-active={engineMode === "clone" ? "true" : "false"}
              data-testid="voice-model-clone"
              onClick={() => {
                onChangeEngineMode("clone");
                onClose();
              }}
            >
              <span>Clone Voice (Pocket-TTS)</span>
            </button>
          ) : null}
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
      ) : engineMode === "clone" ? (
        <div className="voice-settings-section">
          <span className="voice-settings-label">Cloned voice</span>
          {clonedVoices.length > 0 && onSelectClonedVoice ? (
            <div className="voice-picker-pills">
              {clonedVoices.map((v) => (
                <button
                  key={v.id}
                  type="button"
                  className="voice-pill-btn"
                  data-active={selectedClonedVoiceId === v.id ? "true" : "false"}
                  onClick={() => onSelectClonedVoice(v.id)}
                >
                  <span>{v.name}</span>
                  <span className="voice-pill-accent">{v.durationSec.toFixed(1)}s</span>
                </button>
              ))}
            </div>
          ) : (
            <span className="voice-opt-desc">
              Record 5s or upload a clip in the Voice Dock to clone a voice offline.
            </span>
          )}
        </div>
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
            disabled={
              phase === "thinking" ||
              phase === "loading" ||
              (engineMode === "clone" && clonedVoices.length === 0)
            }
            onClick={onSampleVoice}
          >
            <VolumeIcon size={14} />
            <span>Sample</span>
          </button>
          {engineMode === "neural" || engineMode === "clone" ? (
            <button
              type="button"
              className="voice-sample-btn subtle"
              disabled={phase === "thinking" || phase === "loading"}
              onClick={() => {
                void (async () => {
                  await Promise.all([
                    neuralVoiceRuntime.unloadAll(),
                    clearVoiceCache(),
                    unloadPocketTts(),
                    clearPocketTtsCache(),
                  ]);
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

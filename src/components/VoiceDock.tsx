import { useCallback, useEffect, useRef, useState } from "react";
import {
  cleanTextForVoice,
  getSpeechRecognitionCtor,
  isSpeechSynthesisSupported,
  listEnglishSpeechVoices,
  type SpeechRecognitionInstanceLike,
} from "../voice-engine.ts";
import { VolumeIcon } from "./Icons.tsx";

export interface VoiceTurnResult {
  readonly replyText: string;
  readonly tokensPerSecond: number;
  readonly modelName: string;
}

export type VoicePhase = "idle" | "listening" | "thinking" | "speaking";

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
  const [phase, setPhase] = useState<VoicePhase>("idle");
  const [muted, setMuted] = useState(false);
  const [orbLevel, setOrbLevel] = useState(0);
  const [interimText, setInterimText] = useState("");
  const [voiceError, setVoiceError] = useState<string | null>(null);
  const [availableVoices, setAvailableVoices] = useState<SpeechSynthesisVoice[]>(() =>
    listEnglishSpeechVoices(),
  );
  const [selectedVoiceUri, setSelectedVoiceUri] = useState<string>("");

  const activeRef = useRef(active);
  const mutedRef = useRef(muted);
  const selectedVoiceUriRef = useRef(selectedVoiceUri);
  const runTurnRef = useRef(onRunVoiceTurn);
  const sessionTokenRef = useRef(0);

  const browserRecRef = useRef<SpeechRecognitionInstanceLike | null>(null);
  const abortTurnRef = useRef<AbortController | null>(null);
  const speakPulseTimerRef = useRef<number | null>(null);

  activeRef.current = active;
  mutedRef.current = muted;
  selectedVoiceUriRef.current = selectedVoiceUri;
  runTurnRef.current = onRunVoiceTurn;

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
      if (chosen) {
        utterance.voice = chosen;
      }
      utterance.rate = 1.04;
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

        setPhase("speaking");
        await speakBrowserText(result.replyText, controller.signal);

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

  const startListening = useCallback(() => {
    stopAudioAndMic();
    sessionTokenRef.current += 1;
    const token = sessionTokenRef.current;

    if (!activeRef.current || mutedRef.current) {
      setPhase("idle");
      return;
    }

    const Ctor = getSpeechRecognitionCtor();
    if (!Ctor) {
      setVoiceError("Speech recognition is unavailable here. Type below to hear spoken replies.");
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
        setVoiceError("Browser speech service blocked (for example Brave Shields). You can still type below to hear replies spoken.");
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
      setVoiceError(`Browser speech error (${code || "unknown"}).`);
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
      setVoiceError("Could not start microphone listener.");
      setPhase("idle");
    }
  }, [processUserUtterance, stopAudioAndMic]);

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
  }, [active, startListening, stopAudioAndMic]);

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
    await speakBrowserText(SAMPLE_VOICE_LINE, controller.signal);

    if (!controller.signal.aborted && token === sessionTokenRef.current && activeRef.current) {
      if (!mutedRef.current) {
        startListening();
      } else {
        setPhase("idle");
      }
    }
  }, [speakBrowserText, startListening, stopAudioAndMic]);

  const handleOrbClick = useCallback(() => {
    if (phase === "speaking" || phase === "thinking") {
      setMuted(false);
      mutedRef.current = false;
      startListening();
      return;
    }
    if (phase === "listening" && browserRecRef.current) {
      browserRecRef.current.stop();
      return;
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
    phase,
    muted,
    orbLevel,
    interimText,
    voiceError,
    availableVoices,
    selectedVoiceUri,
    setSelectedVoiceUri,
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
  readonly interimText: string;
  readonly voiceError: string | null;
  readonly onOrbClick: () => void;
}

export function VoiceOrbDock({
  phase,
  muted,
  orbLevel,
  interimText,
  voiceError,
  onOrbClick,
}: VoiceOrbDockProps) {
  const orbScale = (1 + orbLevel * 0.16).toFixed(3);

  const phaseLabel = (() => {
    if (phase === "thinking") return "Thinking...";
    if (phase === "speaking") return "Speaking";
    if (phase === "listening") return "Listening";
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
  readonly voices: readonly SpeechSynthesisVoice[];
  readonly selectedVoiceUri: string;
  readonly phase: VoicePhase;
  readonly onChangeVoiceUri: (uri: string) => void;
  readonly onSampleVoice: () => void;
  readonly onClose: () => void;
}

export function VoiceSettingsPopover({
  open,
  voices,
  selectedVoiceUri,
  phase,
  onChangeVoiceUri,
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

  const topVoices = voices.slice(0, 6);

  return (
    <div ref={ref} className="voice-settings-popover" role="dialog" aria-label="Voice settings">
      <div className="voice-settings-section">
        <span className="voice-settings-label">Device voice</span>
        {topVoices.length > 0 ? (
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
                <span className="voice-opt-desc">
                  {voice.lang}
                  {voice.localService ? " · Local" : ""}
                </span>
              </button>
            ))}
          </div>
        ) : (
          <span className="voice-opt-desc">Using your browser&apos;s default system voice.</span>
        )}
      </div>

      <div className="voice-settings-footer">
        <button
          type="button"
          className="voice-sample-btn"
          disabled={phase === "thinking"}
          onClick={onSampleVoice}
        >
          <VolumeIcon size={14} />
          <span>Sample voice</span>
        </button>
      </div>
    </div>
  );
}

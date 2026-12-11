import { useEffect, useRef, useState } from "react";
import {
  decodeAudioBlobTo16kMono,
  getSharedNeuralVoiceClient,
} from "../voice-engine.ts";
import { ArrowUpIcon, CloseIcon, StopSquareIcon } from "./Icons.tsx";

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

interface DictationBarProps {
  readonly onCancel: () => void;
  readonly onComplete: (transcript: string, autoSend: boolean) => void;
  readonly onError: (message: string) => void;
}

export function DictationBar({ onCancel, onComplete, onError }: DictationBarProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [transcribing, setTranscribing] = useState(false);
  const [livePreview, setLivePreview] = useState("");

  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const recorderRef = useRef<MediaRecorder | null>(null);
  const recognitionRef = useRef<SpeechRecognitionInstanceLike | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const speechTranscriptRef = useRef("");
  const speechFailedRef = useRef(false);
  const finishingRef = useRef(false);
  const rafRef = useRef(0);

  const onCancelRef = useRef(onCancel);
  const onCompleteRef = useRef(onComplete);
  const onErrorRef = useRef(onError);
  onCancelRef.current = onCancel;
  onCompleteRef.current = onComplete;
  onErrorRef.current = onError;

  function teardownStreams() {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
    if (recognitionRef.current) {
      try {
        recognitionRef.current.onresult = null;
        recognitionRef.current.onerror = null;
        recognitionRef.current.onend = null;
        recognitionRef.current.abort();
      } catch {
        // ignore
      }
      recognitionRef.current = null;
    }
    if (streamRef.current) {
      for (const track of streamRef.current.getTracks()) {
        track.stop();
      }
      streamRef.current = null;
    }
    if (audioCtxRef.current) {
      void audioCtxRef.current.close().catch(() => {});
      audioCtxRef.current = null;
    }
  }

  useEffect(() => {
    let cancelled = false;
    const history: number[] = [];
    let lastSampleAt = 0;

    async function boot() {
      // Start browser SpeechRecognition in parallel if available (instant text when allowed)
      const Ctor = getSpeechRecognitionCtor();
      if (Ctor) {
        try {
          const rec = new Ctor();
          rec.continuous = true;
          rec.interimResults = true;
          rec.lang = navigator.language || "en-US";
          rec.onresult = (event) => {
            if (cancelled) return;
            let text = "";
            for (let i = 0; i < event.results.length; i += 1) {
              text += event.results[i][0]?.transcript ?? "";
            }
            const clean = text.trim();
            speechTranscriptRef.current = clean;
            setLivePreview(clean);
          };
          rec.onerror = () => {
            speechFailedRef.current = true;
          };
          recognitionRef.current = rec;
          rec.start();
        } catch {
          speechFailedRef.current = true;
        }
      } else {
        speechFailedRef.current = true;
      }

      if (!navigator.mediaDevices?.getUserMedia) {
        if (!Ctor) {
          onErrorRef.current("Microphone capture is unavailable in this browser.");
          onCancelRef.current();
        }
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
        if (!cancelled) {
          onErrorRef.current("Microphone permission denied.");
          onCancelRef.current();
        }
        return;
      }

      if (cancelled) {
        for (const t of stream.getTracks()) t.stop();
        return;
      }

      streamRef.current = stream;

      const AudioCtx =
        window.AudioContext ||
        (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
      const audioCtx = new AudioCtx();
      audioCtxRef.current = audioCtx;
      const source = audioCtx.createMediaStreamSource(stream);
      const analyser = audioCtx.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      const samples = new Float32Array(analyser.fftSize);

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
      chunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) {
          chunksRef.current.push(ev.data);
        }
      };
      recorderRef.current = recorder;
      recorder.start(150);

      const draw = (now: number) => {
        if (cancelled) return;
        const canvas = canvasRef.current;
        if (canvas) {
          const dpr = Math.min(window.devicePixelRatio || 1, 2);
          const cssW = canvas.clientWidth || 300;
          const cssH = canvas.clientHeight || 30;
          if (canvas.width !== Math.round(cssW * dpr) || canvas.height !== Math.round(cssH * dpr)) {
            canvas.width = Math.round(cssW * dpr);
            canvas.height = Math.round(cssH * dpr);
          }

          if (now - lastSampleAt >= 42) {
            lastSampleAt = now;
            analyser.getFloatTimeDomainData(samples);
            let sum = 0;
            for (let i = 0; i < samples.length; i += 1) {
              sum += samples[i] * samples[i];
            }
            const rms = Math.sqrt(sum / samples.length);
            const normalized = Math.min(1, Math.max(0, (rms - 0.008) * 9.5));
            const maxBars = Math.max(24, Math.floor(cssW / 5));
            history.push(normalized);
            while (history.length > maxBars) {
              history.shift();
            }
          }

          const ctx = canvas.getContext("2d");
          if (ctx) {
            ctx.save();
            ctx.scale(dpr, dpr);
            ctx.clearRect(0, 0, cssW, cssH);

            const style = getComputedStyle(canvas);
            const barColor = style.color || "#ececec";
            const step = 5;
            const barWidth = 2;
            const totalSlots = Math.max(1, Math.floor((cssW - 4) / step));
            const midY = cssH / 2;

            for (let slot = 0; slot < totalSlots; slot += 1) {
              const historyIndex = history.length - (totalSlots - slot);
              const level = historyIndex >= 0 ? history[historyIndex] : 0;
              const x = 2 + slot * step;

              if (level < 0.04) {
                ctx.globalAlpha = 0.28;
                ctx.fillStyle = barColor;
                ctx.beginPath();
                ctx.roundRect(x, midY - 1, barWidth, 2, 1);
                ctx.fill();
              } else {
                const h = Math.max(4, Math.min(cssH - 4, 3 + level * (cssH - 6)));
                ctx.globalAlpha = 0.45 + level * 0.55;
                ctx.fillStyle = barColor;
                ctx.beginPath();
                ctx.roundRect(x, midY - h / 2, barWidth, h, 1);
                ctx.fill();
              }
            }
            ctx.restore();
          }
        }
        rafRef.current = requestAnimationFrame(draw);
      };

      rafRef.current = requestAnimationFrame(draw);
    }

    void boot();

    return () => {
      cancelled = true;
      if (recorderRef.current && recorderRef.current.state !== "inactive") {
        try {
          recorderRef.current.ondataavailable = null;
          recorderRef.current.onstop = null;
          recorderRef.current.stop();
        } catch {
          // ignore
        }
      }
      recorderRef.current = null;
      teardownStreams();
    };
  }, []);

  async function handleFinish(autoSend: boolean) {
    if (finishingRef.current) return;
    finishingRef.current = true;

    const recorder = recorderRef.current;
    const stopPromise =
      recorder && recorder.state !== "inactive"
        ? new Promise<Blob>((resolve) => {
            recorder.onstop = () => {
              resolve(new Blob(chunksRef.current, { type: recorder.mimeType || "audio/webm" }));
            };
            recorder.stop();
          })
        : Promise.resolve(new Blob(chunksRef.current, { type: "audio/webm" }));

    if (recognitionRef.current) {
      try {
        recognitionRef.current.stop();
      } catch {
        // ignore
      }
    }

    const audioBlob = await stopPromise;
    recorderRef.current = null;
    teardownStreams();

    // If browser SpeechRecognition already captured text cleanly, use it instantly!
    const instantText = speechTranscriptRef.current.trim();
    if (instantText) {
      onCompleteRef.current(instantText, autoSend);
      return;
    }

    // Otherwise fall back seamlessly to local Whisper-tiny.en ONNX (works in Brave/Firefox/all browsers!)
    if (audioBlob.size < 1000) {
      onCancelRef.current();
      return;
    }

    setTranscribing(true);
    try {
      const client = getSharedNeuralVoiceClient();
      const pcm = await decodeAudioBlobTo16kMono(audioBlob);
      const res = await client.transcribe(pcm);
      const text = res.text.trim();
      if (text) {
        onCompleteRef.current(text, autoSend);
      } else {
        onCancelRef.current();
      }
    } catch (error) {
      onErrorRef.current(
        error instanceof Error ? error.message : "Could not transcribe dictation audio.",
      );
      onCancelRef.current();
    }
  }

  function handleCancelClick() {
    if (finishingRef.current) return;
    finishingRef.current = true;
    if (recorderRef.current && recorderRef.current.state !== "inactive") {
      try {
        recorderRef.current.ondataavailable = null;
        recorderRef.current.onstop = null;
        recorderRef.current.stop();
      } catch {
        // ignore
      }
    }
    recorderRef.current = null;
    teardownStreams();
    onCancelRef.current();
  }

  return (
    <div className="dictation-row" role="region" aria-label="Voice dictation">
      <button
        type="button"
        className="dictation-circle-btn"
        title="Cancel dictation"
        aria-label="Cancel dictation"
        disabled={transcribing}
        onClick={handleCancelClick}
      >
        <CloseIcon size={16} />
      </button>

      <div className="dictation-wave-wrap" title={livePreview || "Listening..."}>
        {transcribing ? (
          <span className="dictation-transcribing">Transcribing locally...</span>
        ) : (
          <canvas ref={canvasRef} className="dictation-canvas" aria-hidden="true" />
        )}
      </div>

      <div className="composer-tools-right">
        <button
          type="button"
          className="dictation-circle-btn"
          title="Stop dictation"
          aria-label="Stop dictation"
          disabled={transcribing}
          onClick={() => void handleFinish(false)}
        >
          <StopSquareIcon size={12} />
        </button>

        <button
          type="button"
          className="send-btn"
          title="Send dictated message"
          aria-label="Send"
          disabled={transcribing}
          onClick={() => void handleFinish(true)}
        >
          <ArrowUpIcon size={17} />
        </button>
      </div>
    </div>
  );
}

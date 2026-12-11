import { useEffect, useRef, useState } from "react";
import {
  getSpeechRecognitionCtor,
  type SpeechRecognitionInstanceLike,
} from "../voice-engine.ts";
import { ArrowUpIcon, CloseIcon, StopSquareIcon } from "./Icons.tsx";

interface DictationBarProps {
  readonly onCancel: () => void;
  readonly onComplete: (transcript: string, autoSend: boolean) => void;
  readonly onError: (message: string) => void;
}

export function DictationBar({ onCancel, onComplete, onError }: DictationBarProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [livePreview, setLivePreview] = useState("");

  const streamRef = useRef<MediaStream | null>(null);
  const audioCtxRef = useRef<AudioContext | null>(null);
  const recognitionRef = useRef<SpeechRecognitionInstanceLike | null>(null);
  const transcriptRef = useRef("");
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
      const Ctor = getSpeechRecognitionCtor();
      if (!Ctor) {
        onErrorRef.current("Voice dictation is not supported in this browser.");
        onCancelRef.current();
        return;
      }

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
          transcriptRef.current = clean;
          setLivePreview(clean);
        };
        rec.onerror = (event) => {
          if (cancelled || finishingRef.current) return;
          const code = event?.error || "";
          if (code === "no-speech" || code === "aborted") return;
          if (code === "network") {
            onErrorRef.current("Browser dictation blocked by browser privacy settings.");
          } else if (code === "not-allowed" || code === "service-not-allowed") {
            onErrorRef.current("Microphone permission denied.");
          }
          onCancelRef.current();
        };
        recognitionRef.current = rec;
        rec.start();
      } catch {
        onErrorRef.current("Could not start browser dictation.");
        onCancelRef.current();
        return;
      }

      let analyser: AnalyserNode | null = null;
      let samples: Float32Array<ArrayBuffer> | null = null;

      if (navigator.mediaDevices?.getUserMedia) {
        try {
          const stream = await navigator.mediaDevices.getUserMedia({
            audio: {
              echoCancellation: true,
              noiseSuppression: true,
              autoGainControl: true,
            },
          });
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
          analyser = audioCtx.createAnalyser();
          analyser.fftSize = 256;
          source.connect(analyser);
          samples = new Float32Array(analyser.fftSize);
        } catch {
          // SpeechRecognition can still run even if analyser stream is unavailable
        }
      }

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
            let normalized = 0;
            if (analyser && samples) {
              analyser.getFloatTimeDomainData(samples);
              let sum = 0;
              for (let i = 0; i < samples.length; i += 1) {
                sum += samples[i] * samples[i];
              }
              const rms = Math.sqrt(sum / samples.length);
              normalized = Math.min(1, Math.max(0, (rms - 0.008) * 9.5));
            }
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
      teardownStreams();
    };
  }, []);

  function handleFinish(autoSend: boolean) {
    if (finishingRef.current) return;
    finishingRef.current = true;
    teardownStreams();
    const text = transcriptRef.current.trim();
    if (text) {
      onCompleteRef.current(text, autoSend);
    } else {
      onCancelRef.current();
    }
  }

  function handleCancelClick() {
    if (finishingRef.current) return;
    finishingRef.current = true;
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
        onClick={handleCancelClick}
      >
        <CloseIcon size={16} />
      </button>

      <div className="dictation-wave-wrap" title={livePreview || "Listening..."}>
        <canvas ref={canvasRef} className="dictation-canvas" aria-hidden="true" />
      </div>

      <div className="composer-tools-right">
        <button
          type="button"
          className="dictation-circle-btn"
          title="Stop dictation"
          aria-label="Stop dictation"
          onClick={() => handleFinish(false)}
        >
          <StopSquareIcon size={12} />
        </button>

        <button
          type="button"
          className="send-btn"
          title="Send dictated message"
          aria-label="Send"
          onClick={() => handleFinish(true)}
        >
          <ArrowUpIcon size={17} />
        </button>
      </div>
    </div>
  );
}

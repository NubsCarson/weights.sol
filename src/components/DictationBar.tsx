import { useEffect, useRef, useState } from "react";
import { OfflineMicCapture } from "../voice-mic-recorder.ts";
import { neuralVoiceRuntime, type VoiceLoadProgress } from "../voice-tts-engine.ts";
import { ArrowUpIcon, CloseIcon, StopSquareIcon } from "./Icons.tsx";

export function DictationBar({
  isLocalPreview,
  primaryGateway,
  fallbackGateway,
  strictSha256,
  onCancel,
  onComplete,
  onError,
}: {
  readonly isLocalPreview: boolean;
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly strictSha256: boolean;
  readonly onCancel: () => void;
  readonly onComplete: (transcript: string, autoSend: boolean) => void;
  readonly onError: (message: string) => void;
}) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const [livePreview, setLivePreview] = useState("");
  const [transcribing, setTranscribing] = useState(false);

  const micRef = useRef<OfflineMicCapture | null>(null);
  const levelRef = useRef(0);
  const finishingRef = useRef(false);
  const liveBusyRef = useRef(false);
  const rafRef = useRef(0);

  const onCancelRef = useRef(onCancel);
  const onCompleteRef = useRef(onComplete);
  const onErrorRef = useRef(onError);
  const runtimeCfgRef = useRef({
    primaryGateway,
    fallbackGateway,
    preferLocal: isLocalPreview,
    strictSha256,
  });
  onCancelRef.current = onCancel;
  onCompleteRef.current = onComplete;
  onErrorRef.current = onError;
  runtimeCfgRef.current = {
    primaryGateway,
    fallbackGateway,
    preferLocal: isLocalPreview,
    strictSha256,
  };

  function teardown() {
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
    if (micRef.current) {
      micRef.current.cancel();
      micRef.current = null;
    }
  }

  useEffect(() => {
    let cancelled = false;
    const history: number[] = [];
    let lastSampleAt = 0;

    function drawWave(now: number) {
      if (cancelled) return;
      const canvas = canvasRef.current;
      if (canvas) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const parentW = canvas.parentElement?.clientWidth || 280;
        const width = Math.max(80, Math.floor(parentW));
        const height = 28;
        const targetW = Math.round(width * dpr);
        const targetH = Math.round(height * dpr);
        if (canvas.width !== targetW || canvas.height !== targetH) {
          canvas.width = targetW;
          canvas.height = targetH;
        }
        const ctx = canvas.getContext("2d");
        if (ctx) {
          if (now - lastSampleAt >= 48) {
            lastSampleAt = now;
            history.push(Math.max(0.06, Math.min(1, levelRef.current)));
            const maxBars = Math.max(24, Math.floor(width / 4));
            if (history.length > maxBars) history.shift();
          }

          ctx.save();
          ctx.scale(dpr, dpr);
          ctx.clearRect(0, 0, width, height);

          const style = getComputedStyle(canvas);
          const barColor = style.color || "#ffffff";
          const midY = height / 2;
          const step = 4;
          const barW = 2;
          const count = Math.floor(width / step);
          const startIndex = Math.max(0, history.length - count);

          ctx.fillStyle = barColor;
          for (let i = 0; i < count; i += 1) {
            const idx = startIndex + i;
            const amp = idx < history.length ? history[idx] : 0.05;
            const barH = Math.max(2, amp * (height - 6));
            const x = i * step;
            ctx.globalAlpha = idx < history.length ? 0.35 + amp * 0.65 : 0.16;
            ctx.fillRect(x, midY - barH / 2, barW, barH);
          }
          ctx.restore();
        }
      }
      rafRef.current = requestAnimationFrame(drawWave);
    }

    async function boot() {
      try {
        if (!neuralVoiceRuntime.isSttLoaded()) {
          await neuralVoiceRuntime.ensureSttLoaded({
            ...runtimeCfgRef.current,
            onProgress: (ev: VoiceLoadProgress) => {
              if (cancelled) return;
              const pct = ev.total > 0 ? Math.min(100, Math.round((ev.loaded / ev.total) * 100)) : 0;
              setLivePreview(pct > 0 && pct < 100 ? `Loading voice (${pct}%)` : "");
            },
          });
        }
        if (cancelled) return;
        setLivePreview("");

        const capture = new OfflineMicCapture({
          vadAutoStop: false,
          liveSnapshotIntervalMs: 420,
          onLevel: (lvl) => {
            levelRef.current = lvl;
          },
          onLiveSnapshot: (pcm16k) => {
            if (cancelled || finishingRef.current || liveBusyRef.current || pcm16k.length < 2_400) {
              return;
            }
            // Skip near-silent buffers so Moonshine never hallucinates on room noise.
            let sumSq = 0;
            for (let i = 0; i < pcm16k.length; i += 4) sumSq += pcm16k[i]! * pcm16k[i]!;
            const rms = Math.sqrt(sumSq / Math.max(1, pcm16k.length / 4));
            if (rms < 0.012) return;
            liveBusyRef.current = true;
            void neuralVoiceRuntime
              .transcribePcm16k(pcm16k, runtimeCfgRef.current)
              .then((res) => {
                const text = res.text.trim();
                const isRepetitionLoop = /^(\b\w+\b)(?:\s+\1){3,}/i.test(text);
                if (!cancelled && !finishingRef.current && text && !isRepetitionLoop) {
                  setLivePreview(text);
                }
              })
              .catch(() => {})
              .finally(() => {
                liveBusyRef.current = false;
              });
          },
        });
        micRef.current = capture;
        await capture.start();
        if (cancelled) {
          capture.cancel();
          return;
        }
        rafRef.current = requestAnimationFrame(drawWave);
      } catch (err) {
        if (cancelled) return;
        onErrorRef.current(
          err instanceof Error ? err.message : "Could not start microphone dictation.",
        );
        onCancelRef.current();
      }
    }

    void boot();
    return () => {
      cancelled = true;
      teardown();
    };
  }, []);

  async function handleFinish(autoSend: boolean) {
    if (finishingRef.current || transcribing) return;
    finishingRef.current = true;
    const capture = micRef.current;
    micRef.current = null;
    if (rafRef.current) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }

    const pcm = capture ? capture.stopAndGetPcm16k() : new Float32Array(0);
    if (pcm.length < 1_600) {
      onCompleteRef.current("", false);
      return;
    }

    setTranscribing(true);
    try {
      const res = await neuralVoiceRuntime.transcribePcm16k(pcm, runtimeCfgRef.current);
      onCompleteRef.current(res.text.trim(), autoSend);
    } catch (err) {
      onErrorRef.current(err instanceof Error ? err.message : "Transcription failed.");
      onCancelRef.current();
    }
  }

  function handleCancelClick() {
    finishingRef.current = true;
    teardown();
    onCancelRef.current();
  }

  return (
    <div className="dictation-shell" role="region" aria-label="Voice dictation">
      {livePreview ? (
        <div className="dictation-preview" aria-live="polite">
          {livePreview}
        </div>
      ) : null}

      <div className="dictation-bar">
        <button
          type="button"
          className="composer-icon-btn dictation-cancel-btn"
          title="Cancel dictation"
          aria-label="Cancel dictation"
          disabled={transcribing}
          onClick={handleCancelClick}
        >
          <CloseIcon size={18} />
        </button>

        <div className="dictation-center">
          {transcribing ? (
            <span className="dictation-transcribing">Transcribing...</span>
          ) : (
            <canvas ref={canvasRef} className="dictation-wave" aria-hidden="true" />
          )}
        </div>

        <div className="dictation-actions">
          <button
            type="button"
            className="composer-icon-btn dictation-done-btn"
            title="Stop and insert text"
            aria-label="Stop and insert text"
            disabled={transcribing}
            onClick={() => void handleFinish(false)}
          >
            <StopSquareIcon size={13} />
          </button>
          <button
            type="button"
            className="send-btn"
            title="Transcribe and send"
            aria-label="Transcribe and send"
            disabled={transcribing}
            onClick={() => void handleFinish(true)}
          >
            <ArrowUpIcon size={17} />
          </button>
        </div>
      </div>
    </div>
  );
}

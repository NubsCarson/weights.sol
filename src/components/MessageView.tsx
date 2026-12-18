import { useEffect, useRef, useState } from "react";
import {
  parseMarkdownBlocks,
  tokenizeInlineMarkdown,
  type MarkdownBlock,
} from "../markdown.ts";
import type { ChatMessage, GeneratedAudioPayload, GeneratedImagePayload } from "../types.ts";
import { cleanTextForVoice, isSpeechSynthesisSupported } from "../voice-engine.ts";
import {
  CheckIcon,
  ChevronRightIcon,
  CodeIcon,
  CopyIcon,
  DownloadIcon,
  FileTextIcon,
  PauseIcon,
  PlayIcon,
  RefreshIcon,
  SparkleIcon,
  StopSquareIcon,
  UploadIcon,
  VolumeIcon,
  WeightsMarkIcon,
} from "./Icons.tsx";

function InlineText({ text }: { readonly text: string }) {
  const lines = text.split("\n");
  return (
    <>
      {lines.map((line, lineIdx) => {
        const tokens = tokenizeInlineMarkdown(line);
        return (
          <span key={lineIdx}>
            {lineIdx > 0 ? <br /> : null}
            {tokens.map((token, idx) => {
              if (token.type === "bold") {
                return <strong key={idx}>{token.value}</strong>;
              }
              if (token.type === "italic") {
                return <em key={idx}>{token.value}</em>;
              }
              if (token.type === "code") {
                return (
                  <code key={idx} className="inline-code">
                    {token.value}
                  </code>
                );
              }
              if (token.type === "link") {
                return (
                  <a
                    key={idx}
                    href={token.href}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="prose-link"
                  >
                    {token.label}
                  </a>
                );
              }
              return <span key={idx}>{token.value}</span>;
            })}
          </span>
        );
      })}
    </>
  );
}

function CodeBlock({
  lang,
  code,
  isStreaming,
}: {
  readonly lang: string;
  readonly code: string;
  readonly isStreaming: boolean;
}) {
  const [copied, setCopied] = useState(false);
  const [view, setView] = useState<"code" | "preview">("code");
  const isHtml = lang === "html" || lang === "htm";
  const showingPreview = isHtml && !isStreaming && view === "preview";

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(code);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div className="code-block" data-preview={showingPreview ? "true" : "false"}>
      <div className="code-block-header">
        <span className="code-block-lang">{lang || "code"}</span>
        <div className="code-block-actions">
          {isHtml && !isStreaming ? (
            <div className="code-view-switch" role="tablist" aria-label="Code view">
              <button
                type="button"
                role="tab"
                className="code-action-btn code-tab-btn"
                aria-selected={!showingPreview}
                data-active={!showingPreview ? "true" : "false"}
                onClick={() => setView("code")}
              >
                <CodeIcon size={13} />
                <span>Code</span>
              </button>
              <button
                type="button"
                role="tab"
                className="code-action-btn code-tab-btn"
                aria-selected={showingPreview}
                data-active={showingPreview ? "true" : "false"}
                onClick={() => setView("preview")}
              >
                <PlayIcon size={12} />
                <span>Preview</span>
              </button>
            </div>
          ) : null}
          <button type="button" className="code-action-btn" onClick={() => void handleCopy()}>
            {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
            <span>{copied ? "Copied" : "Copy"}</span>
          </button>
        </div>
      </div>
      {showingPreview ? (
        <div className="preview-box">
          <iframe
            className="preview-frame"
            title="Sandboxed HTML preview"
            sandbox="allow-scripts allow-forms"
            srcDoc={code}
          />
        </div>
      ) : (
        <pre className="code-block-pre">
          <code>{code}</code>
        </pre>
      )}
    </div>
  );
}

function MarkdownContent({
  content,
  isStreaming,
}: {
  readonly content: string;
  readonly isStreaming: boolean;
}) {
  const blocks: MarkdownBlock[] = parseMarkdownBlocks(content);
  return (
    <div className="assistant-prose">
      {blocks.map((block, index) => {
        if (block.type === "heading") {
          if (block.level === 1) {
            return (
              <h2 key={index} className="prose-h1">
                <InlineText text={block.text} />
              </h2>
            );
          }
          if (block.level === 2) {
            return (
              <h3 key={index} className="prose-h2">
                <InlineText text={block.text} />
              </h3>
            );
          }
          return (
            <h4 key={index} className="prose-h3">
              <InlineText text={block.text} />
            </h4>
          );
        }
        if (block.type === "code") {
          return (
            <CodeBlock
              key={index}
              lang={block.lang}
              code={block.code}
              isStreaming={isStreaming}
            />
          );
        }
        if (block.type === "image") {
          return (
            <figure key={index} className="prose-figure">
              <img
                src={block.src}
                alt={block.alt}
                className="prose-image"
                loading="lazy"
              />
              {block.alt ? <figcaption className="prose-caption">{block.alt}</figcaption> : null}
            </figure>
          );
        }
        if (block.type === "blockquote") {
          return (
            <blockquote key={index} className="prose-quote">
              <InlineText text={block.text} />
            </blockquote>
          );
        }
        if (block.type === "list") {
          if (block.ordered) {
            return (
              <ol key={index} className="prose-list">
                {block.items.map((item, idx) => (
                  <li key={idx}>
                    <InlineText text={item} />
                  </li>
                ))}
              </ol>
            );
          }
          return (
            <ul key={index} className="prose-list">
              {block.items.map((item, idx) => (
                <li key={idx}>
                  <InlineText text={item} />
                </li>
              ))}
            </ul>
          );
        }
        return (
          <p key={index}>
            <InlineText text={block.text} />
          </p>
        );
      })}
    </div>
  );
}

function formatDurationSec(sec: number): string {
  const s = Math.max(0, Math.round(sec));
  const m = Math.floor(s / 60);
  const rem = s % 60;
  return `${m}:${String(rem).padStart(2, "0")}`;
}

function formatGenMs(ms: number): string {
  const r = Math.max(1, Math.round(ms));
  return r < 1000 ? `${r} ms` : `${(r / 1000).toFixed(2)} s`;
}

export interface InlineUpscaleProgress {
  readonly percent: number;
  readonly label: string;
}

function InlineImageCard({
  image,
  messageId,
  disabled,
  canUpscale,
  upscaleProgress,
  onUpscale,
  onInscribe,
  onRegenerate,
}: {
  readonly image: GeneratedImagePayload;
  readonly messageId: string;
  readonly disabled: boolean;
  readonly canUpscale?: boolean;
  readonly upscaleProgress?: InlineUpscaleProgress | null;
  readonly onUpscale?: (messageId: string, item: GeneratedImagePayload) => void;
  readonly onInscribe?: (messageId: string, item: GeneratedImagePayload) => void;
  readonly onRegenerate?: (prompt: string) => void;
}) {
  const [copied, setCopied] = useState(false);

  const imgWidth = image.width ?? 512;
  const imgHeight = image.height ?? 512;

  function handleDownload() {
    const link = document.createElement("a");
    link.href = image.objectUrl;
    link.download = `weights-${image.modelId}${image.upscaled ? `-${image.upscaled.scale}x` : ""}-${image.seed}.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  async function handleCopy() {
    if (typeof ClipboardItem === "undefined" || !navigator.clipboard?.write) return;
    try {
      await navigator.clipboard.write([new ClipboardItem({ "image/png": image.blob })]);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  }

  const modelLabel =
    image.modelId === "sd-turbo-4step"
      ? "SD-Turbo · 4 steps"
      : image.vaeQuality === "hd"
        ? "SDXS-512 HD · 1 step"
        : "SDXS-512 · 1 step";

  return (
    <div className="inline-media-card inline-image-card" data-testid="inline-generated-image">
      <div className="inline-image-frame">
        <img
          src={image.objectUrl}
          alt={image.prompt}
          width={imgWidth}
          height={imgHeight}
          className="inline-image-output"
          data-testid="generated-image-output"
        />
        {image.upscaled ? (
          <span className="inline-image-dim-badge" data-testid="image-dimensions-badge">
            {imgWidth}x{imgHeight} · {image.upscaled.scale}x HD
          </span>
        ) : null}
      </div>

      {upscaleProgress ? (
        <div
          className="inline-upscale-progress"
          role="status"
          aria-live="polite"
          data-testid="upscale-progress"
        >
          <div className="inline-progress-head">
            <span className="thinking-orb" aria-hidden="true" />
            <span className="inline-progress-label">{upscaleProgress.label}</span>
            <span className="inline-progress-detail">
              {Math.max(0, Math.min(100, Math.round(upscaleProgress.percent)))}%
            </span>
          </div>
          <div className="load-progress-track">
            <div
              className="load-progress-fill"
              style={{ width: `${Math.max(5, Math.min(100, upscaleProgress.percent))}%` }}
            />
          </div>
        </div>
      ) : null}

      <div className="inline-media-actions">
        {onInscribe ? (
          <button
            type="button"
            className={
              image.inscription
                ? "image-action-btn image-action-btn-inscribed"
                : "image-action-btn image-action-btn-inscribe"
            }
            disabled={disabled || Boolean(upscaleProgress)}
            data-testid="btn-inscribe-profile"
            onClick={() => onInscribe(messageId, image)}
          >
            {image.inscription ? <CheckIcon size={13} /> : <UploadIcon size={13} />}
            <span>{image.inscription ? "Inscribed" : "Inscribe to Profile"}</span>
          </button>
        ) : null}
        {canUpscale && onUpscale && !image.upscaled ? (
          <button
            type="button"
            className="image-action-btn"
            disabled={disabled || Boolean(upscaleProgress)}
            data-testid="btn-upscale-4x"
            title="Upscale 4x offline with Real-ESRGAN"
            onClick={() => onUpscale(messageId, image)}
          >
            <SparkleIcon size={13} />
            <span>
              {upscaleProgress
                ? `4x HD · ${Math.max(0, Math.min(100, Math.round(upscaleProgress.percent)))}%`
                : "4x HD"}
            </span>
          </button>
        ) : null}
        <button
          type="button"
          className="image-action-btn"
          data-testid="btn-download-png"
          onClick={handleDownload}
        >
          <DownloadIcon size={13} />
          <span>Download</span>
        </button>
        <button type="button" className="image-action-btn" onClick={() => void handleCopy()}>
          {copied ? <CheckIcon size={13} /> : <CopyIcon size={13} />}
          <span>{copied ? "Copied" : "Copy"}</span>
        </button>
        {onRegenerate ? (
          <button
            type="button"
            className="image-action-btn"
            disabled={disabled || Boolean(upscaleProgress)}
            onClick={() => onRegenerate(image.prompt)}
          >
            <RefreshIcon size={13} />
            <span>New seed</span>
          </button>
        ) : null}
      </div>
      <div className="msg-assistant-footer">
        <span className="msg-meta" data-testid="image-gen-time">
          {image.upscaled
            ? `${modelLabel} · ${imgWidth}x${imgHeight} · ${image.upscaled.scale}x HD (${formatGenMs(image.upscaled.elapsedMs)}) · ${image.upscaled.backend === "webgpu" ? "WebGPU" : "WASM"}`
            : `${modelLabel} · ${imgWidth}x${imgHeight} · ${formatGenMs(image.elapsedMs)} · ${image.backend === "webgpu" ? "WebGPU" : "WASM"}`}
        </span>
      </div>
    </div>
  );
}

function InlineAudioCard({
  audio,
  messageId,
  disabled,
  onInscribe,
  onVariation,
}: {
  readonly audio: GeneratedAudioPayload;
  readonly messageId: string;
  readonly disabled: boolean;
  readonly onInscribe?: (messageId: string, item: GeneratedAudioPayload) => void;
  readonly onVariation?: (prompt: string) => void;
}) {
  const playerRef = useRef<HTMLAudioElement | null>(null);
  const [playing, setPlaying] = useState(false);
  const [progress, setProgress] = useState(0);

  useEffect(() => {
    return () => {
      if (playerRef.current) {
        playerRef.current.pause();
        playerRef.current = null;
      }
    };
  }, []);

  function togglePlay() {
    if (playing && playerRef.current) {
      playerRef.current.pause();
      setPlaying(false);
      return;
    }
    if (!playerRef.current) {
      const el = new Audio(audio.objectUrl);
      el.ontimeupdate = () => {
        if (el.duration > 0) setProgress(Math.min(1, el.currentTime / el.duration));
      };
      el.onended = () => {
        setPlaying(false);
        setProgress(0);
      };
      playerRef.current = el;
    }
    setPlaying(true);
    void playerRef.current.play().catch(() => setPlaying(false));
  }

  function handleDownload() {
    const link = document.createElement("a");
    link.href = audio.objectUrl;
    link.download = `weights-music-${audio.seed}.wav`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  return (
    <div className="inline-media-card inline-audio-card" data-testid="music-track-card">
      <div className="inline-audio-top">
        <button
          type="button"
          className="music-play-btn"
          aria-label={playing ? "Pause track" : "Play track"}
          onClick={togglePlay}
        >
          {playing ? <PauseIcon size={15} /> : <PlayIcon size={15} />}
        </button>
        <div className="music-waveform inline-audio-wave" aria-hidden="true">
          {audio.peaks.map((peak, idx) => {
            const ratio = idx / Math.max(1, audio.peaks.length);
            const filled = playing && ratio <= progress;
            return (
              <span
                key={idx}
                className="music-wave-bar"
                data-filled={filled ? "true" : "false"}
                style={{ height: `${Math.round(peak * 100)}%` }}
              />
            );
          })}
        </div>
        <span className="inline-audio-dur">{formatDurationSec(audio.durationSec)}</span>
      </div>

      <div className="inline-media-actions">
        {onInscribe ? (
          <button
            type="button"
            className={
              audio.inscription
                ? "image-action-btn image-action-btn-inscribed"
                : "image-action-btn image-action-btn-inscribe"
            }
            disabled={disabled}
            onClick={() => onInscribe(messageId, audio)}
          >
            {audio.inscription ? <CheckIcon size={13} /> : <UploadIcon size={13} />}
            <span>{audio.inscription ? "Inscribed" : "Inscribe to Profile"}</span>
          </button>
        ) : null}
        <button type="button" className="image-action-btn" onClick={handleDownload}>
          <DownloadIcon size={13} />
          <span>Download WAV</span>
        </button>
        {onVariation ? (
          <button
            type="button"
            className="image-action-btn"
            disabled={disabled}
            onClick={() => onVariation(audio.prompt)}
          >
            <RefreshIcon size={13} />
            <span>Variation</span>
          </button>
        ) : null}
      </div>

      <div className="msg-assistant-footer">
        <span className="msg-meta">
          MusicGen Small · {formatDurationSec(audio.durationSec)} · {(audio.elapsedMs / 1000).toFixed(1)}s ·{" "}
          {audio.backend === "webgpu" ? "WebGPU" : "WASM"}
        </span>
      </div>
    </div>
  );
}

export function MessageView({
  message,
  isSpeaking = false,
  isBusy = false,
  canUpscaleImage = false,
  upscaleProgress = null,
  onToggleSpeak,
  onUpscaleImage,
  onInscribeMedia,
  onRegenerateImage,
  onVariationAudio,
}: {
  readonly message: ChatMessage;
  readonly isSpeaking?: boolean;
  readonly isBusy?: boolean;
  readonly canUpscaleImage?: boolean;
  readonly upscaleProgress?: InlineUpscaleProgress | null;
  readonly onToggleSpeak?: (message: ChatMessage) => void;
  readonly onUpscaleImage?: (messageId: string, item: GeneratedImagePayload) => void;
  readonly onInscribeMedia?: (
    messageId: string,
    item: GeneratedImagePayload | GeneratedAudioPayload,
  ) => void;
  readonly onRegenerateImage?: (prompt: string) => void;
  readonly onVariationAudio?: (prompt: string) => void;
}) {
  const [copiedMessage, setCopiedMessage] = useState(false);
  const [localSpeaking, setLocalSpeaking] = useState(false);

  const canSpeak = Boolean(onToggleSpeak) || isSpeechSynthesisSupported();
  const speaking = onToggleSpeak ? isSpeaking : localSpeaking;

  useEffect(() => {
    return () => {
      if (localSpeaking && isSpeechSynthesisSupported()) {
        window.speechSynthesis.cancel();
      }
    };
  }, [localSpeaking]);

  async function handleCopyMessage() {
    try {
      await navigator.clipboard.writeText(message.content);
      setCopiedMessage(true);
      window.setTimeout(() => setCopiedMessage(false), 1500);
    } catch {
      setCopiedMessage(false);
    }
  }

  function handleToggleSpeak() {
    if (onToggleSpeak) {
      onToggleSpeak(message);
      return;
    }
    if (!isSpeechSynthesisSupported()) return;
    if (localSpeaking) {
      window.speechSynthesis.cancel();
      setLocalSpeaking(false);
      return;
    }
    const cleanText = cleanTextForVoice(message.content);
    if (!cleanText) return;
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(cleanText);
    utterance.onend = () => setLocalSpeaking(false);
    utterance.onerror = () => setLocalSpeaking(false);
    setLocalSpeaking(true);
    window.speechSynthesis.speak(utterance);
  }

  if (message.role === "user") {
    return (
      <article className="msg-user-row" data-role="user">
        {message.imageDataUrl ? (
          <div className="msg-user-image-wrap">
            <img
              src={message.imageDataUrl}
              alt={message.imageName || "Attached photo"}
              className="msg-user-image"
            />
          </div>
        ) : message.imageName ? (
          <div className="msg-user-files">
            <span className="msg-file-pill">
              <FileTextIcon size={12} />
              <span>{message.imageName}</span>
            </span>
          </div>
        ) : null}
        {message.attachmentNames && message.attachmentNames.length > 0 ? (
          <div className="msg-user-files">
            {message.attachmentNames.map((name) => (
              <span key={name} className="msg-file-pill">
                <FileTextIcon size={12} />
                <span>{name}</span>
              </span>
            ))}
          </div>
        ) : null}
        <div className="msg-user-bubble">{message.content}</div>
      </article>
    );
  }

  const hasThinking = Boolean(message.thinking && message.thinking.trim().length > 0);
  const hasMedia = Boolean(message.generatedImage || message.generatedAudio || message.mediaProgress);
  const isWaitingForFirstToken =
    Boolean(message.isStreaming) && !message.content.trim() && !hasThinking && !hasMedia;

  const thoughtLabel = message.isThinkingOpen
    ? "Thinking..."
    : message.thinkingTokenCount && message.thinkingTokenCount > 0
      ? `Thought for ${message.thinkingTokenCount} tokens`
      : "Thought";

  return (
    <article className="msg-assistant-row" data-role="assistant">
      <div className="msg-assistant-layout">
        <div className="assistant-avatar" aria-hidden="true">
          <WeightsMarkIcon size={24} />
        </div>
        <div className="msg-assistant-body">
          {hasThinking ? (
            <details className="thought-details" open={Boolean(message.isThinkingOpen)}>
              <summary className="thought-summary">
                {message.isThinkingOpen ? (
                  <span className="thinking-orb" aria-hidden="true" />
                ) : (
                  <ChevronRightIcon size={14} className="thought-chevron" />
                )}
                <span>{thoughtLabel}</span>
              </summary>
              <div className="thought-body">{message.thinking}</div>
            </details>
          ) : null}

          {message.mediaProgress ? (
            <div className="inline-progress-card" role="status" aria-live="polite">
              <div className="inline-progress-head">
                <span className="thinking-orb" aria-hidden="true" />
                <span className="inline-progress-label">{message.mediaProgress.label}</span>
                {message.mediaProgress.detail ? (
                  <span className="inline-progress-detail">{message.mediaProgress.detail}</span>
                ) : null}
              </div>
              <div className="load-progress-track">
                <div
                  className="load-progress-fill"
                  style={{ width: `${Math.max(5, Math.min(100, message.mediaProgress.percent))}%` }}
                />
              </div>
            </div>
          ) : null}

          {message.generatedImage ? (
            <InlineImageCard
              image={message.generatedImage}
              messageId={message.id}
              disabled={isBusy}
              canUpscale={canUpscaleImage}
              upscaleProgress={upscaleProgress}
              onUpscale={onUpscaleImage}
              onInscribe={onInscribeMedia}
              onRegenerate={onRegenerateImage}
            />
          ) : null}

          {message.generatedAudio ? (
            <InlineAudioCard
              audio={message.generatedAudio}
              messageId={message.id}
              disabled={isBusy}
              onInscribe={onInscribeMedia}
              onVariation={onVariationAudio}
            />
          ) : null}

          {isWaitingForFirstToken ? (
            <div className="thinking-indicator" aria-live="polite">
              <span className="thinking-orb" aria-hidden="true" />
              <span>Thinking...</span>
            </div>
          ) : message.content ? (
            <MarkdownContent content={message.content} isStreaming={Boolean(message.isStreaming)} />
          ) : null}

          {!message.isStreaming && message.content ? (
            <div className="msg-assistant-footer">
              <button
                type="button"
                className="msg-icon-btn"
                title="Copy response"
                aria-label="Copy response"
                onClick={() => void handleCopyMessage()}
              >
                {copiedMessage ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
              </button>
              {canSpeak ? (
                <button
                  type="button"
                  className="msg-icon-btn"
                  data-active={speaking ? "true" : "false"}
                  title={speaking ? "Stop reading aloud" : "Read aloud"}
                  aria-label={speaking ? "Stop reading aloud" : "Read aloud"}
                  onClick={handleToggleSpeak}
                >
                  {speaking ? <StopSquareIcon size={11} /> : <VolumeIcon size={14} />}
                </button>
              ) : null}
              {message.tokensPerSecond ? (
                <span className="msg-meta" data-testid="msg-metrics">
                  {message.modelName ? `${message.modelName} · ` : ""}
                  {message.tokensPerSecond.toFixed(1)} tok/s
                </span>
              ) : null}
            </div>
          ) : null}
        </div>
      </div>
    </article>
  );
}

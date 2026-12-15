import { useEffect, useState } from "react";
import {
  parseMarkdownBlocks,
  tokenizeInlineMarkdown,
  type MarkdownBlock,
} from "../markdown.ts";
import type { ChatMessage } from "../types.ts";
import { cleanTextForVoice, isSpeechSynthesisSupported } from "../voice-engine.ts";
import {
  CheckIcon,
  ChevronRightIcon,
  CodeIcon,
  CopyIcon,
  FileTextIcon,
  PlayIcon,
  StopSquareIcon,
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

export function MessageView({
  message,
  isSpeaking = false,
  onToggleSpeak,
}: {
  readonly message: ChatMessage;
  readonly isSpeaking?: boolean;
  readonly onToggleSpeak?: (message: ChatMessage) => void;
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
  const isWaitingForFirstToken =
    Boolean(message.isStreaming) && !message.content.trim() && !hasThinking;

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

import { useState } from "react";
import { extractHtmlFences } from "../eliza.ts";
import type { ChatMessage } from "../types.ts";

interface MessageViewProps {
  readonly message: ChatMessage;
}

export function MessageView({ message }: MessageViewProps) {
  const htmlBlocks = message.role === "assistant" ? extractHtmlFences(message.content) : [];
  const [openIndex, setOpenIndex] = useState<number | null>(null);

  const label =
    message.role === "user"
      ? "You"
      : message.characterName
        ? `${message.characterName} (ElizaOS)`
        : message.modelName || "Assistant";

  return (
    <article className={`msg ${message.role === "user" ? "msg-user" : "msg-assistant"}`}>
      <div className="msg-header">
        <span className="msg-role">{label}</span>
        {message.tokensPerSecond ? (
          <span className="runtime-metrics">
            {message.tokenCount ?? 0} tok | {message.tokensPerSecond.toFixed(1)} tok/s
          </span>
        ) : null}
      </div>
      <p className="msg-body">{message.content}</p>
      {htmlBlocks.length > 0 ? (
        <div className="model-actions">
          {htmlBlocks.map((_, index) => {
            const isOpen = openIndex === index;
            return (
              <button
                key={index}
                type="button"
                className="btn btn-small"
                onClick={() => setOpenIndex(isOpen ? null : index)}
              >
                {isOpen ? "Hide Preview" : `Run Preview${htmlBlocks.length > 1 ? ` #${index + 1}` : ""}`}
              </button>
            );
          })}
        </div>
      ) : null}
      {openIndex !== null && htmlBlocks[openIndex] ? (
        <div className="preview-box">
          <div className="preview-bar">
            <span>Sandboxed Preview (sandbox="allow-scripts", origin isolated)</span>
            <button
              type="button"
              className="btn btn-small"
              onClick={() => setOpenIndex(null)}
            >
              Close
            </button>
          </div>
          <iframe
            className="preview-frame"
            title={`HTML preview ${openIndex + 1}`}
            sandbox="allow-scripts"
            srcDoc={htmlBlocks[openIndex]}
          />
        </div>
      ) : null}
    </article>
  );
}

import { useState } from "react";
import { buildElizaPluginSnippet } from "../snippets.ts";
import type { ModelEntry } from "../types.ts";

interface ElizaModalProps {
  readonly model: ModelEntry;
  readonly gateway: string;
  readonly onClose: () => void;
}

export function ElizaModal({ model, gateway, onClose }: ElizaModalProps) {
  const [copied, setCopied] = useState(false);
  const snippet = buildElizaPluginSnippet(model, gateway);

  async function handleCopy() {
    try {
      await navigator.clipboard.writeText(snippet);
      setCopied(true);
      setTimeout(() => setCopied(false), 1800);
    } catch {
      setCopied(false);
    }
  }

  return (
    <div
      className="modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label="Use in ElizaOS"
      onClick={(event) => {
        if (event.target === event.currentTarget) onClose();
      }}
    >
      <div className="modal-card">
        <div className="modal-head">
          <strong>Use {model.displayName} in ElizaOS</strong>
          <button type="button" className="btn btn-small" onClick={onClose}>
            Close
          </button>
        </div>
        <div className="modal-body">
          <p className="model-summary">
            Install <code>@weights-sol/plugin-solana-weights</code> in your ElizaOS agent. The
            plugin downloads <code>{model.name}</code> directly from the Solana IQ gateway, verifies
            the exact SHA-256 digest before execution, and registers <code>TEXT_SMALL</code> and{" "}
            <code>TEXT_LARGE</code> with zero Hugging Face dependency.
          </p>
          <pre className="code-block">
            <code>{snippet}</code>
          </pre>
          <div className="model-actions">
            <button type="button" className="btn btn-primary" onClick={handleCopy}>
              {copied ? "Copied Snippet" : "Copy ElizaOS Snippet"}
            </button>
            <button type="button" className="btn" onClick={onClose}>
              Done
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

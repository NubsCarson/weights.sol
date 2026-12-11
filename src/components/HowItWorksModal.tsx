import { useEffect } from "react";
import { FOREVER_MAGNET_URL, IQLABS_URL } from "../config.ts";
import { CloseIcon } from "./Icons.tsx";

interface HowItWorksModalProps {
  readonly open: boolean;
  readonly onClose: () => void;
}

export function HowItWorksModal({ open, onClose }: HowItWorksModalProps) {
  useEffect(() => {
    if (!open) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        onClose();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal-card modal-guide"
        role="dialog"
        aria-modal="true"
        aria-labelledby="how-it-works-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h2 id="how-it-works-title" className="modal-title">
            How weights.sol works
          </h2>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close guide"
            onClick={onClose}
          >
            <CloseIcon size={18} />
          </button>
        </div>

        <div className="modal-body scroller">
          <p className="modal-copy muted">
            Chat with open-source AI models right inside your browser. No account, no subscription,
            and no AI company server reading your messages.
          </p>

          <ol className="guide-steps">
            <li className="guide-step">
              <span className="guide-step-num">1</span>
              <div className="guide-step-copy">
                <strong>Saved permanently on Solana</strong>
                <span>
                  Both this website and the AI model files are stored on-chain via{" "}
                  <a href={IQLABS_URL} target="_blank" rel="noopener noreferrer" className="prose-link">
                    IQLabs
                  </a>{" "}
                  and indexed on{" "}
                  <a
                    href={FOREVER_MAGNET_URL}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="prose-link"
                  >
                    Forever Magnet
                  </a>
                  , so nobody can take them down or put them behind an ID wall.
                </span>
              </div>
            </li>

            <li className="guide-step">
              <span className="guide-step-num">2</span>
              <div className="guide-step-copy">
                <strong>Runs directly on your device</strong>
                <span>
                  Pick a model in the top-left menu. Your browser downloads it once, verifies it,
                  and runs it locally on your own hardware. Everything you type or say stays private
                  on your machine.
                </span>
              </div>
            </li>

            <li className="guide-step">
              <span className="guide-step-num">3</span>
              <div className="guide-step-copy">
                <strong>Chat, speak, or pull offline</strong>
                <span>
                  Type normally, attach text or code files, or tap the waveform button for local
                  Voice Mode. Want native GPU speed? Open the model menu and click{" "}
                  <strong>Copy CLI</strong> to run the exact same file offline in{" "}
                  <code>llama.cpp</code>.
                </span>
              </div>
            </li>
          </ol>

          <div className="guide-tip-box">
            <div>
              <strong>Phones:</strong> Use <strong>LFM2 350M</strong> for fast, smooth mobile chat.
            </div>
            <div>
              <strong>Laptops &amp; desktops:</strong> Use <strong>LFM2.5 1.2B</strong> for fast
              everyday chat or <strong>Qwen3.5 2B</strong> with <strong>Thinking</strong> turned on.
            </div>
          </div>
        </div>

        <div className="modal-footer modal-footer-between">
          <div className="guide-links">
            <a
              href={FOREVER_MAGNET_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="prose-link"
            >
              Forever Magnet
            </a>
            <span aria-hidden="true">·</span>
            <a href={IQLABS_URL} target="_blank" rel="noopener noreferrer" className="prose-link">
              IQLabs
            </a>
          </div>
          <button type="button" className="primary-btn" onClick={onClose}>
            Got it
          </button>
        </div>
      </div>
    </div>
  );
}

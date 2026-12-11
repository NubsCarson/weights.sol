import { useEffect } from "react";
import {
  FOREVER_MAGNET_URL,
  GITHUB_SOURCE_URL,
  IQLABS_URL,
  ONCHAIN_SOURCE_URL,
} from "../config.ts";
import {
  ArrowUpRightIcon,
  CloseIcon,
  CodeIcon,
  CompassIcon,
  SparkleIcon,
  TerminalIcon,
  WeightsMarkIcon,
} from "./Icons.tsx";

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
        <button
          type="button"
          className="icon-btn guide-close-btn"
          aria-label="Close"
          onClick={onClose}
        >
          <CloseIcon size={18} />
        </button>

        <div className="guide-hero">
          <div className="guide-mark" aria-hidden="true">
            <WeightsMarkIcon size={34} />
          </div>
          <h2 id="how-it-works-title" className="guide-title">
            How weights.sol works
          </h2>
          <p className="guide-subtitle">
            On-chain open weights, running locally in your browser.
          </p>
        </div>

        <ul className="guide-list">
          <li className="guide-row">
            <span className="guide-icon" aria-hidden="true">
              <CompassIcon size={17} />
            </span>
            <div className="guide-row-text">
              <strong>Permanent on Solana</strong>
              <span>
                Models are stored via{" "}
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
                . No takedowns or accounts.
              </span>
            </div>
          </li>

          <li className="guide-row">
            <span className="guide-icon" aria-hidden="true">
              <SparkleIcon size={17} />
            </span>
            <div className="guide-row-text">
              <strong>Private local inference</strong>
              <span>
                Your browser downloads the model once and runs every chat and voice turn on your own
                device.
              </span>
            </div>
          </li>

          <li className="guide-row">
            <span className="guide-icon" aria-hidden="true">
              <TerminalIcon size={17} />
            </span>
            <div className="guide-row-text">
              <strong>Phones, desktops &amp; CLI</strong>
              <span>
                Pick <strong>LFM2 350M</strong> on phones, <strong>LFM2.5 1.2B</strong> or{" "}
                <strong>Qwen3.5 2B</strong> on laptops, or copy the CLI command for{" "}
                <code>llama.cpp</code>.
              </span>
            </div>
          </li>

          <li className="guide-row">
            <span className="guide-icon" aria-hidden="true">
              <CodeIcon size={17} />
            </span>
            <div className="guide-row-text">
              <strong>Source code on-chain</strong>
              <span>
                Even this site&apos;s source code is stored permanently on Solana via IQLabs (
                <code>iq-git</code> repo <code>weights.sol.site</code>).
              </span>
            </div>
          </li>
        </ul>

        <div className="guide-source-section" aria-label="View source code">
          <span className="guide-source-label">View source</span>
          <div className="guide-source-links">
            <a
              href={ONCHAIN_SOURCE_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="guide-source-link"
              data-testid="source-link-onchain"
            >
              <span>On-chain (IQLabs)</span>
              <ArrowUpRightIcon size={13} />
            </a>
            <a
              href={GITHUB_SOURCE_URL}
              target="_blank"
              rel="noopener noreferrer"
              className="guide-source-link"
              data-testid="source-link-github"
            >
              <span>GitHub</span>
              <ArrowUpRightIcon size={13} />
            </a>
          </div>
        </div>

        <div className="guide-actions">
          <button type="button" className="primary-btn guide-cta" onClick={onClose}>
            Got it
          </button>
        </div>
      </div>
    </div>
  );
}

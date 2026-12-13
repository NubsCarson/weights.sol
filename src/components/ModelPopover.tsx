import { useEffect, useRef, useState } from "react";
import {
  formatBytes,
  getDeviceCompatibility,
  getForeverMagnetLink,
  getModelShortName,
  isValidSignature,
} from "../forever-magnet.ts";
import { buildCurlLlamaSnippet } from "../snippets.ts";
import type { ModelEntry } from "../types.ts";
import {
  ArrowUpRightIcon,
  CheckIcon,
  RefreshIcon,
  TerminalIcon,
} from "./Icons.tsx";

export function ModelPopover({
  open,
  onClose,
  verifiedModels,
  communityModels,
  directModel,
  selectedModelId,
  loadedModelId,
  loadingModelId,
  loadProgressPct,
  gateway,
  boardStatus,
  syncingBoard,
  onSyncBoard,
  onSelectAndLoad,
  onSelectDirectSig,
}: {
  readonly open: boolean;
  readonly onClose: () => void;
  readonly verifiedModels: readonly ModelEntry[];
  readonly communityModels: readonly ModelEntry[];
  readonly directModel: ModelEntry | null;
  readonly selectedModelId: string;
  readonly loadedModelId: string | null;
  readonly loadingModelId: string | null;
  readonly loadProgressPct: number;
  readonly gateway: string;
  readonly boardStatus: string;
  readonly syncingBoard: boolean;
  readonly onSyncBoard: () => void;
  readonly onSelectAndLoad: (model: ModelEntry) => void;
  readonly onSelectDirectSig: (signature: string) => void;
}) {
  const panelRef = useRef<HTMLDivElement | null>(null);
  const [tab, setTab] = useState<"verified" | "community">("verified");
  const [sigInput, setSigInput] = useState("");
  const [sigError, setSigError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  useEffect(() => {
    if (!open) return;

    function updatePopoverTop() {
      const panel = panelRef.current;
      const trigger = document.querySelector("[data-model-picker-trigger='true']");
      if (!panel || !trigger) return;
      const rect = trigger.getBoundingClientRect();
      panel.style.setProperty("--popover-top", `${Math.max(56, Math.round(rect.bottom + 6))}px`);
    }

    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        onClose();
      }
    }

    function handlePointerDown(event: MouseEvent) {
      const target = event.target as HTMLElement | null;
      if (!target) return;
      if (panelRef.current?.contains(target)) return;
      if (target.closest("[data-model-picker-trigger='true']")) return;
      onClose();
    }

    updatePopoverTop();
    window.addEventListener("resize", updatePopoverTop);
    document.addEventListener("keydown", handleKeyDown);
    document.addEventListener("mousedown", handlePointerDown);
    return () => {
      window.removeEventListener("resize", updatePopoverTop);
      document.removeEventListener("keydown", handleKeyDown);
      document.removeEventListener("mousedown", handlePointerDown);
    };
  }, [open, onClose]);

  if (!open) return null;

  const visibleModels =
    tab === "verified"
      ? directModel
        ? [directModel, ...verifiedModels.filter((m) => m.id !== directModel.id)]
        : verifiedModels
      : communityModels;

  async function handleCopyCurl(model: ModelEntry) {
    try {
      await navigator.clipboard.writeText(buildCurlLlamaSnippet(model, gateway));
      setCopiedId(model.id);
      window.setTimeout(() => {
        setCopiedId((prev) => (prev === model.id ? null : prev));
      }, 1600);
    } catch {
      setCopiedId(null);
    }
  }

  function handleSigSubmit(event: React.FormEvent) {
    event.preventDefault();
    const trimmed = sigInput.trim();
    if (!isValidSignature(trimmed)) {
      setSigError("Enter a valid Solana signature (64 to 96 base58 characters).");
      return;
    }
    setSigError(null);
    onSelectDirectSig(trimmed);
    setSigInput("");
    setTab("verified");
  }

  return (
    <div
      ref={panelRef}
      className="model-popover scroller"
      role="dialog"
      aria-label="Choose model"
      data-testid="model-popover"
    >
      <div className="model-popover-head">
        <div className="segmented-control" role="tablist" aria-label="Model source">
          <button
            type="button"
            role="tab"
            className="seg-btn"
            aria-selected={tab === "verified"}
            data-active={tab === "verified" ? "true" : "false"}
            onClick={() => setTab("verified")}
          >
            Models ({verifiedModels.length})
          </button>
          <button
            type="button"
            role="tab"
            className="seg-btn"
            aria-selected={tab === "community"}
            data-active={tab === "community" ? "true" : "false"}
            onClick={() => setTab("community")}
          >
            Community ({communityModels.length})
          </button>
        </div>

        <button
          type="button"
          className="icon-btn icon-btn-sm"
          title="Sync Forever Magnet board"
          aria-label="Sync Forever Magnet board"
          disabled={syncingBoard}
          onClick={onSyncBoard}
        >
          <RefreshIcon size={14} className={syncingBoard ? "spin" : ""} />
        </button>
      </div>

      <div className="model-popover-list scroller">
        {visibleModels.length === 0 ? (
          <div className="model-popover-empty">
            <p>No community .gguf models found on the board yet.</p>
            <p className="model-popover-note">{boardStatus}</p>
          </div>
        ) : (
          visibleModels.map((model) => {
            const compat = getDeviceCompatibility(model.bytes);
            const isLoaded = loadedModelId === model.id;
            const isLoading = loadingModelId === model.id;
            const isSelected = selectedModelId === model.id;
            const deviceLabel = compat === "phone-desktop" ? "Phone + Desktop" : "Desktop";

            return (
              <div
                key={model.id}
                className="model-row"
                data-selected={isSelected ? "true" : "false"}
                data-model-id={model.id}
              >
                <button
                  type="button"
                  className="model-row-main"
                  disabled={Boolean(loadingModelId) && !isLoading}
                  onClick={() => {
                    onSelectAndLoad(model);
                    onClose();
                  }}
                >
                  <div className="model-row-top">
                    <div className="model-row-heading">
                      <span className="model-row-title">{getModelShortName(model)}</span>
                      <span className="model-row-size">
                        {model.bytes > 0 ? formatBytes(model.bytes) : "GGUF"}
                      </span>
                      <span className="model-badge">{deviceLabel}</span>
                    </div>
                    <div className="model-row-right">
                      {isLoading ? (
                        <span className="model-status">Loading {loadProgressPct}%</span>
                      ) : isLoaded ? (
                        <span className="model-status model-status-ready">
                          <CheckIcon size={13} />
                          <span>Loaded</span>
                        </span>
                      ) : null}
                    </div>
                  </div>
                  {model.summary ? <p className="model-row-desc">{model.summary}</p> : null}
                </button>

                <div className="model-row-tools">
                  <a
                    className="model-tool-btn"
                    href={getForeverMagnetLink(model)}
                    target="_blank"
                    rel="noopener noreferrer"
                    title="Open on Forever Magnet"
                  >
                    <span>Forever Magnet</span>
                    <ArrowUpRightIcon size={11} />
                  </a>
                  <button
                    type="button"
                    className="model-tool-btn"
                    title="Copy curl and llama.cpp command"
                    onClick={(event) => {
                      event.stopPropagation();
                      void handleCopyCurl(model);
                    }}
                  >
                    {copiedId === model.id ? (
                      <>
                        <CheckIcon size={11} />
                        <span>Copied</span>
                      </>
                    ) : (
                      <>
                        <TerminalIcon size={11} />
                        <span>Copy curl</span>
                      </>
                    )}
                  </button>
                </div>
              </div>
            );
          })
        )}
      </div>

      {tab === "community" ? (
        <div className="model-popover-footer">
          <form className="popover-sig-form" onSubmit={handleSigSubmit}>
            <input
              type="text"
              className="popover-sig-input"
              value={sigInput}
              onChange={(event) => setSigInput(event.target.value)}
              placeholder="Paste ?sig= Solana signature..."
              aria-label="Paste Solana signature"
            />
            <button type="submit" className="popover-sig-btn">
              Open
            </button>
          </form>
          {sigError ? <p className="popover-error">{sigError}</p> : null}
        </div>
      ) : null}
    </div>
  );
}

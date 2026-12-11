import { useState } from "react";
import {
  formatBytes,
  getDeviceCompatibility,
  getForeverMagnetLink,
  isValidSignature,
} from "../forever-magnet.ts";
import { buildCurlLlamaSnippet } from "../snippets.ts";
import type { ModelEntry } from "../types.ts";

interface ModelCatalogProps {
  readonly verifiedModels: readonly ModelEntry[];
  readonly communityModels: readonly ModelEntry[];
  readonly directModel: ModelEntry | null;
  readonly activeModelId: string | null;
  readonly loadingModelId: string | null;
  readonly strictSha256: boolean;
  readonly onToggleStrictSha256: (next: boolean) => void;
  readonly gateway: string;
  readonly boardStatus: string;
  readonly onLoadModel: (model: ModelEntry) => void;
  readonly onOpenElizaModal: (model: ModelEntry) => void;
  readonly onSelectDirectSig: (signature: string) => void;
}

export function ModelCatalog({
  verifiedModels,
  communityModels,
  directModel,
  activeModelId,
  loadingModelId,
  strictSha256,
  onToggleStrictSha256,
  gateway,
  boardStatus,
  onLoadModel,
  onOpenElizaModal,
  onSelectDirectSig,
}: ModelCatalogProps) {
  const [tab, setTab] = useState<"verified" | "community">("verified");
  const [sigInput, setSigInput] = useState("");
  const [sigError, setSigError] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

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
      setTimeout(() => setCopiedId((prev) => (prev === model.id ? null : prev)), 1800);
    } catch {
      setCopiedId(null);
    }
  }

  function handleSigSubmit(event: React.FormEvent) {
    event.preventDefault();
    const trimmed = sigInput.trim();
    if (!isValidSignature(trimmed)) {
      setSigError("Enter a valid base58 Solana transaction signature (64 to 96 characters).");
      return;
    }
    setSigError(null);
    onSelectDirectSig(trimmed);
    setSigInput("");
    setTab("verified");
  }

  return (
    <section className="panel" aria-label="On-chain GGUF model catalog">
      <div className="panel-header">
        <h2 className="panel-title">Model Archives (.gguf)</h2>
        <span className="runtime-metrics">
          {verifiedModels.length} verified | {communityModels.length} community
        </span>
      </div>

      <div className="tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={tab === "verified"}
          className={`tab-btn ${tab === "verified" ? "active" : ""}`}
          onClick={() => setTab("verified")}
        >
          Verified / Featured ({verifiedModels.length})
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={tab === "community"}
          className={`tab-btn ${tab === "community" ? "active" : ""}`}
          onClick={() => setTab("community")}
        >
          Community On-Chain ({communityModels.length})
        </button>
      </div>

      <div className="catalog-toolbar">
        <label className="check-row">
          <input
            type="checkbox"
            checked={strictSha256}
            onChange={(event) => onToggleStrictSha256(event.target.checked)}
          />
          <span>Strict SHA-256 verification before WASM load (slower first load, fail-closed)</span>
        </label>
        <form className="sig-form" onSubmit={handleSigSubmit}>
          <input
            type="text"
            value={sigInput}
            onChange={(event) => setSigInput(event.target.value)}
            placeholder="Paste Forever Magnet / IQ srcSig (?sig=...)..."
            aria-label="Solana transaction signature"
          />
          <button type="submit" className="btn btn-small">
            Open Sig
          </button>
        </form>
        {sigError ? <p className="oom-warning">{sigError}</p> : null}
      </div>

      <p className="board-note">{boardStatus}</p>

      <div className="model-list">
        {visibleModels.length === 0 ? (
          <div className="empty-state">
            No permissionless community <code>.gguf</code> manifests are indexed on the Forever
            Magnet board yet. Publish any <code>.gguf</code> archive on Forever Magnet and click{" "}
            <strong>Sync Board</strong> to see it appear here automatically. Community models never
            auto-load without an explicit click.
          </div>
        ) : (
          visibleModels.map((model) => {
            const compat = getDeviceCompatibility(model.bytes);
            const isLoaded = activeModelId === model.id;
            const isLoading = loadingModelId === model.id;
            const isDesktopOnly = model.bytes > 0 && compat === "desktop-recommended";
            return (
              <article
                key={model.id}
                className={`model-card ${isLoaded ? "active" : ""}`}
                data-model-id={model.id}
              >
                <div className="model-top">
                  <div>
                    <h3 className="model-name">{model.displayName}</h3>
                    <div className="model-file">{model.name}</div>
                  </div>
                  <span className="tag">{model.quantization}</span>
                </div>

                {model.summary ? <p className="model-summary">{model.summary}</p> : null}

                <div className="meta-grid">
                  <span className="tag">
                    {model.bytes > 0
                      ? `${formatBytes(model.bytes)} (${model.bytes.toLocaleString()} B)`
                      : "Size probed on load"}
                  </span>
                  {model.verified ? (
                    <span className="tag tag-ok">Verified SHA-256</span>
                  ) : (
                    <span className="tag tag-amber">Community / Unverified</span>
                  )}
                  {compat === "phone-desktop" ? (
                    <span className="tag tag-cobalt">Phone + Desktop</span>
                  ) : (
                    <span className="tag tag-amber">Desktop Recommended</span>
                  )}
                </div>

                {isDesktopOnly ? (
                  <p className="oom-warning">
                    Mobile Safari OOM guardrail: this file is over 350 MiB and may exceed iOS
                    Safari WebAssembly memory limits. Prefer a desktop browser or pick a model under
                    350 MiB on mobile.
                  </p>
                ) : null}

                {model.sha256 ? (
                  <div className="hash-line">
                    sha256: {model.sha256.slice(0, 24)}...{model.sha256.slice(-12)}
                  </div>
                ) : null}

                <div className="model-actions">
                  <button
                    type="button"
                    className={`btn btn-small ${isLoaded ? "" : "btn-primary"}`}
                    disabled={Boolean(loadingModelId)}
                    onClick={() => onLoadModel(model)}
                  >
                    {isLoading ? "Loading..." : isLoaded ? "Reload Model" : "Load Model"}
                  </button>
                  <a
                    className="btn-link"
                    href={getForeverMagnetLink(model)}
                    target="_blank"
                    rel="noreferrer"
                  >
                    View Torrent on Forever Magnet
                  </a>
                  <button
                    type="button"
                    className="btn btn-small"
                    onClick={() => handleCopyCurl(model)}
                  >
                    {copiedId === model.id ? "Copied CLI" : "Copy curl / llama.cpp"}
                  </button>
                  <button
                    type="button"
                    className="btn btn-small"
                    onClick={() => onOpenElizaModal(model)}
                  >
                    Use in ElizaOS
                  </button>
                </div>
              </article>
            );
          })
        )}
      </div>
    </section>
  );
}

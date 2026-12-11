import { useEffect, useState } from "react";
import {
  DEFAULT_SETTINGS,
  normalizeSettings,
  type AppSettings,
  type ContextSizeOption,
} from "../settings.ts";
import { CloseIcon } from "./Icons.tsx";

interface SettingsModalProps {
  readonly open: boolean;
  readonly settings: AppSettings;
  readonly onClose: () => void;
  readonly onSave: (next: AppSettings) => void;
}

const CONTEXT_OPTIONS: readonly ContextSizeOption[] = [1024, 2048, 4096];
const MAX_TOKEN_OPTIONS: readonly number[] = [256, 512, 768, 1024];

export function SettingsModal({
  open,
  settings,
  onClose,
  onSave,
}: SettingsModalProps) {
  const [tab, setTab] = useState<"general" | "network">("general");
  const [primaryGateway, setPrimaryGateway] = useState(settings.primaryGateway);
  const [fallbackGateway, setFallbackGateway] = useState(settings.fallbackGateway);
  const [solanaRpcUrl, setSolanaRpcUrl] = useState(settings.solanaRpcUrl);
  const [strictSha256, setStrictSha256] = useState(settings.strictSha256);
  const [temperature, setTemperature] = useState(settings.temperature);
  const [contextSize, setContextSize] = useState<ContextSizeOption>(settings.contextSize);
  const [maxTokens, setMaxTokens] = useState(settings.maxTokens);

  useEffect(() => {
    if (!open) return;
    setTab("general");
    setPrimaryGateway(settings.primaryGateway);
    setFallbackGateway(settings.fallbackGateway);
    setSolanaRpcUrl(settings.solanaRpcUrl);
    setStrictSha256(settings.strictSha256);
    setTemperature(settings.temperature);
    setContextSize(settings.contextSize);
    setMaxTokens(settings.maxTokens);
  }, [open, settings]);

  useEffect(() => {
    if (!open) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") onClose();
    }
    document.addEventListener("keydown", onKeyDown);
    return () => document.removeEventListener("keydown", onKeyDown);
  }, [open, onClose]);

  if (!open) return null;

  function handleSave(event: React.FormEvent) {
    event.preventDefault();
    const normalized = normalizeSettings({
      primaryGateway,
      fallbackGateway,
      solanaRpcUrl,
      strictSha256,
      temperature,
      contextSize,
      maxTokens,
    });
    onSave(normalized);
    onClose();
  }

  function handleReset() {
    setPrimaryGateway(DEFAULT_SETTINGS.primaryGateway);
    setFallbackGateway(DEFAULT_SETTINGS.fallbackGateway);
    setSolanaRpcUrl(DEFAULT_SETTINGS.solanaRpcUrl);
    setStrictSha256(DEFAULT_SETTINGS.strictSha256);
    setTemperature(DEFAULT_SETTINGS.temperature);
    setContextSize(DEFAULT_SETTINGS.contextSize);
    setMaxTokens(DEFAULT_SETTINGS.maxTokens);
  }

  return (
    <div className="modal-backdrop" role="presentation" onClick={onClose}>
      <div
        className="modal-card modal-settings-clean"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        onClick={(event) => event.stopPropagation()}
      >
        <button
          type="button"
          className="icon-btn guide-close-btn"
          aria-label="Close settings"
          onClick={onClose}
        >
          <CloseIcon size={18} />
        </button>

        <div className="settings-clean-head">
          <h2 id="settings-modal-title" className="guide-title">
            Settings
          </h2>
          <div className="segmented-control" role="tablist" aria-label="Settings sections">
            <button
              type="button"
              role="tab"
              aria-selected={tab === "general"}
              className="seg-btn"
              data-active={tab === "general" ? "true" : "false"}
              onClick={() => setTab("general")}
            >
              General
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={tab === "network"}
              className="seg-btn"
              data-active={tab === "network" ? "true" : "false"}
              onClick={() => setTab("network")}
            >
              Network
            </button>
          </div>
        </div>

        <form className="settings-clean-form" onSubmit={handleSave}>
          {tab === "general" ? (
            <div className="settings-clean-body">
              <div className="setting-field">
                <div className="setting-range-head">
                  <label htmlFor="setting-temperature" className="setting-label">
                    Temperature
                  </label>
                  <span className="setting-value">{temperature.toFixed(2)}</span>
                </div>
                <input
                  id="setting-temperature"
                  type="range"
                  className="setting-range"
                  min={0}
                  max={1.5}
                  step={0.05}
                  value={temperature}
                  onChange={(event) => setTemperature(Number(event.target.value))}
                />
              </div>

              <div className="setting-row-inline">
                <div className="setting-info">
                  <span className="setting-label">Context window</span>
                  <span className="setting-desc">Applied on model load</span>
                </div>
                <div className="segmented-control" role="group" aria-label="Context size">
                  {CONTEXT_OPTIONS.map((ctx) => (
                    <button
                      key={ctx}
                      type="button"
                      className="seg-btn"
                      data-active={contextSize === ctx ? "true" : "false"}
                      aria-pressed={contextSize === ctx}
                      onClick={() => setContextSize(ctx)}
                    >
                      {ctx}
                    </button>
                  ))}
                </div>
              </div>

              <div className="setting-row-inline">
                <div className="setting-info">
                  <span className="setting-label">Max reply tokens</span>
                  <span className="setting-desc">Output cap per turn</span>
                </div>
                <div className="segmented-control" role="group" aria-label="Max tokens">
                  {MAX_TOKEN_OPTIONS.map((tok) => (
                    <button
                      key={tok}
                      type="button"
                      className="seg-btn"
                      data-active={maxTokens === tok ? "true" : "false"}
                      aria-pressed={maxTokens === tok}
                      onClick={() => setMaxTokens(tok)}
                    >
                      {tok}
                    </button>
                  ))}
                </div>
              </div>

              <div className="setting-row-inline">
                <div className="setting-info">
                  <label htmlFor="setting-strict-sha256" className="setting-label">
                    Verify SHA-256 before loading
                  </label>
                  <span className="setting-desc">Full hash check before model boot</span>
                </div>
                <button
                  id="setting-strict-sha256"
                  type="button"
                  role="switch"
                  aria-checked={strictSha256}
                  className="toggle-switch"
                  data-checked={strictSha256 ? "true" : "false"}
                  onClick={() => setStrictSha256((prev) => !prev)}
                >
                  <span className="toggle-thumb" />
                </button>
              </div>
            </div>
          ) : (
            <div className="settings-clean-body">
              <div className="setting-field">
                <label htmlFor="setting-primary-gateway" className="setting-label">
                  Primary gateway
                </label>
                <input
                  id="setting-primary-gateway"
                  type="url"
                  className="modal-input"
                  value={primaryGateway}
                  onChange={(event) => setPrimaryGateway(event.target.value)}
                  placeholder={DEFAULT_SETTINGS.primaryGateway}
                />
              </div>

              <div className="setting-field">
                <label htmlFor="setting-fallback-gateway" className="setting-label">
                  Fallback gateway
                </label>
                <input
                  id="setting-fallback-gateway"
                  type="url"
                  className="modal-input"
                  value={fallbackGateway}
                  onChange={(event) => setFallbackGateway(event.target.value)}
                  placeholder={DEFAULT_SETTINGS.fallbackGateway}
                />
              </div>

              <div className="setting-field">
                <label htmlFor="setting-solana-rpc" className="setting-label">
                  Solana RPC
                </label>
                <input
                  id="setting-solana-rpc"
                  type="url"
                  className="modal-input"
                  value={solanaRpcUrl}
                  onChange={(event) => setSolanaRpcUrl(event.target.value)}
                  placeholder={DEFAULT_SETTINGS.solanaRpcUrl}
                />
              </div>
            </div>
          )}

          <div className="settings-clean-footer">
            <button type="button" className="ghost-reset-btn" onClick={handleReset}>
              Reset defaults
            </button>
            <button type="submit" className="primary-btn">
              Save
            </button>
          </div>
        </form>
      </div>
    </div>
  );
}

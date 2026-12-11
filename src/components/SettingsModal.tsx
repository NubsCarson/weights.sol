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
  const [primaryGateway, setPrimaryGateway] = useState(settings.primaryGateway);
  const [fallbackGateway, setFallbackGateway] = useState(settings.fallbackGateway);
  const [solanaRpcUrl, setSolanaRpcUrl] = useState(settings.solanaRpcUrl);
  const [strictSha256, setStrictSha256] = useState(settings.strictSha256);
  const [temperature, setTemperature] = useState(settings.temperature);
  const [contextSize, setContextSize] = useState<ContextSizeOption>(settings.contextSize);
  const [maxTokens, setMaxTokens] = useState(settings.maxTokens);

  useEffect(() => {
    if (!open) return;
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
        className="modal-card modal-settings"
        role="dialog"
        aria-modal="true"
        aria-labelledby="settings-modal-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h2 id="settings-modal-title" className="modal-title">
            Settings
          </h2>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close settings"
            onClick={onClose}
          >
            <CloseIcon size={18} />
          </button>
        </div>

        <form onSubmit={handleSave}>
          <div className="modal-body scroller">
            <div className="setting-section-title">Network</div>

            <div className="setting-field">
              <label htmlFor="setting-primary-gateway" className="setting-label">
                Primary IQ Gateway URL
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
                Fallback IQ Gateway URL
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
                Solana RPC URL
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

            <div className="setting-row-inline">
              <div className="setting-info">
                <label htmlFor="setting-strict-sha256" className="setting-label">
                  Strict SHA-256 verification
                </label>
                <span className="setting-desc">
                  Verify full file checksum before loading weights into memory
                </span>
              </div>
              <input
                id="setting-strict-sha256"
                type="checkbox"
                checked={strictSha256}
                onChange={(event) => setStrictSha256(event.target.checked)}
              />
            </div>

            <div className="setting-divider" />
            <div className="setting-section-title">Generation</div>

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
                <span className="setting-label">Context size</span>
                <span className="setting-desc">Applied when loading a model</span>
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
                <span className="setting-label">Max response tokens</span>
                <span className="setting-desc">Maximum length per reply</span>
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
          </div>

          <div className="modal-footer modal-footer-between">
            <button type="button" className="secondary-btn" onClick={handleReset}>
              Reset to defaults
            </button>
            <div className="modal-footer-right">
              <button type="button" className="secondary-btn" onClick={onClose}>
                Cancel
              </button>
              <button type="submit" className="primary-btn">
                Save
              </button>
            </div>
          </div>
        </form>
      </div>
    </div>
  );
}

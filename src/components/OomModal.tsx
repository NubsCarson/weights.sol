import { formatBytes, getModelShortName } from "../forever-magnet.ts";
import type { ModelEntry } from "../types.ts";
import { CloseIcon } from "./Icons.tsx";
import { useEscapeKey } from "./useEscapeKey.ts";

export function OomModal({
  model,
  onCancel,
  onConfirm,
}: {
  readonly model: ModelEntry | null;
  readonly onCancel: () => void;
  readonly onConfirm: (model: ModelEntry) => void;
}) {
  useEscapeKey(Boolean(model), onCancel);
  if (!model) return null;

  return (
    <div className="modal-backdrop" role="presentation" onClick={onCancel}>
      <div
        className="modal-card"
        role="dialog"
        aria-modal="true"
        aria-labelledby="oom-modal-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h2 id="oom-modal-title" className="modal-title">
            Large model on mobile
          </h2>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close warning"
            onClick={onCancel}
          >
            <CloseIcon size={18} />
          </button>
        </div>

        <div className="modal-body">
          <p className="modal-copy">
            <strong>{getModelShortName(model)}</strong> is {formatBytes(model.bytes)}, which is over
            the 350 MiB mobile browser memory limit and may reload the tab on phones.
          </p>
          <p className="modal-copy muted">
            For smooth phone chat, pick LFM2 350M or SmolLM2 360M instead.
          </p>
        </div>

        <div className="modal-footer">
          <button type="button" className="secondary-btn" onClick={onCancel}>
            Pick smaller model
          </button>
          <button
            type="button"
            className="primary-btn"
            onClick={() => onConfirm(model)}
          >
            Load anyway
          </button>
        </div>
      </div>
    </div>
  );
}

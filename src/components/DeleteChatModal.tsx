import { useEffect } from "react";
import type { ChatThread } from "../types.ts";
import { CloseIcon } from "./Icons.tsx";

interface DeleteChatModalProps {
  readonly chat: ChatThread | null;
  readonly onCancel: () => void;
  readonly onConfirm: (chat: ChatThread) => void;
}

export function DeleteChatModal({ chat, onCancel, onConfirm }: DeleteChatModalProps) {
  useEffect(() => {
    if (!chat) return;
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") {
        onCancel();
      }
    }
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [chat, onCancel]);

  if (!chat) return null;

  return (
    <div className="modal-backdrop" role="presentation" onClick={onCancel}>
      <div
        className="modal-card modal-confirm"
        role="dialog"
        aria-modal="true"
        aria-labelledby="delete-chat-modal-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <h2 id="delete-chat-modal-title" className="modal-title">
            Delete chat?
          </h2>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close"
            onClick={onCancel}
          >
            <CloseIcon size={18} />
          </button>
        </div>

        <div className="modal-body">
          <p className="modal-copy">
            This will delete <strong>{chat.title}</strong>.
          </p>
          <p className="modal-copy muted">
            Saved locally in this browser. This action cannot be undone.
          </p>
        </div>

        <div className="modal-footer">
          <button type="button" className="secondary-btn" onClick={onCancel}>
            Cancel
          </button>
          <button
            type="button"
            className="danger-btn"
            autoFocus
            onClick={() => onConfirm(chat)}
          >
            Delete
          </button>
        </div>
      </div>
    </div>
  );
}

import { useState } from "react";
import { FOREVER_MAGNET_URL, SITE_DOMAIN } from "../config.ts";
import type { ChatThread, ComposerTool } from "../types.ts";
import {
  CheckIcon,
  CloseIcon,
  ImageIcon,
  MusicIcon,
  PanelLeftIcon,
  PencilIcon,
  SettingsIcon,
  SquarePenIcon,
  TrashIcon,
  WeightsMarkIcon,
} from "./Icons.tsx";

export function Sidebar({
  chats,
  activeChatId,
  composerTool,
  onSelectTool,
  onNewChat,
  onSelectChat,
  onRenameChat,
  onDeleteChat,
  onOpenSettings,
  onCloseSidebar,
}: {
  readonly chats: readonly ChatThread[];
  readonly activeChatId: string;
  readonly composerTool: ComposerTool;
  readonly onSelectTool: (tool: ComposerTool) => void;
  readonly onNewChat: () => void;
  readonly onSelectChat: (chatId: string) => void;
  readonly onRenameChat: (chatId: string, title: string) => void;
  readonly onDeleteChat: (chatId: string) => void;
  readonly onOpenSettings: () => void;
  readonly onCloseSidebar: () => void;
}) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [draftTitle, setDraftTitle] = useState("");

  const savedChats = chats.filter((chat) => chat.messages.length > 0);

  function startEditing(chat: ChatThread) {
    setEditingId(chat.id);
    setDraftTitle(chat.title);
  }

  function commitRename(chatId: string) {
    if (draftTitle.trim()) {
      onRenameChat(chatId, draftTitle.trim());
    }
    setEditingId(null);
    setDraftTitle("");
  }

  return (
    <aside className="sidebar" aria-label="Chat history">
      <div className="sidebar-top">
        <button
          type="button"
          className="sidebar-brand-btn"
          title="New chat"
          aria-label={`${SITE_DOMAIN} - New chat`}
          onClick={onNewChat}
        >
          <WeightsMarkIcon size={22} />
          <span className="sidebar-brand-name">{SITE_DOMAIN}</span>
        </button>
        <button
          type="button"
          className="icon-btn"
          title="Close sidebar"
          aria-label="Close sidebar"
          onClick={onCloseSidebar}
        >
          <PanelLeftIcon size={19} />
        </button>
      </div>

      <nav className="sidebar-actions" aria-label="Quick actions">
        <button type="button" className="sidebar-action-item" onClick={onNewChat}>
          <SquarePenIcon size={17} />
          <span>New chat</span>
        </button>
        <button
          type="button"
          className="sidebar-action-item"
          data-active={composerTool === "image" ? "true" : "false"}
          data-testid="sidebar-tool-image"
          onClick={() => onSelectTool("image")}
        >
          <ImageIcon size={17} />
          <span>Create image</span>
        </button>
        <button
          type="button"
          className="sidebar-action-item"
          data-active={composerTool === "music" ? "true" : "false"}
          data-testid="sidebar-tool-music"
          onClick={() => onSelectTool("music")}
        >
          <MusicIcon size={17} />
          <span>Create music</span>
        </button>
      </nav>

      <div className="sidebar-history scroller">
        {savedChats.length === 0 ? (
          <p className="history-empty">Your chats stay saved locally in this browser.</p>
        ) : (
          <div className="history-group">
            <div className="history-group-head">
              <span className="history-group-title">Chats</span>
            </div>
            {savedChats.map((chat) => {
              const isActive = chat.id === activeChatId;
              const isEditing = editingId === chat.id;

              if (isEditing) {
                return (
                  <form
                    key={chat.id}
                    className="history-edit-row"
                    onSubmit={(event) => {
                      event.preventDefault();
                      commitRename(chat.id);
                    }}
                  >
                    <input
                      type="text"
                      className="history-edit-input"
                      value={draftTitle}
                      maxLength={60}
                      autoFocus
                      aria-label="Rename chat"
                      onChange={(event) => setDraftTitle(event.target.value)}
                      onKeyDown={(event) => {
                        if (event.key === "Escape") {
                          setEditingId(null);
                          setDraftTitle("");
                        }
                      }}
                    />
                    <button
                      type="submit"
                      className="history-row-btn"
                      title="Save name"
                      aria-label="Save name"
                    >
                      <CheckIcon size={14} />
                    </button>
                    <button
                      type="button"
                      className="history-row-btn"
                      title="Cancel"
                      aria-label="Cancel rename"
                      onClick={() => {
                        setEditingId(null);
                        setDraftTitle("");
                      }}
                    >
                      <CloseIcon size={14} />
                    </button>
                  </form>
                );
              }

              return (
                <div
                  key={chat.id}
                  className="history-item-wrap"
                  data-active={isActive ? "true" : "false"}
                >
                  <button
                    type="button"
                    className="history-item"
                    data-active={isActive ? "true" : "false"}
                    onClick={() => onSelectChat(chat.id)}
                  >
                    <span className="history-item-label">{chat.title}</span>
                  </button>
                  <div className="history-item-actions">
                    <button
                      type="button"
                      className="history-row-btn"
                      title="Rename chat"
                      aria-label={`Rename ${chat.title}`}
                      onClick={(event) => {
                        event.stopPropagation();
                        startEditing(chat);
                      }}
                    >
                      <PencilIcon size={13} />
                    </button>
                    <button
                      type="button"
                      className="history-row-btn"
                      title="Delete chat"
                      aria-label={`Delete ${chat.title}`}
                      onClick={(event) => {
                        event.stopPropagation();
                        onDeleteChat(chat.id);
                      }}
                    >
                      <TrashIcon size={13} />
                    </button>
                  </div>
                </div>
              );
            })}
          </div>
        )}
      </div>

      <div className="sidebar-footer">
        <div className="sidebar-footer-row">
          <a
            className="profile-btn"
            href={FOREVER_MAGNET_URL}
            target="_blank"
            rel="noopener noreferrer"
          >
            <span className="profile-avatar fm-avatar" aria-hidden="true">
              <img src="./forever-magnet-icon.png" alt="" className="fm-icon-img" />
            </span>
            <span className="profile-meta">
              <span className="profile-name">Forever Magnet</span>
              <span className="profile-plan">Permanent Solana weights</span>
            </span>
          </a>
          <button
            type="button"
            className="icon-btn sidebar-settings-btn"
            title="Settings"
            aria-label="Settings"
            data-testid="btn-open-settings"
            onClick={onOpenSettings}
          >
            <SettingsIcon size={17} />
          </button>
        </div>
      </div>
    </aside>
  );
}

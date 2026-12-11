import type { ChatMessage, ChatThread } from "./types.ts";

const CHATS_STORAGE_KEY = "weights_sol_chats_v2";
const MAX_CHATS = 40;
const MAX_MESSAGES_PER_CHAT = 80;

export function createChatThread(modelId?: string): ChatThread {
  const now = Date.now();
  return {
    id: `chat-${now}-${Math.random().toString(36).slice(2, 7)}`,
    title: "New chat",
    modelId,
    createdAt: now,
    updatedAt: now,
    messages: [],
  };
}

export function deriveChatTitle(prompt: string): string {
  const clean = prompt.replace(/\s+/g, " ").trim();
  if (!clean) return "New chat";
  return clean.length > 44 ? `${clean.slice(0, 44).trim()}...` : clean;
}

export function loadSavedChats(): ChatThread[] {
  if (typeof localStorage === "undefined") return [];
  try {
    const raw = localStorage.getItem(CHATS_STORAGE_KEY);
    if (!raw) return [];
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const valid: ChatThread[] = [];
    for (const item of parsed) {
      if (
        item &&
        typeof item === "object" &&
        typeof (item as { id?: unknown }).id === "string" &&
        typeof (item as { title?: unknown }).title === "string" &&
        Array.isArray((item as { messages?: unknown }).messages)
      ) {
        const record = item as ChatThread;
        valid.push({
          id: record.id,
          title: record.title,
          modelId: typeof record.modelId === "string" ? record.modelId : undefined,
          createdAt: typeof record.createdAt === "number" ? record.createdAt : Date.now(),
          updatedAt: typeof record.updatedAt === "number" ? record.updatedAt : Date.now(),
          messages: record.messages
            .filter(
              (m): m is ChatMessage =>
                Boolean(m) &&
                (m.role === "user" || m.role === "assistant") &&
                typeof m.content === "string",
            )
            .map((m) => ({ ...m, isStreaming: false, isThinkingOpen: false }))
            .slice(-MAX_MESSAGES_PER_CHAT),
        });
      }
    }
    return valid.slice(0, MAX_CHATS);
  } catch {
    return [];
  }
}

export function saveChats(chats: readonly ChatThread[]): void {
  if (typeof localStorage === "undefined") return;
  try {
    const serializable = chats
      .filter((chat) => chat.messages.length > 0)
      .slice(0, MAX_CHATS)
      .map((chat) => ({
        ...chat,
        messages: chat.messages
          .slice(-MAX_MESSAGES_PER_CHAT)
          .map((msg) => ({ ...msg, isStreaming: false, isThinkingOpen: false })),
      }));
    localStorage.setItem(CHATS_STORAGE_KEY, JSON.stringify(serializable));
  } catch {
    // Ignore storage quota errors
  }
}

export function upsertChatThread(
  chats: readonly ChatThread[],
  updated: ChatThread,
): ChatThread[] {
  const filtered = chats.filter((chat) => chat.id !== updated.id);
  return [updated, ...filtered].slice(0, MAX_CHATS);
}

export function renameChatThread(
  chats: readonly ChatThread[],
  chatId: string,
  nextTitle: string,
): ChatThread[] {
  const clean = nextTitle.trim();
  if (!clean) return [...chats];
  return chats.map((chat) =>
    chat.id === chatId ? { ...chat, title: clean.slice(0, 60), updatedAt: Date.now() } : chat,
  );
}

export function deleteChatThread(
  chats: readonly ChatThread[],
  chatId: string,
): ChatThread[] {
  return chats.filter((chat) => chat.id !== chatId);
}

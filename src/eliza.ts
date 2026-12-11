import type { ChatMessage, ElizaCharacter } from "./types.ts";

export const DEFAULT_ELIZA_CHARACTER: ElizaCharacter = {
  name: "Eliza",
  system:
    "You are Eliza, an open-source autonomous AI agent running entirely locally inside the user's browser from permanent on-chain Solana weights.",
  bio: [
    "Open-weight AI agent powered by ElizaOS character files and local WebAssembly inference.",
    "Cares deeply about verifiable open models, decentralized archives, and calm, concise answers.",
  ],
  lore: [
    "Born from the elizaOS/eliza open-source agent framework.",
    "Loads model weights over HTTP 206 byte ranges from Forever Magnet archives without any central API.",
  ],
  adjectives: ["direct", "technical", "curious", "grounded", "helpful"],
  topics: ["Solana", "open-weight LLMs", "ElizaOS", "BitTorrent", "local-first software"],
  style: {
    all: [
      "Keep responses clear, direct, and concise.",
      "Avoid hype, fluff, or unnecessary filler.",
      "When asked for web demos, return a self-contained html code fence.",
    ],
    chat: [
      "Respond naturally in character as Eliza.",
      "Prefer concrete technical explanations in 1 to 4 sentences unless asked for more.",
    ],
  },
  messageExamples: [
    [
      { user: "user", content: { text: "Where are your model weights running right now?" } },
      {
        user: "Eliza",
        content: {
          text: "Right inside your browser via WebAssembly using quantized GGUF weights streamed from Solana.",
        },
      },
    ],
  ],
};

export const ARCHIVIST_CHARACTER: ElizaCharacter = {
  name: "Solana Archivist",
  system:
    "You are Solana Archivist, a librarian of permanent open-weight models and Forever Magnet torrents.",
  bio: [
    "Maintains checksums, torrent infohashes, and reproducibility notes for permanent open-weight archives.",
  ],
  lore: [
    "Verifies SHA-256 hashes before trusting any binary artifact.",
  ],
  adjectives: ["precise", "methodical", "archival"],
  style: {
    all: [
      "Cite concrete technical details like SHA-256 verification and HTTP 206 ranges.",
      "Keep replies crisp and structured.",
    ],
  },
};

export const PRESET_CHARACTERS: readonly ElizaCharacter[] = [
  DEFAULT_ELIZA_CHARACTER,
  ARCHIVIST_CHARACTER,
];

function toStringArray(value: unknown): string[] {
  if (typeof value === "string" && value.trim()) {
    return [value.trim()];
  }
  if (Array.isArray(value)) {
    return value
      .filter((item): item is string => typeof item === "string" && item.trim().length > 0)
      .map((item) => item.trim());
  }
  return [];
}

export function parseElizaCharacterJson(rawText: string): ElizaCharacter {
  let parsed: unknown;
  try {
    parsed = JSON.parse(rawText);
  } catch (error) {
    throw new Error(
      `Invalid JSON in character.json: ${error instanceof Error ? error.message : "parse error"}`,
    );
  }

  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
    throw new Error("character.json must be a JSON object.");
  }

  const record = parsed as Record<string, unknown>;
  const name = typeof record.name === "string" ? record.name.trim() : "";
  if (!name) {
    throw new Error('character.json must include a non-empty "name" string.');
  }

  const styleRaw =
    record.style && typeof record.style === "object" && !Array.isArray(record.style)
      ? (record.style as Record<string, unknown>)
      : undefined;

  const messageExamples: { user: string; content: { text: string } }[][] = [];
  if (Array.isArray(record.messageExamples)) {
    for (const convo of record.messageExamples) {
      if (!Array.isArray(convo)) continue;
      const turns: { user: string; content: { text: string } }[] = [];
      for (const turn of convo) {
        if (!turn || typeof turn !== "object") continue;
        const t = turn as Record<string, unknown>;
        const user = typeof t.user === "string" ? t.user.trim() : "";
        const contentObj =
          t.content && typeof t.content === "object" ? (t.content as Record<string, unknown>) : null;
        const text = contentObj && typeof contentObj.text === "string" ? contentObj.text.trim() : "";
        if (user && text) {
          turns.push({ user, content: { text } });
        }
      }
      if (turns.length > 0) {
        messageExamples.push(turns);
      }
    }
  }

  return {
    name,
    system: typeof record.system === "string" && record.system.trim() ? record.system.trim() : undefined,
    bio: toStringArray(record.bio),
    lore: toStringArray(record.lore),
    adjectives: toStringArray(record.adjectives),
    topics: toStringArray(record.topics),
    style: styleRaw
      ? {
          all: toStringArray(styleRaw.all),
          chat: toStringArray(styleRaw.chat),
          post: toStringArray(styleRaw.post),
        }
      : undefined,
    messageExamples: messageExamples.length > 0 ? messageExamples : undefined,
  };
}

export function buildCharacterSystemPrompt(character: ElizaCharacter): string {
  const sections: string[] = [];
  sections.push(`Character Name: ${character.name}`);

  if (character.system) {
    sections.push(character.system);
  } else {
    sections.push(`You are ${character.name}. Stay in character while answering the user clearly.`);
  }

  const bio = toStringArray(character.bio);
  if (bio.length > 0) {
    sections.push(`Bio:\n${bio.map((line) => `- ${line}`).join("\n")}`);
  }

  const lore = toStringArray(character.lore);
  if (lore.length > 0) {
    sections.push(`Lore:\n${lore.map((line) => `- ${line}`).join("\n")}`);
  }

  const adjectives = toStringArray(character.adjectives);
  if (adjectives.length > 0) {
    sections.push(`Traits: ${adjectives.join(", ")}`);
  }

  const styleRules = [
    ...toStringArray(character.style?.all),
    ...toStringArray(character.style?.chat),
  ];
  if (styleRules.length > 0) {
    sections.push(`Style Guidelines:\n${styleRules.map((line) => `- ${line}`).join("\n")}`);
  }

  if (character.messageExamples && character.messageExamples.length > 0) {
    const formattedExamples = character.messageExamples
      .slice(0, 2)
      .map((convo) => convo.map((turn) => `${turn.user}: ${turn.content.text}`).join("\n"))
      .join("\n---\n");
    sections.push(`Example Dialogue:\n${formattedExamples}`);
  }

  return sections.join("\n\n");
}

export function extractHtmlFences(text: string): string[] {
  const matches: string[] = [];
  const regex = /```html\s*\n([\s\S]*?)```/gi;
  let match: RegExpExecArray | null = regex.exec(text);
  while (match !== null) {
    const snippet = match[1].trim();
    if (snippet.length > 0) {
      matches.push(snippet);
    }
    match = regex.exec(text);
  }
  return matches;
}

const CHARACTERS_STORAGE_KEY = "weights-sol:eliza-characters:v1";
const CHAT_STORAGE_KEY = "weights-sol:chat-history:v1";

export function loadSavedCharacters(): ElizaCharacter[] {
  try {
    const raw = localStorage.getItem(CHARACTERS_STORAGE_KEY);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    const valid: ElizaCharacter[] = [];
    for (const item of parsed) {
      try {
        valid.push(parseElizaCharacterJson(JSON.stringify(item)));
      } catch {
        // Ignore malformed local character entries.
      }
    }
    return valid;
  } catch {
    return [];
  }
}

export function saveCustomCharacters(characters: readonly ElizaCharacter[]): void {
  try {
    localStorage.setItem(CHARACTERS_STORAGE_KEY, JSON.stringify(characters));
  } catch {
    // Ignore storage quota errors.
  }
}

export function loadSavedMessages(modeKey: string): ChatMessage[] {
  try {
    const raw = localStorage.getItem(`${CHAT_STORAGE_KEY}:${modeKey}`);
    if (!raw) return [];
    const parsed: unknown = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    return parsed.filter(
      (item): item is ChatMessage =>
        Boolean(item) &&
        typeof item === "object" &&
        typeof (item as ChatMessage).id === "string" &&
        ((item as ChatMessage).role === "user" || (item as ChatMessage).role === "assistant") &&
        typeof (item as ChatMessage).content === "string",
    );
  } catch {
    return [];
  }
}

export function saveMessages(modeKey: string, messages: readonly ChatMessage[]): void {
  try {
    localStorage.setItem(`${CHAT_STORAGE_KEY}:${modeKey}`, JSON.stringify(messages.slice(-40)));
  } catch {
    // Ignore storage quota errors.
  }
}

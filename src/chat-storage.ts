import type { ChatMessage, ChatThread } from "./types.ts";

const CHATS_STORAGE_KEY = "weights_sol_chats_v2";
const SEEDED_STORAGE_KEY = "weights_sol_starter_chats_v1";
const MAX_CHATS = 40;
const MAX_MESSAGES_PER_CHAT = 80;

export function createStarterChats(): ChatThread[] {
  const base = Date.now() - 1000 * 60 * 10;
  return [
    {
      id: "starter-trace-act",
      title: "You cannot KYC math (TRACE Act)",
      modelId: "huihui-qwen3.5-0.8b-abliterated-q4-k-m",
      createdAt: base,
      updatedAt: base + 3000,
      messages: [
        {
          id: "starter-trace-u1",
          role: "user",
          content: "Why are people inscribing open-weight AI models permanently onto Solana?",
          createdAt: base,
        },
        {
          id: "starter-trace-a1",
          role: "assistant",
          modelName: "Qwen3.5 0.8B Uncensored",
          tokensPerSecond: 119.0,
          createdAt: base + 1000,
          content: [
            "Because centralized model hubs are starting to get regulated like banks.",
            "",
            "In December 2026, U.S. lawmakers introduced the bipartisan **TRACE Act** (Reps. Josh Gottheimer and John Moolenaar), pushing mandatory identity verification (KYC) and download logging on platforms like Hugging Face and GitHub before developers can pull foreign open-weight models like Qwen or DeepSeek.",
            "",
            "> Once weights are inscribed onto Solana mainnet, there is no repo to geofence, no account wall to enforce, and no takedown switch.",
            "",
            "On **weights.sol**, open-weight GGUF binaries are:",
            "- Indexed permanently on [Forever Magnet](https://forevermagnet.sol.site)",
            "- Stored directly in Solana transaction history via [IQLabs](https://iqlabs.dev)",
            "- Verified byte-for-byte with SHA-256 and executed locally on your own device",
            "",
            "You cannot KYC math.",
          ].join("\n"),
        },
      ],
    },
    {
      id: "starter-how-it-works",
      title: "How weights.sol runs (0 servers)",
      modelId: "lfm2-350m-q4-k-m",
      createdAt: base - 60000,
      updatedAt: base - 58000,
      messages: [
        {
          id: "starter-how-u1",
          role: "user",
          content: "Wait, where is the AI running right now? Is there a backend server?",
          createdAt: base - 60000,
        },
        {
          id: "starter-how-a1",
          role: "assistant",
          modelName: "LFM2 350M",
          tokensPerSecond: 181.0,
          createdAt: base - 58000,
          content: [
            "Zero backend inference servers. Every token is generated right inside your browser tab.",
            "",
            "![Forever Magnet: permanent Solana torrent & open-weight index](./forever-magnet-card.png)",
            "",
            "1. **Static site on Solana:** This entire web app lives on-chain via [IQLabs](https://iqlabs.dev) at [weights.sol.site](https://weights.sol.site).",
            "2. **On-chain GGUF weights:** Models are indexed on [Forever Magnet](https://forevermagnet.sol.site) and streamed over HTTP 206 byte ranges from [gateway.solanainternet.com](https://gateway.solanainternet.com/health).",
            "3. **Local WASM inference:** Your browser executes the GGUF locally with `wllama` (`llama.cpp` compiled to WebAssembly) and caches it offline.",
            "4. **Private by default:** Your prompts, chats, and local voice mode never leave your device.",
            "",
            "Pick any model from the top-left switcher (or tap the waveform button for local Voice Mode) and ask it anything right here.",
          ].join("\n"),
        },
      ],
    },
    {
      id: "starter-offline-cli",
      title: "Pull & verify weights offline (CLI)",
      modelId: "huihui-qwen3.5-0.8b-abliterated-q4-k-m",
      createdAt: base - 120000,
      updatedAt: base - 118000,
      messages: [
        {
          id: "starter-cli-u1",
          role: "user",
          content: "Can I download these exact on-chain weights and run them offline in my terminal?",
          createdAt: base - 120000,
        },
        {
          id: "starter-cli-a1",
          role: "assistant",
          modelName: "Qwen3.5 0.8B Uncensored",
          tokensPerSecond: 70.1,
          createdAt: base - 118000,
          content: [
            "Yes. Every model on [Forever Magnet](https://forevermagnet.sol.site) is a standard `.gguf` file you can pull straight from Solana with `curl`, verify its SHA-256 hash, and run offline with [llama.cpp](https://github.com/ggml-org/llama.cpp) (zero Hugging Face URLs needed):",
            "",
            "```bash",
            "# 1. Download GGUF directly from a Solana transaction signature",
            "curl -fL \"https://gateway.solanainternet.com/media/<SOURCE_SIG>\" -o model.gguf",
            "",
            "# 2. Verify cryptographic integrity against the on-chain manifest",
            "echo \"<EXPECTED_SHA256>  model.gguf\" | shasum -a 256 -c -",
            "",
            "# 3. Run completely offline at full native GPU speed",
            "llama-cli -m model.gguf -cnv",
            "```",
            "",
            "Open the model dropdown at the top-left and click **Copy curl** on any model to copy its ready-to-run command with the exact signature and hash filled in.",
          ].join("\n"),
        },
      ],
    },
  ];
}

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
  if (typeof localStorage === "undefined") return createStarterChats();
  try {
    const raw = localStorage.getItem(CHATS_STORAGE_KEY);
    const alreadySeeded = localStorage.getItem(SEEDED_STORAGE_KEY) === "1";
    const parsed = raw ? JSON.parse(raw) : [];
    const valid: ChatThread[] = [];
    if (Array.isArray(parsed)) {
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
    }

    if (!alreadySeeded) {
      const existingIds = new Set(valid.map((c) => c.id));
      const starters = createStarterChats().filter((s) => !existingIds.has(s.id));
      const merged = [...valid, ...starters].slice(0, MAX_CHATS);
      localStorage.setItem(SEEDED_STORAGE_KEY, "1");
      saveChats(merged);
      return merged;
    }

    return valid.slice(0, MAX_CHATS);
  } catch {
    return createStarterChats();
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
          .map((msg) => {
            const {
              imageDataUrl: _omitImg,
              generatedImage: _omitGenImg,
              generatedAudio: _omitGenAud,
              mediaProgress: _omitProg,
              ...rest
            } = msg;
            const fallbackContent =
              rest.content.trim().length > 0
                ? rest.content
                : msg.generatedImage
                  ? `Generated image: ${msg.generatedImage.prompt}`
                  : msg.generatedAudio
                    ? `Generated music (${Math.round(msg.generatedAudio.durationSec)}s): ${msg.generatedAudio.prompt}`
                    : rest.content;
            return {
              ...rest,
              content: fallbackContent,
              isStreaming: false,
              isThinkingOpen: false,
            };
          }),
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

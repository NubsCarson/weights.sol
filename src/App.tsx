import { useEffect, useMemo, useRef, useState } from "react";
import {
  ACCEPTED_FILE_INPUT,
  buildPromptWithAttachments,
  compactChatHistory,
  isAcceptedTextFilename,
  type TextAttachment,
} from "./attachments.ts";
import {
  ArrowUpIcon,
  ArrowUpRightIcon,
  AudioLinesIcon,
  ChevronDownIcon,
  CloseIcon,
  CodeIcon,
  CompassIcon,
  FileTextIcon,
  HelpCircleIcon,
  LightbulbIcon,
  MicIcon,
  MicOffIcon,
  MoonIcon,
  PanelLeftIcon,
  PlusIcon,
  SlidersIcon,
  SparkleIcon,
  SquarePenIcon,
  StopSquareIcon,
  SunIcon,
  WeightsMarkIcon,
} from "./components/Icons.tsx";
import { DeleteChatModal } from "./components/DeleteChatModal.tsx";
import { HowItWorksModal } from "./components/HowItWorksModal.tsx";
import { MessageView } from "./components/MessageView.tsx";
import { ModelPopover } from "./components/ModelPopover.tsx";
import { OomModal } from "./components/OomModal.tsx";
import { SettingsModal } from "./components/SettingsModal.tsx";
import { Sidebar } from "./components/Sidebar.tsx";
import {
  VoiceOrbDock,
  VoiceSettingsPopover,
  useVoiceSession,
  type VoiceTurnResult,
} from "./components/VoiceDock.tsx";
import {
  BOARD_PDA,
  FOREVER_MAGNET_URL,
  IQLABS_URL,
  MOBILE_SAFE_MAX_BYTES,
  SITE_DOMAIN,
  VERIFIED_MODELS,
} from "./config.ts";
import { loadSettings, saveSettings, type AppSettings } from "./settings.ts";
import {
  createChatThread,
  deleteChatThread,
  deriveChatTitle,
  loadSavedChats,
  renameChatThread,
  saveChats,
  upsertChatThread,
} from "./chat-storage.ts";
import {
  formatBytes,
  getModelShortName,
  isLoopbackHost,
  mergeCatalogWithBoard,
  parseDeepLinkModel,
  resolveModelUrl,
  syncForeverMagnetBoard,
} from "./forever-magnet.ts";
import type { ChatMessage, ChatThread, ModelEntry, ThemeChoice } from "./types.ts";
import { BrowserWeightEngine, type LoadProgressEvent } from "./wllama-engine.ts";

const SYSTEM_PROMPT =
  "You are a helpful, clear, and concise AI assistant running locally in the user's browser.";

const VOICE_SYSTEM_PROMPT =
  "You are a helpful, natural AI voice assistant running locally in the user's browser. Reply clearly in 1 to 3 short spoken sentences with no markdown, code blocks, or bullet lists.";

const STARTER_CHIPS = [
  {
    id: "solana",
    label: "Explain Solana in 1 sentence",
    prompt: "Explain Solana in 1 sentence.",
    icon: "sparkle" as const,
  },
  {
    id: "html",
    label: "Build an HTML counter",
    prompt: "Write a tiny self-contained HTML counter widget inside one ```html``` code block.",
    icon: "code" as const,
  },
  {
    id: "ideas",
    label: "Weekend project ideas",
    prompt: "Give me 3 fun weekend project ideas in concise bullet points.",
    icon: "compass" as const,
  },
];

function getInitialTheme(): ThemeChoice {
  if (typeof localStorage === "undefined") return "system";
  try {
    const val = localStorage.getItem("color-scheme");
    if (val === "dark" || val === "light") return val;
  } catch {
    // ignore storage errors
  }
  return "system";
}

function getEffectiveDark(theme: ThemeChoice): boolean {
  if (theme === "dark") return true;
  if (theme === "light") return false;
  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    return window.matchMedia("(prefers-color-scheme: dark)").matches;
  }
  return false;
}

function isMobileViewport(): boolean {
  return typeof window !== "undefined" && window.innerWidth <= 820;
}

interface SpeechRecognitionAlternativeLike {
  readonly transcript: string;
}

interface SpeechRecognitionResultLike {
  readonly isFinal: boolean;
  readonly [index: number]: SpeechRecognitionAlternativeLike;
}

interface SpeechRecognitionEventLike {
  readonly results: ArrayLike<SpeechRecognitionResultLike>;
}

interface SpeechRecognitionInstanceLike {
  continuous: boolean;
  interimResults: boolean;
  lang: string;
  onresult: ((event: SpeechRecognitionEventLike) => void) | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

type SpeechRecognitionCtor = new () => SpeechRecognitionInstanceLike;

function getSpeechRecognitionCtor(): SpeechRecognitionCtor | null {
  if (typeof window === "undefined") return null;
  const win = window as unknown as {
    SpeechRecognition?: SpeechRecognitionCtor;
    webkitSpeechRecognition?: SpeechRecognitionCtor;
  };
  return win.SpeechRecognition ?? win.webkitSpeechRecognition ?? null;
}

export function App() {
  const engineRef = useRef<BrowserWeightEngine | null>(null);
  const abortLoadRef = useRef<AbortController | null>(null);
  const abortGenRef = useRef<AbortController | null>(null);
  const recognitionRef = useRef<SpeechRecognitionInstanceLike | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);

  const isLocalPreview =
    typeof window !== "undefined" && isLoopbackHost(window.location.hostname);

  const [settings, setSettings] = useState<AppSettings>(() => loadSettings());
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [helpOpen, setHelpOpen] = useState(false);
  const [voiceActive, setVoiceActive] = useState(false);
  const [voiceSettingsOpen, setVoiceSettingsOpen] = useState(false);
  const [boardModels, setBoardModels] = useState<readonly ModelEntry[]>([]);
  const [boardStatus, setBoardStatus] = useState("Checking Forever Magnet board...");
  const [syncingBoard, setSyncingBoard] = useState(false);

  const [directModel, setDirectModel] = useState<ModelEntry | null>(() =>
    typeof window !== "undefined"
      ? parseDeepLinkModel(window.location.search, VERIFIED_MODELS)
      : null,
  );

  const { verified, community } = useMemo(
    () => mergeCatalogWithBoard(VERIFIED_MODELS, boardModels),
    [boardModels],
  );

  const [selectedModelId, setSelectedModelId] = useState<string>(
    () => directModel?.id ?? VERIFIED_MODELS[0].id,
  );
  const [loadedModelId, setLoadedModelId] = useState<string | null>(null);
  const [loadingModelId, setLoadingModelId] = useState<string | null>(null);
  const [loadProgress, setLoadProgress] = useState<LoadProgressEvent | null>(null);
  const [runtimeError, setRuntimeError] = useState<string | null>(null);
  const [pendingOomModel, setPendingOomModel] = useState<ModelEntry | null>(null);
  const [pendingDeleteChat, setPendingDeleteChat] = useState<ChatThread | null>(null);

  const [sidebarOpen, setSidebarOpen] = useState<boolean>(() => !isMobileViewport());
  const [modelPopoverOpen, setModelPopoverOpen] = useState(false);
  const [theme, setTheme] = useState<ThemeChoice>(getInitialTheme);
  const [thinkingEnabled, setThinkingEnabled] = useState(false);

  const [chats, setChats] = useState<ChatThread[]>(() => loadSavedChats());
  const [activeChat, setActiveChat] = useState<ChatThread>(() => createChatThread());
  const activeChatRef = useRef(activeChat);
  activeChatRef.current = activeChat;

  const [promptInput, setPromptInput] = useState("");
  const [attachments, setAttachments] = useState<TextAttachment[]>([]);
  const [dictating, setDictating] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [liveTokPerSec, setLiveTokPerSec] = useState(0);

  const speechCtor = useMemo(() => getSpeechRecognitionCtor(), []);
  const speechBaseTextRef = useRef("");

  const allModels = useMemo(() => {
    const map = new Map<string, ModelEntry>();
    if (directModel) map.set(directModel.id, directModel);
    for (const model of verified) map.set(model.id, model);
    for (const model of community) map.set(model.id, model);
    return Array.from(map.values());
  }, [directModel, verified, community]);

  const selectedModel =
    allModels.find((m) => m.id === selectedModelId) ?? verified[0];
  const loadedModel = loadedModelId
    ? allModels.find((m) => m.id === loadedModelId) ?? null
    : null;

  useEffect(() => {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      meta.setAttribute("content", theme === "system" ? "light dark" : theme);
    }
    try {
      if (theme === "system") {
        localStorage.removeItem("color-scheme");
      } else {
        localStorage.setItem("color-scheme", theme);
      }
    } catch {
      // ignore storage errors
    }
  }, [theme]);

  useEffect(() => {
    saveChats(chats);
  }, [chats]);

  useEffect(() => {
    saveSettings(settings);
  }, [settings]);

  async function runBoardSync(overrideSettings?: AppSettings) {
    const active = overrideSettings ?? settings;
    setSyncingBoard(true);
    try {
      const result = await syncForeverMagnetBoard({
        gateways: [active.primaryGateway, active.fallbackGateway],
        boardPda: BOARD_PDA,
      });
      setBoardModels(result.models);
      if (result.error) {
        setBoardStatus(result.error);
      } else {
        setBoardStatus(
          `Synced ${result.totalSignatures} entries (${result.models.length} .gguf).`,
        );
      }
    } catch {
      setBoardStatus("Board sync offline. Verified catalog ready.");
    } finally {
      setSyncingBoard(false);
    }
  }

  useEffect(() => {
    void runBoardSync();
    return () => {
      recognitionRef.current?.stop();
      abortLoadRef.current?.abort();
      abortGenRef.current?.abort();
      void engineRef.current?.unload();
    };
  }, []);

  useEffect(() => {
    const el = viewportRef.current;
    if (!el || activeChat.messages.length === 0) return;
    el.scrollTop = el.scrollHeight;
  }, [activeChat.messages]);

  function commitActiveThread(updater: (prev: ChatThread) => ChatThread) {
    setActiveChat((prev) => {
      const next = updater(prev);
      if (next.messages.length > 0) {
        setChats((prevChats) => upsertChatThread(prevChats, next));
      }
      return next;
    });
  }

  async function performLoadModel(model: ModelEntry): Promise<boolean> {
    const primaryUrl = resolveModelUrl(model, settings.primaryGateway, isLocalPreview);
    const fallbackUrl =
      !isLocalPreview && settings.fallbackGateway !== settings.primaryGateway
        ? resolveModelUrl(model, settings.fallbackGateway, false)
        : null;
    if (!primaryUrl) {
      setRuntimeError(`No downloadable source is configured for ${getModelShortName(model)}.`);
      return false;
    }

    abortLoadRef.current?.abort();
    const controller = new AbortController();
    abortLoadRef.current = controller;

    setRuntimeError(null);
    setSelectedModelId(model.id);
    setLoadingModelId(model.id);
    setLoadProgress({
      phase: "probing",
      loaded: 0,
      total: model.bytes || 0,
      message: `Loading ${getModelShortName(model)}...`,
    });

    if (!engineRef.current) {
      engineRef.current = new BrowserWeightEngine();
    }

    const candidateUrls = fallbackUrl && fallbackUrl !== primaryUrl
      ? [primaryUrl, fallbackUrl]
      : [primaryUrl];

    let lastError: unknown = null;
    try {
      for (const candidateUrl of candidateUrls) {
        try {
          await engineRef.current.loadModel({
            modelKey: model.id,
            url: candidateUrl,
            expectedSha256: model.sha256,
            strictSha256: settings.strictSha256,
            nCtx: settings.contextSize,
            signal: controller.signal,
            onProgress: (event) => setLoadProgress(event),
          });
          setLoadedModelId(model.id);
          setLoadProgress(null);
          return true;
        } catch (error) {
          if (controller.signal.aborted) {
            return false;
          }
          lastError = error;
        }
      }
      setRuntimeError(
        lastError instanceof Error
          ? lastError.message
          : "Could not load model into browser memory.",
      );
      setLoadProgress(null);
      return false;
    } finally {
      setLoadingModelId((prev) => (prev === model.id ? null : prev));
    }
  }

  function requestLoadModel(model: ModelEntry, bypassOomCheck = false) {
    if (!bypassOomCheck && isMobileViewport() && model.bytes > MOBILE_SAFE_MAX_BYTES) {
      setPendingOomModel(model);
      return;
    }
    void performLoadModel(model);
  }

  function handleSelectDirectSig(signature: string) {
    const entry: ModelEntry = {
      id: `direct-${signature.slice(0, 12)}`,
      name: `${signature.slice(0, 10)}.gguf`,
      displayName: `On-Chain (${signature.slice(0, 8)}...${signature.slice(-6)})`,
      shortName: `Sig ${signature.slice(0, 6)}...`,
      family: "Direct Solana Signature",
      quantization: "GGUF",
      bytes: 0,
      sha256: "",
      verified: false,
      origin: "direct",
      summary: "Loaded directly from Solana transaction signature.",
      sourceSig: signature,
      manifestSig: signature,
    };
    setDirectModel(entry);
    setSelectedModelId(entry.id);
  }

  function handleNewChat() {
    recognitionRef.current?.stop();
    setDictating(false);
    abortGenRef.current?.abort();
    setGenerating(false);
    setRuntimeError(null);
    setActiveChat(createChatThread(selectedModel.id));
    setPromptInput("");
    setAttachments([]);
    if (isMobileViewport()) {
      setSidebarOpen(false);
    }
    textareaRef.current?.focus();
  }

  async function handleAttachFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setRuntimeError(null);
    const added: TextAttachment[] = [];
    const rejected: string[] = [];

    for (const file of Array.from(fileList)) {
      if (!isAcceptedTextFilename(file.name)) {
        rejected.push(file.name);
        continue;
      }
      const maxFileBytes =
        file.name.toLowerCase().endsWith(".html") || file.name.toLowerCase().endsWith(".htm")
          ? 4 * 1024 * 1024
          : 512 * 1024;
      if (file.size > maxFileBytes) {
        rejected.push(`${file.name} (too large)`);
        continue;
      }
      try {
        const content = await file.text();
        added.push({
          id: `${file.name}-${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
          name: file.name,
          size: file.size,
          content,
        });
      } catch {
        rejected.push(file.name);
      }
    }

    if (added.length > 0) {
      setAttachments((prev) => [...prev, ...added].slice(0, 6));
    }
    if (rejected.length > 0) {
      setRuntimeError(
        `Skipped unsupported or oversized files: ${rejected.join(", ")}. Attach text or code files under 512 KiB.`,
      );
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  function handleRemoveAttachment(id: string) {
    setAttachments((prev) => prev.filter((item) => item.id !== id));
  }

  function handleToggleDictation() {
    if (!speechCtor) return;
    if (dictating && recognitionRef.current) {
      recognitionRef.current.stop();
      setDictating(false);
      return;
    }

    setRuntimeError(null);
    speechBaseTextRef.current = promptInput.trim();
    const recognition = new speechCtor();
    recognition.continuous = true;
    recognition.interimResults = true;
    recognition.lang = navigator.language || "en-US";
    recognition.onresult = (event) => {
      let transcript = "";
      for (let i = 0; i < event.results.length; i += 1) {
        transcript += event.results[i][0]?.transcript ?? "";
      }
      const prefix = speechBaseTextRef.current;
      const combined = prefix ? `${prefix} ${transcript.trim()}` : transcript.trim();
      setPromptInput(combined);
    };
    recognition.onerror = () => {
      setDictating(false);
    };
    recognition.onend = () => {
      setDictating(false);
    };
    recognitionRef.current = recognition;
    setDictating(true);
    try {
      recognition.start();
    } catch {
      setDictating(false);
    }
  }

  function handleSelectChat(chatId: string) {
    const found = chats.find((c) => c.id === chatId);
    if (!found) return;
    abortGenRef.current?.abort();
    setGenerating(false);
    setRuntimeError(null);
    setActiveChat(found);
    if (isMobileViewport()) {
      setSidebarOpen(false);
    }
  }

  function handleRenameChat(chatId: string, nextTitle: string) {
    setChats((prev) => renameChatThread(prev, chatId, nextTitle));
    setActiveChat((prev) => (prev.id === chatId ? { ...prev, title: nextTitle } : prev));
  }

  function handleRequestDeleteChat(chatId: string) {
    const found = chats.find((c) => c.id === chatId) ?? null;
    if (found) {
      setPendingDeleteChat(found);
    }
  }

  function handleConfirmDeleteChat(chatId: string) {
    setChats((prev) => deleteChatThread(prev, chatId));
    if (activeChat.id === chatId) {
      setActiveChat(createChatThread(selectedModel.id));
    }
    setPendingDeleteChat(null);
  }

  function handleStopGeneration() {
    abortGenRef.current?.abort();
  }

  function handleCancelLoad() {
    abortLoadRef.current?.abort();
    setLoadingModelId(null);
    setLoadProgress(null);
  }

  async function handleRunVoiceTurn(
    spokenText: string,
    signal: AbortSignal,
  ): Promise<VoiceTurnResult | null> {
    const text = spokenText.trim();
    if (!text) return null;

    setRuntimeError(null);

    let targetModel = loadedModel;
    if (!targetModel || !engineRef.current?.isLoaded()) {
      const ok = await performLoadModel(selectedModel);
      if (!ok || signal.aborted) return null;
      targetModel = selectedModel;
    }

    const now = Date.now();
    const userMsg: ChatMessage = {
      id: `u-${now}`,
      role: "user",
      content: text,
      createdAt: now,
    };
    const assistantId = `a-${now + 1}`;
    const modelName = getModelShortName(targetModel);
    const placeholder: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      thinking: "",
      isThinkingOpen: false,
      isStreaming: true,
      createdAt: now + 1,
      modelName,
    };

    const historyBefore = compactChatHistory(
      activeChatRef.current.messages,
      settings.contextSize,
      text.length,
    );

    commitActiveThread((prev) => ({
      ...prev,
      title: prev.messages.length === 0 ? deriveChatTitle(text) : prev.title,
      modelId: targetModel.id,
      updatedAt: now,
      messages: [...prev.messages, userMsg, placeholder],
    }));

    setGenerating(true);
    setLiveTokPerSec(0);

    try {
      const result = await engineRef.current!.generateReply({
        messages: [
          { role: "system", content: VOICE_SYSTEM_PROMPT },
          ...historyBefore.map((m) => ({ role: m.role, content: m.content })),
          { role: "user", content: text },
        ],
        enableThinking: false,
        maxTokens: Math.min(settings.maxTokens, 220),
        temperature: settings.temperature,
        abortSignal: signal,
        onToken: (update) => {
          setLiveTokPerSec(update.liveTokPerSec);
          commitActiveThread((prev) => ({
            ...prev,
            updatedAt: Date.now(),
            messages: prev.messages.map((item) =>
              item.id === assistantId
                ? {
                    ...item,
                    content: update.text,
                    isStreaming: true,
                  }
                : item,
            ),
          }));
        },
      });

      const finalText =
        result.text.trim() ||
        (result.aborted ? "(Stopped)" : "Sorry, I did not generate a reply.");

      commitActiveThread((prev) => ({
        ...prev,
        updatedAt: Date.now(),
        messages: prev.messages.map((item) =>
          item.id === assistantId
            ? {
                ...item,
                content: finalText,
                isThinkingOpen: false,
                isStreaming: false,
                tokenCount: result.tokenCount,
                tokensPerSecond: result.tokensPerSecond,
              }
            : item,
        ),
      }));
      setLiveTokPerSec(result.tokensPerSecond);

      if (result.aborted) return null;
      return {
        replyText: finalText,
        tokensPerSecond: result.tokensPerSecond,
        modelName,
      };
    } catch (error) {
      if (!signal.aborted) {
        commitActiveThread((prev) => ({
          ...prev,
          messages: prev.messages.filter((item) => item.id !== assistantId),
        }));
      }
      throw error;
    } finally {
      setGenerating(false);
    }
  }

  async function handleSendPrompt(overridePrompt?: string) {
    const text = (overridePrompt ?? promptInput).trim();
    const activeFiles = overridePrompt ? [] : attachments;
    if ((!text && activeFiles.length === 0) || generating) return;

    if (dictating && recognitionRef.current) {
      recognitionRef.current.stop();
      setDictating(false);
    }

    setRuntimeError(null);

    // Ensure a model is loaded before generating
    let targetModel = loadedModel;
    if (!targetModel || !engineRef.current?.isLoaded()) {
      if (isMobileViewport() && selectedModel.bytes > MOBILE_SAFE_MAX_BYTES) {
        setPendingOomModel(selectedModel);
        return;
      }
      const ok = await performLoadModel(selectedModel);
      if (!ok) return;
      targetModel = selectedModel;
    }

    const displayPrompt = text || `Analyze the attached file${activeFiles.length > 1 ? "s" : ""}.`;
    const modelPrompt = buildPromptWithAttachments(
      displayPrompt,
      activeFiles,
      settings.contextSize,
    );

    if (!overridePrompt) {
      setPromptInput("");
      setAttachments([]);
    }

    const now = Date.now();
    const userMsg: ChatMessage = {
      id: `u-${now}`,
      role: "user",
      content: displayPrompt,
      attachmentNames: activeFiles.length > 0 ? activeFiles.map((f) => f.name) : undefined,
      createdAt: now,
    };
    const assistantId = `a-${now + 1}`;
    const placeholder: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      thinking: "",
      isThinkingOpen: false,
      isStreaming: true,
      createdAt: now + 1,
      modelName: getModelShortName(targetModel),
    };

    const historyBefore = compactChatHistory(
      activeChat.messages,
      settings.contextSize,
      modelPrompt.length,
    );

    commitActiveThread((prev) => ({
      ...prev,
      title: prev.messages.length === 0 ? deriveChatTitle(displayPrompt) : prev.title,
      modelId: targetModel.id,
      updatedAt: now,
      messages: [...prev.messages, userMsg, placeholder],
    }));

    setGenerating(true);
    setLiveTokPerSec(0);

    const controller = new AbortController();
    abortGenRef.current = controller;

    const useThinking = Boolean(targetModel.supportsThinking) && thinkingEnabled;
    const effectiveMaxTokens = useThinking
      ? Math.max(settings.maxTokens, 1536)
      : settings.maxTokens;
    const activeSystemPrompt = useThinking
      ? `${SYSTEM_PROMPT} Keep your internal thinking brief (2 to 4 concise sentences) before writing a clear final answer.`
      : SYSTEM_PROMPT;

    try {
      const result = await engineRef.current!.generateReply({
        messages: [
          { role: "system", content: activeSystemPrompt },
          ...historyBefore.map((m) => ({ role: m.role, content: m.content })),
          { role: "user", content: modelPrompt },
        ],
        enableThinking: useThinking,
        maxTokens: effectiveMaxTokens,
        temperature: settings.temperature,
        abortSignal: controller.signal,
        onToken: (update) => {
          setLiveTokPerSec(update.liveTokPerSec);
          commitActiveThread((prev) => ({
            ...prev,
            updatedAt: Date.now(),
            messages: prev.messages.map((item) =>
              item.id === assistantId
                ? {
                    ...item,
                    content: update.text,
                    thinking: update.thinking,
                    thinkingTokenCount: update.thinkingTokenCount,
                    isThinkingOpen: update.isThinkingOpen,
                    isStreaming: true,
                  }
                : item,
            ),
          }));
        },
      });

      commitActiveThread((prev) => ({
        ...prev,
        updatedAt: Date.now(),
        messages: prev.messages.map((item) =>
          item.id === assistantId
            ? {
                ...item,
                content:
                  result.text ||
                  (result.aborted ? "(Stopped)" : "No response generated. Try asking again."),
                thinking: result.thinking,
                thinkingTokenCount: result.thinkingTokenCount,
                isThinkingOpen: false,
                isStreaming: false,
                tokenCount: result.tokenCount,
                tokensPerSecond: result.tokensPerSecond,
              }
            : item,
        ),
      }));
      setLiveTokPerSec(result.tokensPerSecond);
    } catch (error) {
      if (!controller.signal.aborted) {
        const message =
          error instanceof Error ? error.message : "Something went wrong while generating a reply.";
        setRuntimeError(message);
        commitActiveThread((prev) => ({
          ...prev,
          messages: prev.messages.filter((item) => item.id !== assistantId),
        }));
      }
    } finally {
      setGenerating(false);
    }
  }

  const voice = useVoiceSession({
    active: voiceActive,
    onRunVoiceTurn: handleRunVoiceTurn,
  });

  function handleEndVoice() {
    setVoiceActive(false);
    setVoiceSettingsOpen(false);
  }

  const progressPct =
    loadProgress && loadProgress.total > 0
      ? Math.min(100, Math.round((loadProgress.loaded / loadProgress.total) * 100))
      : 0;

  const isEmptyChat = activeChat.messages.length === 0;
  const isDark = getEffectiveDark(theme);
  const currentModel = loadedModel ?? selectedModel;
  const activePickerLabel = getModelShortName(currentModel);
  const currentSupportsThinking = Boolean(currentModel.supportsThinking);
  const canSend = promptInput.trim().length > 0 || attachments.length > 0;

  return (
    <div
      className="app-shell"
      data-sidebar-open={sidebarOpen ? "true" : "false"}
    >
      <div
        className="sidebar-backdrop"
        hidden={!sidebarOpen}
        onClick={() => setSidebarOpen(false)}
      />

      <Sidebar
        chats={chats}
        activeChatId={activeChat.id}
        onNewChat={handleNewChat}
        onSelectChat={handleSelectChat}
        onRenameChat={handleRenameChat}
        onDeleteChat={handleRequestDeleteChat}
        onOpenSettings={() => {
          setSettingsOpen(true);
          if (isMobileViewport()) setSidebarOpen(false);
        }}
        onCloseSidebar={() => setSidebarOpen(false)}
      />

      <div className="main-column">
        <div className="fm-top-banner" role="region" aria-label="Announcement">
          <a
            className="fm-banner-link"
            href={FOREVER_MAGNET_URL}
            target="_blank"
            rel="noopener noreferrer"
          >
            <span>All models are stored permanently on Solana via Forever Magnet</span>
            <span className="fm-banner-host">
              forevermagnet.sol.site
              <ArrowUpRightIcon size={12} />
            </span>
          </a>
        </div>

        <header className="top-bar">
          <div className="top-bar-left">
            <button
              type="button"
              className="icon-btn sidebar-open-btn"
              title="Open sidebar"
              aria-label="Open sidebar"
              onClick={() => setSidebarOpen(true)}
            >
              <PanelLeftIcon size={19} />
            </button>
            <button
              type="button"
              className="icon-btn sidebar-open-btn new-chat-top-btn"
              title="New chat"
              aria-label="New chat"
              onClick={handleNewChat}
            >
              <SquarePenIcon size={19} />
            </button>

            <div className="model-picker-wrap">
              <button
                type="button"
                className="model-picker-btn"
                data-model-picker-trigger="true"
                aria-expanded={modelPopoverOpen}
                aria-haspopup="dialog"
                aria-label="Choose model"
                onClick={() => setModelPopoverOpen((prev) => !prev)}
              >
                <span className="model-name">{activePickerLabel}</span>
                {loadingModelId ? (
                  <span className="model-dot loading" aria-label="Loading" />
                ) : loadedModel ? (
                  <span className="model-dot ready" aria-label="Loaded" />
                ) : null}
                <ChevronDownIcon size={15} className="model-picker-chevron" />
              </button>

              <ModelPopover
                open={modelPopoverOpen}
                onClose={() => setModelPopoverOpen(false)}
                verifiedModels={verified}
                communityModels={community}
                directModel={directModel}
                selectedModelId={selectedModel.id}
                loadedModelId={loadedModelId}
                loadingModelId={loadingModelId}
                loadProgressPct={progressPct}
                gateway={settings.primaryGateway}
                boardStatus={boardStatus}
                syncingBoard={syncingBoard}
                onSyncBoard={() => void runBoardSync()}
                onSelectAndLoad={(model) => requestLoadModel(model)}
                onSelectDirectSig={handleSelectDirectSig}
              />
            </div>
          </div>

          <div className="top-bar-right">
            {voiceActive ? (
              <div className="voice-settings-wrap">
                <button
                  type="button"
                  className="icon-btn"
                  data-voice-settings-trigger="true"
                  data-testid="btn-voice-settings"
                  aria-expanded={voiceSettingsOpen}
                  aria-haspopup="dialog"
                  title="Voice settings"
                  aria-label="Voice settings"
                  onClick={() => setVoiceSettingsOpen((prev) => !prev)}
                >
                  <SlidersIcon size={17} />
                </button>
                <VoiceSettingsPopover
                  open={voiceSettingsOpen}
                  mode={voice.mode}
                  neuralVoice={voice.neuralVoice}
                  phase={voice.phase}
                  metricsText={voice.metricsText}
                  onChangeMode={(nextMode) => voice.setMode(nextMode)}
                  onChangeNeuralVoice={(nextVoice) => voice.setNeuralVoice(nextVoice)}
                  onSampleVoice={() => void voice.sampleVoice()}
                  onClose={() => setVoiceSettingsOpen(false)}
                />
              </div>
            ) : null}
            <button
              type="button"
              className="icon-btn"
              data-testid="btn-open-help"
              title="How weights.sol works"
              aria-label="How weights.sol works"
              onClick={() => setHelpOpen(true)}
            >
              <HelpCircleIcon size={18} />
            </button>
            <button
              type="button"
              className="icon-btn"
              title={isDark ? "Switch to light mode" : "Switch to dark mode"}
              aria-label={isDark ? "Switch to light mode" : "Switch to dark mode"}
              onClick={() => setTheme(isDark ? "light" : "dark")}
            >
              {isDark ? <SunIcon size={18} /> : <MoonIcon size={18} />}
            </button>
          </div>
        </header>

        {loadingModelId && loadProgress ? (
          <div className="load-strip" role="status" aria-live="polite">
            <div className="load-strip-inner">
              <div className="load-strip-row">
                <span className="load-strip-text">{loadProgress.message}</span>
                <div className="load-strip-right">
                  {loadProgress.total > 0 ? (
                    <span className="load-strip-meta">
                      {formatBytes(loadProgress.loaded)} / {formatBytes(loadProgress.total)} (
                      {progressPct}%)
                    </span>
                  ) : null}
                  <button
                    type="button"
                    className="load-cancel-btn"
                    onClick={handleCancelLoad}
                  >
                    Cancel
                  </button>
                </div>
              </div>
              <div className="load-progress-track">
                <div
                  className="load-progress-fill"
                  style={{ width: `${Math.max(4, progressPct)}%` }}
                />
              </div>
            </div>
          </div>
        ) : null}

        {runtimeError ? (
          <div className="error-strip" role="alert">
            <span>{runtimeError}</span>
            <button
              type="button"
              className="icon-btn icon-btn-sm"
              aria-label="Dismiss error"
              onClick={() => setRuntimeError(null)}
            >
              <CloseIcon size={14} />
            </button>
          </div>
        ) : null}

        <main ref={viewportRef} className="chat-viewport scroller">
          {isEmptyChat && !voiceActive ? (
            <section className="empty-state" aria-label="Welcome">
              <div className="hero-mark" aria-hidden="true">
                <WeightsMarkIcon size={54} />
              </div>
              <h1 className="hero-heading">What can I help with?</h1>
              <p className="hero-subtitle">
                {SITE_DOMAIN} · Permanent on-chain open weights
              </p>
            </section>
          ) : (
            <section className="thread-view" aria-label="Conversation">
              {(() => {
                const items: React.ReactNode[] = [];
                let lastAssistantModel: string | undefined;
                for (let i = 0; i < activeChat.messages.length; i += 1) {
                  const msg = activeChat.messages[i];
                  const nextMsg = activeChat.messages[i + 1];
                  if (
                    msg.role === "user" &&
                    nextMsg?.role === "assistant" &&
                    nextMsg.modelName &&
                    lastAssistantModel &&
                    nextMsg.modelName !== lastAssistantModel
                  ) {
                    items.push(
                      <div
                        key={`switch-${nextMsg.id}`}
                        className="model-switch-divider"
                        role="separator"
                        aria-label={`Switched to ${nextMsg.modelName}`}
                      >
                        <span>Switched to {nextMsg.modelName}</span>
                      </div>,
                    );
                  } else if (
                    msg.role === "assistant" &&
                    msg.modelName &&
                    lastAssistantModel &&
                    msg.modelName !== lastAssistantModel &&
                    activeChat.messages[i - 1]?.role !== "user"
                  ) {
                    items.push(
                      <div
                        key={`switch-${msg.id}`}
                        className="model-switch-divider"
                        role="separator"
                        aria-label={`Switched to ${msg.modelName}`}
                      >
                        <span>Switched to {msg.modelName}</span>
                      </div>,
                    );
                  }
                  items.push(<MessageView key={msg.id} message={msg} />);
                  if (msg.role === "assistant" && msg.modelName) {
                    lastAssistantModel = msg.modelName;
                  }
                }
                const currentModelName = selectedModel ? getModelShortName(selectedModel) : undefined;
                if (
                  !generating &&
                  lastAssistantModel &&
                  currentModelName &&
                  currentModelName !== lastAssistantModel
                ) {
                  items.push(
                    <div
                      key={`switch-live-${currentModelName}`}
                      className="model-switch-divider"
                      role="separator"
                      aria-label={`Switched to ${currentModelName}`}
                    >
                      <span>Switched to {currentModelName}</span>
                    </div>,
                  );
                }
                return items;
              })()}
            </section>
          )}
        </main>

        <div className="composer-shell" data-centered={isEmptyChat && !voiceActive ? "true" : "false"}>
          {voiceActive ? (
            <VoiceOrbDock
              phase={voice.phase}
              muted={voice.muted}
              orbLevel={voice.orbLevel}
              mode={voice.mode}
              loadProgress={voice.loadProgress}
              interimText={voice.interimText}
              voiceError={voice.voiceError}
              speechDetected={voice.speechDetected}
              onOrbClick={voice.handleOrbClick}
              onSwitchToNeural={() => voice.setMode("neural")}
            />
          ) : null}

          <form
            className="composer-card"
            onSubmit={(event) => {
              event.preventDefault();
              if (voiceActive) {
                const typed = promptInput.trim();
                if (typed) {
                  setPromptInput("");
                  voice.submitTypedVoicePrompt(typed);
                }
                return;
              }
              void handleSendPrompt();
            }}
          >
            {attachments.length > 0 ? (
              <div className="attachment-list" aria-label="Attached files">
                {attachments.map((file) => (
                  <span key={file.id} className="attachment-chip">
                    <FileTextIcon size={13} />
                    <span className="attachment-name">{file.name}</span>
                    <button
                      type="button"
                      className="attachment-remove"
                      title={`Remove ${file.name}`}
                      aria-label={`Remove ${file.name}`}
                      onClick={() => handleRemoveAttachment(file.id)}
                    >
                      <CloseIcon size={12} />
                    </button>
                  </span>
                ))}
              </div>
            ) : null}

            <input
              ref={fileInputRef}
              type="file"
              className="visually-hidden"
              multiple
              accept={ACCEPTED_FILE_INPUT}
              aria-label="Attach text or code file"
              onChange={(event) => void handleAttachFiles(event.target.files)}
            />

            <div className="composer-row">
              <button
                type="button"
                className="composer-icon-btn composer-attach-btn"
                title="Attach text or code file"
                aria-label="Attach text or code file"
                onClick={() => fileInputRef.current?.click()}
              >
                <PlusIcon size={18} />
              </button>

              <div className="growable-textarea" data-replicated-value={promptInput}>
                <label htmlFor="prompt-input" className="visually-hidden">
                  Ask anything
                </label>
                <textarea
                  ref={textareaRef}
                  id="prompt-input"
                  className="prompt-input"
                  rows={1}
                  value={promptInput}
                  onChange={(event) => setPromptInput(event.target.value)}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey) {
                      event.preventDefault();
                      if (voiceActive) {
                        const typed = promptInput.trim();
                        if (typed) {
                          setPromptInput("");
                          voice.submitTypedVoicePrompt(typed);
                        }
                        return;
                      }
                      void handleSendPrompt();
                    }
                  }}
                  placeholder={voiceActive ? "Type" : "Ask anything"}
                  autoComplete="off"
                  spellCheck
                />
              </div>

              <div className="composer-tools-right">
                {!voiceActive && currentSupportsThinking ? (
                  <button
                    type="button"
                    className="composer-chip"
                    data-active={thinkingEnabled ? "true" : "false"}
                    aria-pressed={thinkingEnabled}
                    title={
                      thinkingEnabled
                        ? "Thinking mode is on (click to turn off)"
                        : "Turn on step-by-step thinking"
                    }
                    onClick={() => setThinkingEnabled((prev) => !prev)}
                  >
                    <LightbulbIcon size={14} />
                    <span>{thinkingEnabled ? "Thinking: On" : "Thinking"}</span>
                  </button>
                ) : null}

                {generating && liveTokPerSec > 0 ? (
                  <span className="live-speed-badge">{liveTokPerSec.toFixed(1)} tok/s</span>
                ) : null}

                {voiceActive ? (
                  <>
                    <button
                      type="button"
                      className="composer-icon-btn voice-mic-toggle"
                      data-muted={voice.muted ? "true" : "false"}
                      title={voice.muted ? "Turn on microphone" : "Turn off microphone"}
                      aria-label={voice.muted ? "Turn on microphone" : "Turn off microphone"}
                      onClick={voice.toggleMute}
                    >
                      {voice.muted ? <MicOffIcon size={16} /> : <MicIcon size={16} />}
                    </button>
                    {canSend ? (
                      <button
                        type="submit"
                        className="send-btn"
                        disabled={Boolean(loadingModelId) || generating}
                        title="Send message"
                        aria-label="Send message"
                      >
                        <ArrowUpIcon size={17} />
                      </button>
                    ) : null}
                    <button
                      type="button"
                      className="send-btn voice-end-circle-btn"
                      data-testid="btn-end-voice"
                      title="End voice"
                      aria-label="End voice"
                      onClick={handleEndVoice}
                    >
                      <CloseIcon size={16} />
                    </button>
                  </>
                ) : (
                  <>
                    {speechCtor && !generating ? (
                      <button
                        type="button"
                        className="composer-icon-btn mic-btn"
                        data-recording={dictating ? "true" : "false"}
                        aria-pressed={dictating}
                        title={dictating ? "Stop voice dictation" : "Dictate"}
                        aria-label={dictating ? "Stop voice dictation" : "Dictate"}
                        onClick={handleToggleDictation}
                      >
                        <MicIcon size={16} />
                      </button>
                    ) : null}

                    {generating ? (
                      <button
                        type="button"
                        className="send-btn"
                        title="Stop generating"
                        aria-label="Stop generating"
                        onClick={handleStopGeneration}
                      >
                        <StopSquareIcon size={13} />
                      </button>
                    ) : canSend ? (
                      <>
                        <button
                          type="button"
                          className="composer-icon-btn"
                          title="Start Voice"
                          aria-label="Start Voice"
                          data-testid="btn-open-voice"
                          onClick={() => setVoiceActive(true)}
                        >
                          <AudioLinesIcon size={16} />
                        </button>
                        <button
                          type="submit"
                          className="send-btn"
                          disabled={Boolean(loadingModelId)}
                          title="Send message"
                          aria-label="Send message"
                        >
                          <ArrowUpIcon size={17} />
                        </button>
                      </>
                    ) : (
                      <button
                        type="button"
                        className="send-btn voice-primary-btn"
                        disabled={Boolean(loadingModelId)}
                        title="Start Voice"
                        aria-label="Start Voice"
                        data-testid="btn-open-voice"
                        onClick={() => setVoiceActive(true)}
                      >
                        <AudioLinesIcon size={17} />
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          </form>

          {isEmptyChat && !voiceActive ? (
            <div className="suggestion-pills" aria-label="Suggested prompts">
              {STARTER_CHIPS.map((chip) => (
                <button
                  key={chip.id}
                  type="button"
                  className="suggestion-pill"
                  disabled={Boolean(loadingModelId) || generating}
                  onClick={() => void handleSendPrompt(chip.prompt)}
                >
                  {chip.icon === "sparkle" ? <SparkleIcon size={15} /> : null}
                  {chip.icon === "code" ? <CodeIcon size={15} /> : null}
                  {chip.icon === "compass" ? <CompassIcon size={15} /> : null}
                  <span>{chip.label}</span>
                </button>
              ))}
            </div>
          ) : null}

          <p className="composer-disclaimer">
            Runs locally on your device. Open weights indexed on{" "}
            <a href={FOREVER_MAGNET_URL} target="_blank" rel="noopener noreferrer">
              Forever Magnet
            </a>{" "}
            and stored on Solana via{" "}
            <a href={IQLABS_URL} target="_blank" rel="noopener noreferrer">
              IQLabs
            </a>
            .
          </p>
        </div>
      </div>

      <OomModal
        model={pendingOomModel}
        onCancel={() => setPendingOomModel(null)}
        onConfirm={(model) => {
          setPendingOomModel(null);
          requestLoadModel(model, true);
        }}
      />

      <DeleteChatModal
        chat={pendingDeleteChat}
        onCancel={() => setPendingDeleteChat(null)}
        onConfirm={(chat) => handleConfirmDeleteChat(chat.id)}
      />

      <HowItWorksModal open={helpOpen} onClose={() => setHelpOpen(false)} />

      <SettingsModal
        open={settingsOpen}
        settings={settings}
        onClose={() => setSettingsOpen(false)}
        onSave={(next) => {
          setSettings(next);
          void runBoardSync(next);
        }}
      />
    </div>
  );
}

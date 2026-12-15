import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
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
  PanelLeftIcon,
  PlusIcon,
  SlidersIcon,
  SparkleIcon,
  SquarePenIcon,
  StopSquareIcon,
  WeightsMarkIcon,
} from "./components/Icons.tsx";
import { DeleteChatModal } from "./components/DeleteChatModal.tsx";
import { DictationBar } from "./components/DictationBar.tsx";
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
  DEFAULT_MAX_TOKENS_THINKING,
  FOREVER_MAGNET_URL,
  IQLABS_URL,
  MOBILE_SAFE_MAX_BYTES,
  SDXS_IMAGE_MODEL,
  SITE_DOMAIN,
  VERIFIED_MODELS,
  VOICE_TTS_MODELS,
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
  createDirectSigModel,
  formatBytes,
  getModelShortName,
  isLoopbackHost,
  mergeCatalogWithBoard,
  parseDeepLinkModel,
  resolveModelUrl,
  syncForeverMagnetBoard,
} from "./forever-magnet.ts";
import type {
  AppMode,
  ChatMessage,
  ChatThread,
  ImageBackend,
  ModelEntry,
  VoiceTtsModelId,
} from "./types.ts";
import { cleanTextForVoice } from "./voice-engine.ts";
import { neuralVoiceRuntime } from "./voice-tts-engine.ts";
import { BrowserWeightEngine, type LoadProgressEvent } from "./wllama-engine.ts";

const ImageStudio = lazy(() => import("./components/ImageStudio.tsx"));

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

function isMobileViewport(): boolean {
  return typeof window !== "undefined" && window.innerWidth <= 820;
}

export function App() {
  const engineRef = useRef<BrowserWeightEngine | null>(null);
  const abortLoadRef = useRef<AbortController | null>(null);
  const abortGenRef = useRef<AbortController | null>(null);
  const abortBoardRef = useRef<AbortController | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const stickToBottomRef = useRef(true);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const [showScrollDown, setShowScrollDown] = useState(false);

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
  const [appMode, setAppMode] = useState<AppMode>(() =>
    typeof window !== "undefined" &&
    new URLSearchParams(window.location.search).get("mode")?.toLowerCase() === "image"
      ? "image"
      : "chat",
  );
  const [imageStudioMounted, setImageStudioMounted] = useState<boolean>(() => appMode === "image");
  const [voiceModelId, setVoiceModelId] = useState<VoiceTtsModelId>("kokoro-82m-q8");
  const [voicePresetId, setVoicePresetId] = useState<string>(VOICE_TTS_MODELS[0].voices[0].id);
  const [voiceSpeed, setVoiceSpeed] = useState<number>(1.0);
  const [speakingMessageId, setSpeakingMessageId] = useState<string | null>(null);
  const speakMessageAbortRef = useRef<AbortController | null>(null);
  const [imageStatus, setImageStatus] = useState<{
    readonly loaded: boolean;
    readonly loading: boolean;
    readonly generating: boolean;
    readonly backend: ImageBackend | null;
  }>({ loaded: false, loading: false, generating: false, backend: null });
  const unloadImageEngineRef = useRef<(() => Promise<void>) | null>(null);
  const [modelPopoverOpen, setModelPopoverOpen] = useState(false);
  const [thinkingEnabled, setThinkingEnabled] = useState(false);

  const [chats, setChats] = useState<ChatThread[]>(() => loadSavedChats());
  const chatsRef = useRef(chats);
  chatsRef.current = chats;
  const saveTimerRef = useRef<number | null>(null);
  const [activeChat, setActiveChat] = useState<ChatThread>(() => createChatThread());
  const activeChatRef = useRef(activeChat);
  activeChatRef.current = activeChat;

  const [promptInput, setPromptInput] = useState("");
  const [attachments, setAttachments] = useState<TextAttachment[]>([]);
  const [dictating, setDictating] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [liveTokPerSec, setLiveTokPerSec] = useState(0);

  const canDictate = useMemo(
    () => typeof navigator !== "undefined" && Boolean(navigator.mediaDevices?.getUserMedia),
    [],
  );
  const canVoiceMode = useMemo(() => typeof window !== "undefined", []);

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
    if (!generating) {
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
        saveTimerRef.current = null;
      }
      saveChats(chats);
      return;
    }
    if (saveTimerRef.current === null) {
      saveTimerRef.current = window.setTimeout(() => {
        saveTimerRef.current = null;
        saveChats(chatsRef.current);
      }, 400);
    }
  }, [chats, generating]);

  useEffect(() => {
    const flushPendingSave = () => {
      if (saveTimerRef.current !== null) {
        window.clearTimeout(saveTimerRef.current);
        saveTimerRef.current = null;
        saveChats(chatsRef.current);
      }
    };
    window.addEventListener("pagehide", flushPendingSave);
    window.addEventListener("beforeunload", flushPendingSave);
    return () => {
      window.removeEventListener("pagehide", flushPendingSave);
      window.removeEventListener("beforeunload", flushPendingSave);
      flushPendingSave();
    };
  }, []);

  useEffect(() => {
    saveSettings(settings);
  }, [settings]);

  async function runBoardSync(overrideSettings?: AppSettings) {
    abortBoardRef.current?.abort();
    const controller = new AbortController();
    abortBoardRef.current = controller;
    const active = overrideSettings ?? settings;
    setSyncingBoard(true);
    try {
      const result = await syncForeverMagnetBoard({
        gateways: [active.primaryGateway, active.fallbackGateway],
        boardPda: BOARD_PDA,
        signal: controller.signal,
      });
      if (controller.signal.aborted) return;
      setBoardModels(result.models);
      if (result.error) {
        setBoardStatus(result.error);
      } else {
        setBoardStatus(
          `Synced ${result.totalSignatures} entries (${result.models.length} .gguf).`,
        );
      }
    } catch {
      if (controller.signal.aborted) return;
      setBoardStatus("Board sync offline. Verified catalog ready.");
    } finally {
      if (abortBoardRef.current === controller) {
        abortBoardRef.current = null;
        setSyncingBoard(false);
      }
    }
  }

  useEffect(() => {
    void runBoardSync();
    return () => {
      abortBoardRef.current?.abort();
      abortLoadRef.current?.abort();
      abortGenRef.current?.abort();
      speakMessageAbortRef.current?.abort();
      neuralVoiceRuntime.stopPlayback();
      void engineRef.current?.unload();
      void unloadImageEngineRef.current?.();
    };
  }, []);

  const registerImageUnload = useCallback((fn: (() => Promise<void>) | null) => {
    unloadImageEngineRef.current = fn;
  }, []);

  const handleBeforeLoadImageEngine = useCallback(async () => {
    abortGenRef.current?.abort();
    abortLoadRef.current?.abort();
    await engineRef.current?.unload();
    setLoadedModelId(null);
    setLoadingModelId(null);
    setLoadProgress(null);
  }, []);

  function handleSelectMode(next: AppMode) {
    setAppMode(next);
    if (next === "image") {
      setImageStudioMounted(true);
      setModelPopoverOpen(false);
      setVoiceActive(false);
      setVoiceSettingsOpen(false);
      setDictating(false);
    }
    if (isMobileViewport()) {
      setSidebarOpen(false);
    }
  }

  const handleToggleSpeakMessage = useCallback(
    (msg: ChatMessage) => {
      if (speakingMessageId === msg.id) {
        speakMessageAbortRef.current?.abort();
        speakMessageAbortRef.current = null;
        neuralVoiceRuntime.stopPlayback();
        setSpeakingMessageId(null);
        return;
      }
      speakMessageAbortRef.current?.abort();
      const controller = new AbortController();
      speakMessageAbortRef.current = controller;
      const clean = cleanTextForVoice(msg.content);
      if (!clean) return;
      setSpeakingMessageId(msg.id);
      void neuralVoiceRuntime
        .speakStreaming({
          text: clean,
          modelId: voiceModelId,
          voiceId: voicePresetId,
          speed: voiceSpeed,
          options: {
            primaryGateway: settings.primaryGateway,
            fallbackGateway: settings.fallbackGateway,
            preferLocal: isLocalPreview,
            strictSha256: settings.strictSha256,
          },
          signal: controller.signal,
        })
        .catch((err) => {
          if (!controller.signal.aborted) {
            setRuntimeError(err instanceof Error ? err.message : "Could not synthesize speech.");
          }
        })
        .finally(() => {
          if (speakMessageAbortRef.current === controller) {
            speakMessageAbortRef.current = null;
            setSpeakingMessageId(null);
          }
        });
    },
    [
      speakingMessageId,
      voiceModelId,
      voicePresetId,
      voiceSpeed,
      settings.primaryGateway,
      settings.fallbackGateway,
      settings.strictSha256,
      isLocalPreview,
    ],
  );

  function handleViewportScroll() {
    const el = viewportRef.current;
    if (!el) return;
    const distanceFromBottom = el.scrollHeight - el.scrollTop - el.clientHeight;
    stickToBottomRef.current = distanceFromBottom < 72;
    setShowScrollDown(distanceFromBottom > 140);
  }

  function scrollToBottom() {
    const el = viewportRef.current;
    if (!el) return;
    stickToBottomRef.current = true;
    setShowScrollDown(false);
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }

  useEffect(() => {
    const el = viewportRef.current;
    if (!el || activeChat.messages.length === 0) return;
    if (stickToBottomRef.current) {
      el.scrollTop = el.scrollHeight;
    }
  }, [activeChat.messages]);

  useEffect(() => {
    stickToBottomRef.current = true;
    setShowScrollDown(false);
  }, [activeChat.id]);

  function commitActiveThread(updater: (prev: ChatThread) => ChatThread) {
    setActiveChat((prev) => {
      const next = updater(prev);
      if (next.messages.length > 0) {
        setChats((prevChats) => upsertChatThread(prevChats, next));
      }
      return next;
    });
  }

  function preserveOrDropFailedMessage(assistantId: string) {
    commitActiveThread((prev) => ({
      ...prev,
      messages: prev.messages.flatMap((item) => {
        if (item.id !== assistantId) return [item];
        const hasPartial =
          item.content.trim().length > 0 ||
          Boolean(item.thinking && item.thinking.trim().length > 0);
        return hasPartial ? [{ ...item, isStreaming: false, isThinkingOpen: false }] : [];
      }),
    }));
  }

  async function performLoadModel(model: ModelEntry): Promise<boolean> {
    const candidates: Array<{ url: string; gateway: string }> = [];
    const pushCandidate = (url: string | null, gateway: string) => {
      if (url && !candidates.some((c) => c.url === url)) {
        candidates.push({ url, gateway });
      }
    };
    if (isLocalPreview) {
      pushCandidate(resolveModelUrl(model, settings.primaryGateway, true), settings.primaryGateway);
    }
    pushCandidate(resolveModelUrl(model, settings.primaryGateway, false), settings.primaryGateway);
    if (settings.fallbackGateway !== settings.primaryGateway) {
      pushCandidate(resolveModelUrl(model, settings.fallbackGateway, false), settings.fallbackGateway);
    }
    if (candidates.length === 0) {
      setRuntimeError(`No downloadable source is configured for ${getModelShortName(model)}.`);
      return false;
    }

    abortGenRef.current?.abort();
    abortLoadRef.current?.abort();
    await unloadImageEngineRef.current?.();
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

    let lastError: unknown = null;
    try {
      for (const candidate of candidates) {
        try {
          await engineRef.current.loadModel({
            modelKey: model.id,
            url: candidate.url,
            wasmGateway: candidate.gateway,
            expectedSha256: model.sha256,
            strictSha256: settings.strictSha256,
            nCtx: settings.contextSize,
            signal: controller.signal,
            onProgress: (event) => {
              if (!controller.signal.aborted) setLoadProgress(event);
            },
          });
          if (controller.signal.aborted) {
            if (!engineRef.current?.isLoaded()) {
              setLoadedModelId(null);
            }
            return false;
          }
          setLoadedModelId(model.id);
          setLoadProgress(null);
          return true;
        } catch (error) {
          if (controller.signal.aborted) {
            if (!engineRef.current?.isLoaded()) {
              setLoadedModelId(null);
            }
            return false;
          }
          lastError = error;
        }
      }
      if (!engineRef.current?.isLoaded()) {
        setLoadedModelId(null);
      }
      if (controller.signal.aborted) return false;
      setRuntimeError(
        lastError instanceof Error
          ? lastError.message
          : "Could not load model into browser memory.",
      );
      setLoadProgress(null);
      return false;
    } finally {
      if (abortLoadRef.current === controller) {
        abortLoadRef.current = null;
        setLoadingModelId(null);
      }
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
    const entry = createDirectSigModel(signature);
    setDirectModel(entry);
    setSelectedModelId(entry.id);
  }

  function handleNewChat() {
    setAppMode("chat");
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
    if (!canDictate) return;
    setRuntimeError(null);
    setDictating((prev) => !prev);
  }

  function handleDictationComplete(transcript: string, autoSend: boolean) {
    setDictating(false);
    const base = promptInput.trim();
    const combined = base ? `${base} ${transcript}` : transcript;
    if (autoSend) {
      setPromptInput("");
      void handleSendPrompt(combined);
    } else {
      setPromptInput(combined);
      window.setTimeout(() => textareaRef.current?.focus(), 20);
    }
  }

  function handleSelectChat(chatId: string) {
    const found = chats.find((c) => c.id === chatId);
    if (!found) return;
    setAppMode("chat");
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
    onStreamingText?: (partialReply: string) => void,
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
          onStreamingText?.(update.text);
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
      if (!engineRef.current?.isLoaded()) {
        setLoadedModelId(null);
      }
      preserveOrDropFailedMessage(assistantId);
      throw error;
    } finally {
      setGenerating(false);
    }
  }

  async function handleSendPrompt(overridePrompt?: string) {
    const text = (overridePrompt ?? promptInput).trim();
    const activeFiles = overridePrompt ? [] : attachments;
    if ((!text && activeFiles.length === 0) || generating) return;

    if (dictating) {
      setDictating(false);
    }

    setRuntimeError(null);
    stickToBottomRef.current = true;
    setShowScrollDown(false);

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
      ? Math.max(settings.maxTokens, DEFAULT_MAX_TOKENS_THINKING)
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
      const engineCrashed = !engineRef.current?.isLoaded();
      if (engineCrashed) {
        setLoadedModelId(null);
      }
      if (!controller.signal.aborted || engineCrashed) {
        const message =
          error instanceof Error ? error.message : "Something went wrong while generating a reply.";
        setRuntimeError(message);
      }
      preserveOrDropFailedMessage(assistantId);
    } finally {
      setGenerating(false);
    }
  }

  const voice = useVoiceSession({
    active: voiceActive,
    isLocalPreview,
    primaryGateway: settings.primaryGateway,
    fallbackGateway: settings.fallbackGateway,
    strictSha256: settings.strictSha256,
    ttsModelId: voiceModelId,
    voicePresetId,
    speed: voiceSpeed,
    onRunVoiceTurn: handleRunVoiceTurn,
  });

  function handleEndVoice() {
    setVoiceActive(false);
    setVoiceSettingsOpen(false);
  }

  function submitComposer() {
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

  function renderModelSwitchDivider(key: string, modelName: string) {
    return (
      <div
        key={key}
        className="model-switch-divider"
        role="separator"
        aria-label={`Switched to ${modelName}`}
      >
        <span>Switched to {modelName}</span>
      </div>
    );
  }

  const progressPct =
    loadProgress && loadProgress.total > 0
      ? Math.min(100, Math.round((loadProgress.loaded / loadProgress.total) * 100))
      : 0;

  const isEmptyChat = activeChat.messages.length === 0;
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
        appMode={appMode}
        onSelectMode={handleSelectMode}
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
            {appMode === "chat" ? (
              <>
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
                    onSelectAndLoad={requestLoadModel}
                    onSelectDirectSig={handleSelectDirectSig}
                  />
                </div>
              </>
            ) : (
              <div className="image-header-pill" data-testid="image-header-model">
                <span className="model-name">{SDXS_IMAGE_MODEL.shortName}</span>
                {imageStatus.loading || imageStatus.generating ? (
                  <span className="model-dot loading" aria-label="Working" />
                ) : imageStatus.loaded ? (
                  <span className="model-dot ready" aria-label="Loaded" />
                ) : null}
                {imageStatus.backend ? (
                  <span className="model-badge image-header-backend">
                    {imageStatus.backend === "webgpu" ? "WebGPU" : "WASM"}
                  </span>
                ) : null}
              </div>
            )}
          </div>

          <div className="top-bar-right">
            <div
              className="segmented-control mode-switch"
              role="tablist"
              aria-label="App mode"
              data-testid="mode-switch"
            >
              <button
                type="button"
                role="tab"
                className="seg-btn"
                aria-selected={appMode === "chat"}
                data-active={appMode === "chat" ? "true" : "false"}
                data-testid="mode-btn-chat"
                onClick={() => handleSelectMode("chat")}
              >
                Chat
              </button>
              <button
                type="button"
                role="tab"
                className="seg-btn"
                aria-selected={appMode === "image"}
                data-active={appMode === "image" ? "true" : "false"}
                data-testid="mode-btn-image"
                onClick={() => handleSelectMode("image")}
              >
                Image
              </button>
            </div>

            {appMode === "chat" && voiceActive ? (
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
                  engineMode={voice.engineMode}
                  ttsModelId={voiceModelId}
                  voicePresetId={voicePresetId}
                  speed={voiceSpeed}
                  voices={voice.availableVoices}
                  selectedVoiceUri={voice.selectedVoiceUri}
                  phase={voice.phase}
                  lastMetrics={voice.lastMetrics}
                  onChangeEngineMode={voice.setEngineMode}
                  onChangeTtsModelId={setVoiceModelId}
                  onChangeVoicePresetId={setVoicePresetId}
                  onChangeSpeed={setVoiceSpeed}
                  onChangeVoiceUri={voice.setSelectedVoiceUri}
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
          </div>
        </header>

        <div className="chat-mode-shell" hidden={appMode !== "chat"}>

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

        <main
          ref={viewportRef}
          className="chat-viewport scroller"
          onScroll={handleViewportScroll}
        >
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
                    items.push(renderModelSwitchDivider(`switch-${nextMsg.id}`, nextMsg.modelName));
                  } else if (
                    msg.role === "assistant" &&
                    msg.modelName &&
                    lastAssistantModel &&
                    msg.modelName !== lastAssistantModel &&
                    activeChat.messages[i - 1]?.role !== "user"
                  ) {
                    items.push(renderModelSwitchDivider(`switch-${msg.id}`, msg.modelName));
                  }
                  items.push(
                    <MessageView
                      key={msg.id}
                      message={msg}
                      isSpeaking={speakingMessageId === msg.id}
                      onToggleSpeak={handleToggleSpeakMessage}
                    />,
                  );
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
                    renderModelSwitchDivider(`switch-live-${currentModelName}`, currentModelName),
                  );
                }
                return items;
              })()}
            </section>
          )}
        </main>

        <div
          className="composer-shell"
          data-centered={appMode === "chat" && isEmptyChat && !voiceActive ? "true" : "false"}
        >
          {showScrollDown && !isEmptyChat && !voiceActive ? (
            <button
              type="button"
              className="scroll-bottom-btn"
              title="Scroll to bottom"
              aria-label="Scroll to bottom"
              onClick={scrollToBottom}
            >
              <ChevronDownIcon size={17} />
            </button>
          ) : null}

          {voiceActive ? (
            <VoiceOrbDock
              phase={voice.phase}
              muted={voice.muted}
              orbLevel={voice.orbLevel}
              interimText={voice.interimText}
              voiceError={voice.voiceError}
              loadProgress={voice.loadProgress}
              onOrbClick={voice.handleOrbClick}
            />
          ) : null}

          <form
            className="composer-card"
            onSubmit={(event) => {
              event.preventDefault();
              submitComposer();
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

            {dictating && !voiceActive ? (
              <DictationBar
                isLocalPreview={isLocalPreview}
                primaryGateway={settings.primaryGateway}
                fallbackGateway={settings.fallbackGateway}
                strictSha256={settings.strictSha256}
                onCancel={() => setDictating(false)}
                onComplete={handleDictationComplete}
                onError={setRuntimeError}
              />
            ) : (
            <div className="composer-row">
              <button
                type="button"
                className="composer-icon-btn composer-attach-btn"
                title="Attach text or code file"
                aria-label="Attach text or code file"
                onClick={() => fileInputRef.current?.click()}
              >
                <PlusIcon size={20} />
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
                      submitComposer();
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
                      {voice.muted ? <MicOffIcon size={19} /> : <MicIcon size={19} />}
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
                    {canDictate && !generating ? (
                      <button
                        type="button"
                        className="composer-icon-btn mic-btn"
                        data-testid="btn-start-dictate"
                        title="Dictate"
                        aria-label="Dictate"
                        onClick={handleToggleDictation}
                      >
                        <MicIcon size={19} />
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
                      <button
                        type="submit"
                        className="send-btn"
                        disabled={Boolean(loadingModelId)}
                        title="Send message"
                        aria-label="Send message"
                      >
                        <ArrowUpIcon size={17} />
                      </button>
                    ) : canVoiceMode ? (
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
                    ) : (
                      <button
                        type="submit"
                        className="send-btn"
                        data-empty="true"
                        disabled
                        title="Send message"
                        aria-label="Send message"
                      >
                        <ArrowUpIcon size={17} />
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
            )}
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

        {imageStudioMounted ? (
          <Suspense
            fallback={
              <div className="image-studio-loading" hidden={appMode !== "image"}>
                <span className="thinking-orb" aria-hidden="true" />
                <span>Loading Image Studio...</span>
              </div>
            }
          >
            <ImageStudio
              visible={appMode === "image"}
              isLocalPreview={isLocalPreview}
              primaryGateway={settings.primaryGateway}
              fallbackGateway={settings.fallbackGateway}
              solanaRpcUrl={settings.solanaRpcUrl}
              strictSha256={settings.strictSha256}
              onBeforeLoadEngine={handleBeforeLoadImageEngine}
              registerUnload={registerImageUnload}
              onStatusChange={setImageStatus}
            />
          </Suspense>
        ) : null}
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

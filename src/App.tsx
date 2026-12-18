import { Suspense, lazy, useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  ACCEPTED_FILE_INPUT,
  buildPromptWithAttachments,
  compactChatHistory,
  detectInlineToolIntent,
  isAcceptedImageFile,
  isAcceptedTextFilename,
  readImageFileAttachment,
  type ImageAttachment,
  type TextAttachment,
} from "./attachments.ts";
import {
  ArrowUpIcon,
  ArrowUpRightIcon,
  AudioLinesIcon,
  CameraIcon,
  CameraOffIcon,
  CheckIcon,
  ChevronDownIcon,
  CloseIcon,
  CodeIcon,
  CopyIcon,
  FileTextIcon,
  HelpCircleIcon,
  ImageIcon,
  LightbulbIcon,
  MicIcon,
  MicOffIcon,
  MusicIcon,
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
  LFM2_VL_MODEL,
  LOCAL_BENCHMARK_MODELS,
  MOBILE_SAFE_MAX_BYTES,
  MUSICGEN_SMALL_MODEL,
  POCKET_TTS_CLONE_MODEL,
  REALESRGAN_UPSCALER_MODEL,
  SDXS_FULL_VAE_ASSET,
  SDXS_IMAGE_MODEL,
  SD_TURBO_IMAGE_MODEL,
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
  getHttpStatusFromError,
  getModelShortName,
  isLoopbackHost,
  isValidSignature,
  mergeCatalogWithBoard,
  parseDeepLinkModel,
  pickCandidateError,
  resolveDirectManifestModel,
  resolveModelUrl,
  supportsBinaryMediaGateway,
  syncForeverMagnetBoard,
} from "./forever-magnet.ts";
import { ModelInvalidHeaderError } from "./gguf-verify.ts";
import type {
  ChatMessage,
  ChatThread,
  ComposerTool,
  GeneratedAudioPayload,
  GeneratedImagePayload,
  ImageVaeQuality,
  InscribedMediaRecord,
  ModelEntry,
  VoiceTtsModelId,
} from "./types.ts";
import { cleanTextForVoice } from "./voice-engine.ts";
import { neuralVoiceRuntime } from "./voice-tts-engine.ts";
import {
  pocketTtsEngine,
  stopPocketPlayback,
  unloadPocketTts,
} from "./pocket-tts-engine.ts";
import { musicRuntime } from "./music-engine.ts";
import { captureVideoFrameToDataUrl, visionRuntime } from "./vision-engine.ts";
import {
  BrowserWeightEngine,
  isLocalModelRuntimeError,
  type LoadProgressEvent,
} from "./wllama-engine.ts";

const InscribeModal = lazy(() => import("./components/InscribeModal.tsx"));

const SYSTEM_PROMPT =
  "You are a helpful, clear, and concise AI assistant running locally in the user's browser.";

const VOICE_SYSTEM_PROMPT =
  "You are a helpful, natural AI voice assistant running locally in the user's browser. Reply clearly in 1 to 3 short spoken sentences with no markdown, code blocks, or bullet lists.";

const STARTER_CHIPS = [
  {
    id: "solana",
    label: "Explain Solana in 1 sentence",
    prompt: "Explain Solana in 1 sentence.",
    tool: "chat" as const,
    icon: "sparkle" as const,
  },
  {
    id: "image",
    label: "Create an image",
    prompt: "a cute cyberpunk Shiba Inu wearing glowing neon sunglasses, digital art",
    tool: "image" as const,
    icon: "image" as const,
  },
  {
    id: "music",
    label: "Make a lo-fi beat",
    prompt: "chill lo-fi hip hop beat with dusty vinyl crackle and warm rhodes chords",
    tool: "music" as const,
    icon: "music" as const,
  },
  {
    id: "html",
    label: "Build an HTML counter",
    prompt: "Write a tiny self-contained HTML counter widget inside one ```html``` code block.",
    tool: "chat" as const,
    icon: "code" as const,
  },
];

const MUSIC_DURATIONS = [5, 8, 12] as const;

function randomMediaSeed(): number {
  if (typeof crypto !== "undefined" && typeof crypto.getRandomValues === "function") {
    const buf = new Uint32Array(1);
    crypto.getRandomValues(buf);
    return (buf[0] & 0x7fffffff) || 1;
  }
  return Math.max(1, Math.floor(Math.random() * 0x7fffffff));
}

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

  const baseVerifiedModels = useMemo(
    () => (isLocalPreview ? [...VERIFIED_MODELS, ...LOCAL_BENCHMARK_MODELS] : VERIFIED_MODELS),
    [isLocalPreview],
  );

  const { verified, community } = useMemo(
    () => mergeCatalogWithBoard(baseVerifiedModels, boardModels),
    [baseVerifiedModels, boardModels],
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
  const [composerTool, setComposerTool] = useState<ComposerTool>(() => {
    if (typeof window === "undefined") return "chat";
    const m = new URLSearchParams(window.location.search).get("mode")?.toLowerCase();
    if (m === "image") return "image";
    if (m === "music") return "music";
    return "chat";
  });
  const [plusMenuOpen, setPlusMenuOpen] = useState(false);
  const plusMenuRef = useRef<HTMLDivElement | null>(null);
  const fullVaeAvailable =
    isValidSignature(SDXS_FULL_VAE_ASSET.sourceSig?.trim() ?? "") ||
    Boolean(isLocalPreview && SDXS_FULL_VAE_ASSET.localPath.trim());
  const upscalerAvailable =
    isValidSignature(REALESRGAN_UPSCALER_MODEL.model.sourceSig?.trim() ?? "") ||
    Boolean(isLocalPreview && REALESRGAN_UPSCALER_MODEL.model.localPath.trim());
  const [imageVaeQuality, setImageVaeQuality] = useState<ImageVaeQuality>(() => {
    if (!fullVaeAvailable) return "fast";
    const hasWebGpu = typeof navigator !== "undefined" && "gpu" in navigator;
    const isLowMemMobile =
      isMobileViewport() ||
      (typeof navigator !== "undefined" &&
        /Android|iPhone|iPad|iPod|Mobile/i.test(navigator.userAgent));
    return isLowMemMobile && !hasWebGpu ? "fast" : "hd";
  });
  const [upscalingState, setUpscalingState] = useState<{
    readonly messageId: string;
    readonly percent: number;
    readonly label: string;
  } | null>(null);
  const abortUpscaleRef = useRef<AbortController | null>(null);
  const upscaleUnloadRef = useRef<(() => Promise<void>) | null>(null);
  const [musicDurationSec, setMusicDurationSec] = useState<number>(5);
  const sdxsEngineRef = useRef<import("./sdxs-engine.ts").SdxsImageEngine | null>(null);
  const createdObjectUrlsRef = useRef<string[]>([]);
  const [inscribeModalState, setInscribeModalState] = useState<{
    readonly messageId: string | null;
    readonly item: GeneratedImagePayload | GeneratedAudioPayload;
    readonly onInscribedExtra?: (record: InscribedMediaRecord) => void;
  } | null>(null);

  const [voiceModelId, setVoiceModelId] = useState<VoiceTtsModelId>("kokoro-82m-q8");
  const [voicePresetId, setVoicePresetId] = useState<string>(VOICE_TTS_MODELS[0].voices[0].id);
  const [voiceSpeed, setVoiceSpeed] = useState<number>(1.0);
  const [speakingMessageId, setSpeakingMessageId] = useState<string | null>(null);
  const speakMessageAbortRef = useRef<AbortController | null>(null);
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
  const [attachedImage, setAttachedImage] = useState<ImageAttachment | null>(null);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraFacing, setCameraFacing] = useState<"user" | "environment">("environment");
  const cameraVideoRef = useRef<HTMLVideoElement | null>(null);
  const cameraStreamRef = useRef<MediaStream | null>(null);
  const cameraActiveRef = useRef(cameraActive);
  cameraActiveRef.current = cameraActive;
  const [dictating, setDictating] = useState(false);
  const [copiedCa, setCopiedCa] = useState(false);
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
      abortUpscaleRef.current?.abort();
      speakMessageAbortRef.current?.abort();
      neuralVoiceRuntime.stopPlayback();
      stopPocketPlayback();
      void unloadPocketTts();
      void visionRuntime.unload();
      void engineRef.current?.unload();
      void sdxsEngineRef.current?.unload();
      void upscaleUnloadRef.current?.();
      void musicRuntime.unload();
      for (const u of createdObjectUrlsRef.current) {
        URL.revokeObjectURL(u);
      }
      createdObjectUrlsRef.current = [];
    };
  }, []);

  useEffect(() => {
    if (!plusMenuOpen) return;
    function onPointerDown(event: MouseEvent) {
      if (plusMenuRef.current && !plusMenuRef.current.contains(event.target as Node)) {
        setPlusMenuOpen(false);
      }
    }
    function onKeyDown(event: KeyboardEvent) {
      if (event.key === "Escape") setPlusMenuOpen(false);
    }
    document.addEventListener("mousedown", onPointerDown);
    document.addEventListener("keydown", onKeyDown);
    return () => {
      document.removeEventListener("mousedown", onPointerDown);
      document.removeEventListener("keydown", onKeyDown);
    };
  }, [plusMenuOpen]);

  const stopCameraStream = useCallback(() => {
    if (cameraStreamRef.current) {
      for (const track of cameraStreamRef.current.getTracks()) {
        try {
          track.stop();
        } catch {
          // ignore
        }
      }
      cameraStreamRef.current = null;
    }
    if (cameraVideoRef.current) {
      cameraVideoRef.current.srcObject = null;
    }
  }, []);

  useEffect(() => {
    if (!voiceActive || !cameraActive) {
      stopCameraStream();
      return;
    }
    let cancelled = false;
    void (async () => {
      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error("Camera is not available in this browser.");
        }
        const stream = await navigator.mediaDevices.getUserMedia({
          video: {
            facingMode: { ideal: cameraFacing },
            width: { ideal: 640 },
            height: { ideal: 480 },
          },
          audio: false,
        });
        if (cancelled) {
          for (const t of stream.getTracks()) t.stop();
          return;
        }
        stopCameraStream();
        cameraStreamRef.current = stream;
        if (cameraVideoRef.current) {
          cameraVideoRef.current.srcObject = stream;
          void cameraVideoRef.current.play().catch(() => {});
        }
      } catch (err) {
        if (!cancelled) {
          setCameraActive(false);
          setRuntimeError(
            err instanceof Error ? err.message : "Could not access camera.",
          );
        }
      }
    })();
    return () => {
      cancelled = true;
      stopCameraStream();
    };
  }, [voiceActive, cameraActive, cameraFacing, stopCameraStream]);

  const unloadMediaEngines = useCallback(
    async (keep?: "image-fast" | "upscale" | "music" | "vision" | "llm") => {
      const tasks: Promise<unknown>[] = [];
      if (keep !== "llm") {
        tasks.push(engineRef.current?.unload().catch(() => {}) ?? Promise.resolve());
        setLoadedModelId(null);
      }
      if (keep !== "vision") {
        tasks.push(visionRuntime.unload().catch(() => {}));
      }
      if (keep !== "image-fast") {
        tasks.push(sdxsEngineRef.current?.unload().catch(() => {}) ?? Promise.resolve());
      }
      if (keep !== "upscale" && keep !== "image-fast") {
        tasks.push(upscaleUnloadRef.current?.().catch(() => {}) ?? Promise.resolve());
      }
      if (keep !== "music") {
        tasks.push(musicRuntime.unload().catch(() => {}));
      }
      await Promise.all(tasks);
    },
    [],
  );

  function handleSelectTool(next: ComposerTool) {
    setComposerTool(next);
    setPlusMenuOpen(false);
    if (next !== "chat") {
      setVoiceActive(false);
      setCameraActive(false);
      setVoiceSettingsOpen(false);
      setDictating(false);
    }
    if (isMobileViewport()) {
      setSidebarOpen(false);
    }
    window.setTimeout(() => textareaRef.current?.focus(), 20);
  }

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

  async function performLoadModel(model: ModelEntry): Promise<ModelEntry | null> {
    const buildCandidates = (entry: ModelEntry): Array<{ url: string; gateway: string }> => {
      const list: Array<{ url: string; gateway: string }> = [];
      const pushCandidate = (url: string | null, gateway: string) => {
        if (url && !list.some((c) => c.url === url)) {
          list.push({ url, gateway });
        }
      };
      if (isLocalPreview) {
        pushCandidate(resolveModelUrl(entry, settings.primaryGateway, true), settings.primaryGateway);
      }
      pushCandidate(resolveModelUrl(entry, settings.primaryGateway, false), settings.primaryGateway);
      if (
        settings.fallbackGateway !== settings.primaryGateway &&
        supportsBinaryMediaGateway(settings.fallbackGateway)
      ) {
        pushCandidate(
          resolveModelUrl(entry, settings.fallbackGateway, false),
          settings.fallbackGateway,
        );
      }
      return list;
    };

    let activeModel = model;
    if (activeModel.origin === "direct") {
      const targetSig = (activeModel.manifestSig || activeModel.sourceSig || "").trim();
      if (targetSig) {
        const known = allModels.find(
          (item) =>
            item.origin !== "direct" &&
            (item.manifestSig?.trim() === targetSig || item.sourceSig?.trim() === targetSig),
        );
        if (known) {
          activeModel = known;
          setDirectModel(known);
        }
      }
    }

    if (buildCandidates(activeModel).length === 0) {
      setRuntimeError(`No downloadable source is configured for ${getModelShortName(activeModel)}.`);
      return null;
    }

    abortGenRef.current?.abort();
    abortLoadRef.current?.abort();
    await unloadMediaEngines("llm");
    const controller = new AbortController();
    abortLoadRef.current = controller;

    setRuntimeError(null);
    setSelectedModelId(activeModel.id);
    setLoadingModelId(activeModel.id);
    setLoadProgress({
      phase: "probing",
      loaded: 0,
      total: activeModel.bytes || 0,
      message: `Loading ${getModelShortName(activeModel)}...`,
    });

    if (!engineRef.current) {
      engineRef.current = new BrowserWeightEngine();
    }

    let lastError: unknown = null;
    let manifestResolved = false;

    try {
      for (;;) {
        const candidates = buildCandidates(activeModel);
        let attemptError: unknown = null;
        let hitLocalRuntimeError = false;

        for (const candidate of candidates) {
          try {
            await engineRef.current.loadModel({
              modelKey: activeModel.id,
              url: candidate.url,
              wasmGateway: candidate.gateway,
              expectedSha256: activeModel.sha256,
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
              return null;
            }
            setLoadedModelId(activeModel.id);
            setLoadProgress(null);
            return activeModel;
          } catch (error) {
            if (controller.signal.aborted) {
              if (!engineRef.current?.isLoaded()) {
                setLoadedModelId(null);
              }
              return null;
            }
            if (isLocalModelRuntimeError(error)) {
              attemptError = error;
              hitLocalRuntimeError = true;
              break;
            }
            attemptError = pickCandidateError(attemptError, error);
          }
        }

        lastError = attemptError;

        const canTryManifestResolve =
          !manifestResolved &&
          !hitLocalRuntimeError &&
          activeModel.origin === "direct" &&
          (getHttpStatusFromError(attemptError) === 415 ||
            attemptError instanceof ModelInvalidHeaderError ||
            (attemptError instanceof Error && /Invalid model header/i.test(attemptError.message)));

        if (canTryManifestResolve) {
          manifestResolved = true;
          if (!controller.signal.aborted) {
            setLoadProgress({
              phase: "probing",
              loaded: 0,
              total: 0,
              message: "Resolving Forever Magnet manifest...",
            });
          }
          const resolved = await resolveDirectManifestModel(
            activeModel,
            [settings.primaryGateway, settings.fallbackGateway],
            controller.signal,
          );
          if (controller.signal.aborted) {
            if (!engineRef.current?.isLoaded()) {
              setLoadedModelId(null);
            }
            return null;
          }
          if (resolved && buildCandidates(resolved).length > 0) {
            activeModel = resolved;
            setDirectModel(resolved);
            setSelectedModelId(resolved.id);
            setLoadingModelId(resolved.id);
            setLoadProgress({
              phase: "probing",
              loaded: 0,
              total: resolved.bytes || 0,
              message: `Loading ${getModelShortName(resolved)}...`,
            });
            continue;
          }
        }

        break;
      }

      if (!engineRef.current?.isLoaded()) {
        setLoadedModelId(null);
      }
      if (controller.signal.aborted) return null;
      setRuntimeError(
        lastError instanceof Error
          ? lastError.message
          : "Could not load model into browser memory.",
      );
      setLoadProgress(null);
      return null;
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
    const clean = signature.trim();
    const known = allModels.find(
      (item) => item.manifestSig?.trim() === clean || item.sourceSig?.trim() === clean,
    );
    if (known) {
      setSelectedModelId(known.id);
      return;
    }
    const entry = createDirectSigModel(clean);
    setDirectModel(entry);
    setSelectedModelId(entry.id);
  }

  function handleNewChat() {
    setComposerTool("chat");
    setPlusMenuOpen(false);
    setDictating(false);
    abortGenRef.current?.abort();
    setGenerating(false);
    setRuntimeError(null);
    setActiveChat(createChatThread(selectedModel.id));
    setPromptInput("");
    setAttachments([]);
    setAttachedImage(null);
    if (isMobileViewport()) {
      setSidebarOpen(false);
    }
    textareaRef.current?.focus();
  }

  async function handleAttachFiles(fileList: FileList | null) {
    if (!fileList || fileList.length === 0) return;
    setRuntimeError(null);
    const added: TextAttachment[] = [];
    let nextImage: ImageAttachment | null = null;
    const rejected: string[] = [];

    for (const file of Array.from(fileList)) {
      if (isAcceptedImageFile(file)) {
        if (file.size > 12 * 1024 * 1024) {
          rejected.push(`${file.name} (too large)`);
          continue;
        }
        try {
          nextImage = await readImageFileAttachment(file);
        } catch {
          rejected.push(file.name);
        }
        continue;
      }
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

    if (nextImage) {
      setAttachedImage(nextImage);
      setComposerTool("chat");
    }
    if (added.length > 0) {
      setAttachments((prev) => [...prev, ...added].slice(0, 6));
    }
    if (rejected.length > 0) {
      setRuntimeError(
        `Skipped unsupported or oversized files: ${rejected.join(", ")}. Attach images, text, or code files.`,
      );
    }
    if (fileInputRef.current) {
      fileInputRef.current.value = "";
    }
  }

  function handlePasteImage(event: React.ClipboardEvent<HTMLTextAreaElement>) {
    const items = event.clipboardData?.items;
    if (!items) return;
    for (const item of Array.from(items)) {
      if (item.kind === "file" && item.type.startsWith("image/")) {
        const file = item.getAsFile();
        if (file) {
          event.preventDefault();
          void readImageFileAttachment(file)
            .then((img) => {
              setAttachedImage(img);
              setComposerTool("chat");
            })
            .catch(() => setRuntimeError("Could not read pasted image."));
          return;
        }
      }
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
    setComposerTool("chat");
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

    // If Live Camera is on (or an image is staged), grab a fresh frame and run offline LFM2-VL Vision!
    const liveFrame =
      cameraActiveRef.current && cameraVideoRef.current
        ? captureVideoFrameToDataUrl(cameraVideoRef.current, 512)
        : null;
    const visionImageUrl = liveFrame?.dataUrl ?? attachedImage?.dataUrl ?? null;
    const visionImageName = liveFrame ? "Live camera frame" : attachedImage?.name;

    if (visionImageUrl) {
      if (!liveFrame && attachedImage) setAttachedImage(null);
      const now = Date.now();
      const userMsg: ChatMessage = {
        id: `u-${now}`,
        role: "user",
        content: text,
        imageDataUrl: visionImageUrl,
        imageName: visionImageName,
        createdAt: now,
      };
      const assistantId = `a-${now + 1}`;
      const modelName = LFM2_VL_MODEL.shortName;
      const placeholder: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        isStreaming: true,
        createdAt: now + 1,
        modelName,
      };

      commitActiveThread((prev) => ({
        ...prev,
        title: prev.messages.length === 0 ? deriveChatTitle(text) : prev.title,
        updatedAt: now,
        messages: [...prev.messages, userMsg, placeholder],
      }));

      setGenerating(true);
      setLiveTokPerSec(0);
      try {
        await unloadMediaEngines("vision");
        const result = await visionRuntime.describeImage({
          imageDataUrl: visionImageUrl,
          prompt: text,
          systemPrompt: VOICE_SYSTEM_PROMPT,
          maxPatches: 384,
          maxNewTokens: 140,
          temperature: 0.15,
          signal,
          runtime: {
            primaryGateway: settings.primaryGateway,
            fallbackGateway: settings.fallbackGateway,
            preferLocal: isLocalPreview,
            strictSha256: settings.strictSha256,
            onProgress: (ev) => {
              if (!signal.aborted) {
                setLoadingModelId(ev.phase === "ready" ? null : LFM2_VL_MODEL.id);
                setLoadProgress(
                  ev.phase === "ready"
                    ? null
                    : {
                        phase: ev.phase === "checking" ? "probing" : ev.phase,
                        loaded: ev.loaded,
                        total: ev.total,
                        message: ev.message,
                      },
                );
              }
            },
          },
          onToken: (update) => {
            setLiveTokPerSec(update.liveTokPerSec);
            onStreamingText?.(update.text);
            commitActiveThread((prev) => ({
              ...prev,
              updatedAt: Date.now(),
              messages: prev.messages.map((item) =>
                item.id === assistantId
                  ? { ...item, content: update.text, isStreaming: true }
                  : item,
              ),
            }));
          },
        });

        setLoadingModelId(null);
        setLoadProgress(null);
        const finalText =
          result.text.trim() ||
          (result.aborted ? "(Stopped)" : "I could not make out details from that image.");

        commitActiveThread((prev) => ({
          ...prev,
          updatedAt: Date.now(),
          messages: prev.messages.map((item) =>
            item.id === assistantId
              ? {
                  ...item,
                  content: finalText,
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
        setLoadingModelId(null);
        setLoadProgress(null);
        preserveOrDropFailedMessage(assistantId);
        throw error;
      } finally {
        setGenerating(false);
      }
    }

    let targetModel = loadedModel;
    if (!targetModel || !engineRef.current?.isLoaded()) {
      const resolvedModel = await performLoadModel(selectedModel);
      if (!resolvedModel || signal.aborted) return null;
      targetModel = resolvedModel;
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

    const effectiveContextSize =
      engineRef.current?.getActiveContextSize() ?? settings.contextSize;
    const historyBefore = compactChatHistory(
      activeChatRef.current.messages,
      effectiveContextSize,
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

  async function runInlineImageTurn(promptText: string) {
    const cleanPrompt = promptText.trim();
    if (!cleanPrompt || generating || upscalingState) return;

    const requestedVaeQuality: ImageVaeQuality = fullVaeAvailable ? imageVaeQuality : "fast";
    const modelMeta = SDXS_IMAGE_MODEL;

    setRuntimeError(null);
    stickToBottomRef.current = true;
    setShowScrollDown(false);

    const now = Date.now();
    const userMsg: ChatMessage = {
      id: `u-${now}`,
      role: "user",
      content: cleanPrompt,
      createdAt: now,
    };
    const assistantId = `a-${now + 1}`;
    const placeholder: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      isStreaming: true,
      createdAt: now + 1,
      modelName: modelMeta.shortName,
      mediaProgress: {
        kind: "image",
        label: `Preparing ${modelMeta.shortName}${requestedVaeQuality === "hd" ? " HD" : ""}...`,
        percent: 8,
      },
    };

    commitActiveThread((prev) => ({
      ...prev,
      title: prev.messages.length === 0 ? deriveChatTitle(cleanPrompt) : prev.title,
      updatedAt: now,
      messages: [...prev.messages, userMsg, placeholder],
    }));

    setGenerating(true);
    setLiveTokPerSec(0);
    const controller = new AbortController();
    abortGenRef.current = controller;

    let elapsedTimer: number | null = null;
    try {
      await unloadMediaEngines("image-fast");
      if (controller.signal.aborted) return;

      const engine =
        sdxsEngineRef.current ??
        (sdxsEngineRef.current = new (await import("./sdxs-engine.ts")).SdxsImageEngine());

      const updateProgress = (label: string, percent: number, detail?: string) => {
        if (controller.signal.aborted) return;
        commitActiveThread((prev) => ({
          ...prev,
          messages: prev.messages.map((item) =>
            item.id === assistantId
              ? { ...item, mediaProgress: { kind: "image", label, percent, detail } }
              : item,
          ),
        }));
      };

      const loaded = await engine.load({
        primaryGateway: settings.primaryGateway,
        fallbackGateway: settings.fallbackGateway,
        preferLocal: isLocalPreview,
        strictSha256: settings.strictSha256,
        fullVae: SDXS_FULL_VAE_ASSET,
        vaeQuality: requestedVaeQuality,
        signal: controller.signal,
        onProgress: (ev) => {
          const pct = ev.total > 0 ? Math.min(95, Math.round((ev.loaded / ev.total) * 100)) : 20;
          const detail = ev.total > 0 ? `${formatBytes(ev.loaded)} / ${formatBytes(ev.total)}` : undefined;
          updateProgress(ev.message, pct, detail);
        },
      });
      if (controller.signal.aborted) return;

      const genStart = performance.now();
      const qualityLabel = loaded.vaeQuality === "hd" ? "HD Full VAE" : "Fast TAESD";
      updateProgress(`Generating 512x512 (${qualityLabel})...`, 60);
      elapsedTimer = window.setInterval(() => {
        const ms = Math.round(performance.now() - genStart);
        updateProgress(`Generating 512x512 (${qualityLabel})...`, 80, `${ms} ms`);
      }, 100);

      const seed = randomMediaSeed();
      const result = await engine.generate({
        prompt: cleanPrompt,
        seed,
        primaryGateway: settings.primaryGateway,
        fallbackGateway: settings.fallbackGateway,
        preferLocal: isLocalPreview,
        strictSha256: settings.strictSha256,
        fullVae: SDXS_FULL_VAE_ASSET,
        vaeQuality: loaded.vaeQuality,
        signal: controller.signal,
      });

      if (elapsedTimer !== null) {
        window.clearInterval(elapsedTimer);
        elapsedTimer = null;
      }
      if (controller.signal.aborted) return;

      const objectUrl = URL.createObjectURL(result.blob);
      createdObjectUrlsRef.current.push(objectUrl);

      const payload: GeneratedImagePayload = {
        id: `img-${Date.now()}-${result.seed}`,
        prompt: result.prompt,
        seed: result.seed,
        modelId: "sdxs-512",
        backend: result.backend,
        elapsedMs: result.elapsedMs,
        vaeQuality: result.vaeQuality,
        width: result.width,
        height: result.height,
        blob: result.blob,
        objectUrl,
      };

      commitActiveThread((prev) => ({
        ...prev,
        updatedAt: Date.now(),
        messages: prev.messages.map((item) =>
          item.id === assistantId
            ? {
                ...item,
                isStreaming: false,
                mediaProgress: undefined,
                generatedImage: payload,
              }
            : item,
        ),
      }));
    } catch (error) {
      if (elapsedTimer !== null) {
        window.clearInterval(elapsedTimer);
        elapsedTimer = null;
      }
      if (!controller.signal.aborted) {
        setRuntimeError(
          error instanceof Error ? error.message : "Could not generate image locally.",
        );
      }
      commitActiveThread((prev) => ({
        ...prev,
        messages: prev.messages.filter((item) => item.id !== assistantId),
      }));
    } finally {
      if (elapsedTimer !== null) window.clearInterval(elapsedTimer);
      setGenerating(false);
    }
  }

  async function handleUpscaleImage(messageId: string, item: GeneratedImagePayload) {
    if (!upscalerAvailable || generating || upscalingState || item.upscaled) return;
    setRuntimeError(null);

    abortUpscaleRef.current?.abort();
    const controller = new AbortController();
    abortUpscaleRef.current = controller;

    setUpscalingState({
      messageId,
      percent: 6,
      label: "Preparing Real-ESRGAN 4x...",
    });

    try {
      const [{ shouldUseLowMemoryStaging }, { upscaleRuntime }] = await Promise.all([
        import("./sdxs-engine.ts"),
        import("./upscale-engine.ts"),
      ]);
      upscaleUnloadRef.current = () => upscaleRuntime.unload();
      await unloadMediaEngines(shouldUseLowMemoryStaging() ? "upscale" : "image-fast");
      if (controller.signal.aborted) return;

      const result = await upscaleRuntime.upscale(item.blob, {
        primaryGateway: settings.primaryGateway,
        fallbackGateway: settings.fallbackGateway,
        preferLocal: isLocalPreview,
        strictSha256: settings.strictSha256,
        modelAsset: REALESRGAN_UPSCALER_MODEL.model,
        scale: 4,
        signal: controller.signal,
        onProgress: (ev) => {
          if (controller.signal.aborted) return;
          setUpscalingState({
            messageId,
            percent: ev.percent,
            label:
              ev.phase === "upscaling" && ev.tileIndex && ev.totalTiles
                ? `Upscaling 4x HD (tile ${ev.tileIndex}/${ev.totalTiles})...`
                : ev.message,
          });
        },
      });
      if (controller.signal.aborted) return;

      const objectUrl = URL.createObjectURL(result.blob);
      createdObjectUrlsRef.current.push(objectUrl);

      commitActiveThread((prev) => ({
        ...prev,
        updatedAt: Date.now(),
        messages: prev.messages.map((msg) => {
          if (msg.id !== messageId || !msg.generatedImage) return msg;
          return {
            ...msg,
            generatedImage: {
              ...msg.generatedImage,
              blob: result.blob,
              objectUrl,
              width: result.width,
              height: result.height,
              upscaled: {
                scale: result.scale,
                elapsedMs: result.elapsedMs,
                backend: result.backend,
              },
              inscription: undefined,
            },
          };
        }),
      }));
    } catch (error) {
      if (!controller.signal.aborted) {
        setRuntimeError(
          error instanceof Error ? error.message : "Could not upscale image offline.",
        );
      }
    } finally {
      if (abortUpscaleRef.current === controller) {
        abortUpscaleRef.current = null;
      }
      setUpscalingState(null);
    }
  }

  async function runInlineMusicTurn(promptText: string, overrideDurationSec?: number) {
    const cleanPrompt = promptText.trim();
    if (!cleanPrompt || generating) return;

    const durSec = overrideDurationSec ?? musicDurationSec;

    setRuntimeError(null);
    stickToBottomRef.current = true;
    setShowScrollDown(false);

    const now = Date.now();
    const userMsg: ChatMessage = {
      id: `u-${now}`,
      role: "user",
      content: cleanPrompt,
      createdAt: now,
    };
    const assistantId = `a-${now + 1}`;
    const placeholder: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      isStreaming: true,
      createdAt: now + 1,
      modelName: MUSICGEN_SMALL_MODEL.shortName,
      mediaProgress: {
        kind: "music",
        label: "Preparing MusicGen Small...",
        percent: 6,
      },
    };

    commitActiveThread((prev) => ({
      ...prev,
      title: prev.messages.length === 0 ? deriveChatTitle(cleanPrompt) : prev.title,
      updatedAt: now,
      messages: [...prev.messages, userMsg, placeholder],
    }));

    setGenerating(true);
    setLiveTokPerSec(0);
    const controller = new AbortController();
    abortGenRef.current = controller;

    try {
      await unloadMediaEngines("music");
      if (controller.signal.aborted) return;

      const seed = randomMediaSeed();
      const result = await musicRuntime.generateTrack({
        prompt: cleanPrompt,
        durationSec: durSec,
        seed,
        signal: controller.signal,
        runtime: {
          primaryGateway: settings.primaryGateway,
          fallbackGateway: settings.fallbackGateway,
          preferLocal: isLocalPreview,
          strictSha256: settings.strictSha256,
          onProgress: (ev) => {
            if (controller.signal.aborted) return;
            const pct = ev.total > 0 ? Math.min(100, Math.round((ev.loaded / ev.total) * 100)) : 12;
            const detail =
              ev.total > 0
                ? ev.phase === "generating"
                  ? `${ev.loaded} / ${ev.total} (${pct}%)`
                  : `${formatBytes(ev.loaded)} / ${formatBytes(ev.total)}`
                : undefined;
            commitActiveThread((prev) => ({
              ...prev,
              messages: prev.messages.map((item) =>
                item.id === assistantId
                  ? { ...item, mediaProgress: { kind: "music", label: ev.message, percent: pct, detail } }
                  : item,
              ),
            }));
          },
        },
      });
      if (controller.signal.aborted) return;

      const objectUrl = URL.createObjectURL(result.wavBlob);
      createdObjectUrlsRef.current.push(objectUrl);

      const payload: GeneratedAudioPayload = {
        id: `mus-${Date.now()}-${result.seed}`,
        prompt: cleanPrompt,
        seed: result.seed,
        durationSec: result.durationSec,
        elapsedMs: result.elapsedMs,
        backend: result.backend,
        blob: result.wavBlob,
        objectUrl,
        peaks: result.peaks,
      };

      commitActiveThread((prev) => ({
        ...prev,
        updatedAt: Date.now(),
        messages: prev.messages.map((item) =>
          item.id === assistantId
            ? {
                ...item,
                isStreaming: false,
                mediaProgress: undefined,
                generatedAudio: payload,
              }
            : item,
        ),
      }));
    } catch (error) {
      if (!controller.signal.aborted) {
        setRuntimeError(
          error instanceof Error ? error.message : "Could not generate music locally.",
        );
      }
      commitActiveThread((prev) => ({
        ...prev,
        messages: prev.messages.filter((item) => item.id !== assistantId),
      }));
    } finally {
      setGenerating(false);
    }
  }

  function handleMarkMediaInscribed(
    messageId: string | null,
    record: InscribedMediaRecord,
    onInscribedExtra?: (rec: InscribedMediaRecord) => void,
  ) {
    if (messageId) {
      commitActiveThread((prev) => ({
        ...prev,
        messages: prev.messages.map((msg) => {
          if (msg.id !== messageId) return msg;
          if (msg.generatedImage) {
            return { ...msg, generatedImage: { ...msg.generatedImage, inscription: record } };
          }
          if (msg.generatedAudio) {
            return { ...msg, generatedAudio: { ...msg.generatedAudio, inscription: record } };
          }
          return msg;
        }),
      }));
    }
    onInscribedExtra?.(record);
    setInscribeModalState((prev) =>
      prev && prev.messageId === messageId
        ? { ...prev, item: { ...prev.item, inscription: record } }
        : prev,
    );
  }

  async function handleSendPrompt(overridePrompt?: string, overrideTool?: ComposerTool) {
    const text = (overridePrompt ?? promptInput).trim();
    const activeFiles = overridePrompt ? [] : attachments;
    const activeImage = overridePrompt ? null : attachedImage;
    if ((!text && activeFiles.length === 0 && !activeImage) || generating) return;

    if (dictating) {
      setDictating(false);
    }
    setPlusMenuOpen(false);

    // Inline Image / Music routing (slash commands always win, then active tool pill, then natural prompt).
    if (!activeImage && activeFiles.length === 0) {
      const slashDetected = /^\/(?:img|image|draw|music|song|beat|audio)\b/i.test(text)
        ? detectInlineToolIntent(text)
        : null;
      if (slashDetected) {
        if (!overridePrompt) setPromptInput("");
        setComposerTool("chat");
        if (slashDetected.tool === "image") {
          await runInlineImageTurn(slashDetected.cleanPrompt);
        } else {
          await runInlineMusicTurn(slashDetected.cleanPrompt);
        }
        return;
      }
      const explicitTool = overrideTool ?? composerTool;
      if (explicitTool === "image") {
        if (!overridePrompt) setPromptInput("");
        setComposerTool("chat");
        await runInlineImageTurn(text);
        return;
      }
      if (explicitTool === "music") {
        if (!overridePrompt) setPromptInput("");
        setComposerTool("chat");
        await runInlineMusicTurn(text);
        return;
      }
      const detected = detectInlineToolIntent(text);
      if (detected) {
        if (!overridePrompt) setPromptInput("");
        setComposerTool("chat");
        if (detected.tool === "image") {
          await runInlineImageTurn(detected.cleanPrompt);
        } else {
          await runInlineMusicTurn(detected.cleanPrompt);
        }
        return;
      }
    }

    setRuntimeError(null);
    stickToBottomRef.current = true;
    setShowScrollDown(false);

    // Offline Vision route: when an image is attached, run local LFM2-VL 450M seamlessly.
    if (activeImage) {
      const displayPrompt = text || "What is in this image?";
      const visionPrompt = buildPromptWithAttachments(
        displayPrompt,
        activeFiles,
        settings.contextSize,
      );
      if (!overridePrompt) {
        setPromptInput("");
        setAttachments([]);
        setAttachedImage(null);
      }

      const now = Date.now();
      const userMsg: ChatMessage = {
        id: `u-${now}`,
        role: "user",
        content: displayPrompt,
        imageDataUrl: activeImage.dataUrl,
        imageName: activeImage.name,
        attachmentNames: activeFiles.length > 0 ? activeFiles.map((f) => f.name) : undefined,
        createdAt: now,
      };
      const assistantId = `a-${now + 1}`;
      const placeholder: ChatMessage = {
        id: assistantId,
        role: "assistant",
        content: "",
        isStreaming: true,
        createdAt: now + 1,
        modelName: LFM2_VL_MODEL.shortName,
      };

      commitActiveThread((prev) => ({
        ...prev,
        title: prev.messages.length === 0 ? deriveChatTitle(displayPrompt) : prev.title,
        updatedAt: now,
        messages: [...prev.messages, userMsg, placeholder],
      }));

      setGenerating(true);
      setLiveTokPerSec(0);
      const controller = new AbortController();
      abortGenRef.current = controller;

      try {
        await unloadMediaEngines("vision");
        const result = await visionRuntime.describeImage({
          imageDataUrl: activeImage.dataUrl,
          prompt: visionPrompt,
          maxPatches: 576,
          maxNewTokens: Math.min(settings.maxTokens, 320),
          temperature: Math.min(settings.temperature, 0.25),
          signal: controller.signal,
          runtime: {
            primaryGateway: settings.primaryGateway,
            fallbackGateway: settings.fallbackGateway,
            preferLocal: isLocalPreview,
            strictSha256: settings.strictSha256,
            onProgress: (ev) => {
              if (!controller.signal.aborted) {
                setLoadingModelId(ev.phase === "ready" ? null : LFM2_VL_MODEL.id);
                setLoadProgress(
                  ev.phase === "ready"
                    ? null
                    : {
                        phase: ev.phase === "checking" ? "probing" : ev.phase,
                        loaded: ev.loaded,
                        total: ev.total,
                        message: ev.message,
                      },
                );
              }
            },
          },
          onToken: (update) => {
            setLiveTokPerSec(update.liveTokPerSec);
            commitActiveThread((prev) => ({
              ...prev,
              updatedAt: Date.now(),
              messages: prev.messages.map((item) =>
                item.id === assistantId
                  ? { ...item, content: update.text, isStreaming: true }
                  : item,
              ),
            }));
          },
        });

        setLoadingModelId(null);
        setLoadProgress(null);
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
                  isStreaming: false,
                  tokenCount: result.tokenCount,
                  tokensPerSecond: result.tokensPerSecond,
                }
              : item,
          ),
        }));
        setLiveTokPerSec(result.tokensPerSecond);
      } catch (error) {
        setLoadingModelId(null);
        setLoadProgress(null);
        if (!controller.signal.aborted) {
          setRuntimeError(
            error instanceof Error ? error.message : "Vision inference failed.",
          );
        }
        preserveOrDropFailedMessage(assistantId);
      } finally {
        setGenerating(false);
      }
      return;
    }

    // Ensure a model is loaded before generating
    let targetModel = loadedModel;
    if (!targetModel || !engineRef.current?.isLoaded()) {
      if (isMobileViewport() && selectedModel.bytes > MOBILE_SAFE_MAX_BYTES) {
        setPendingOomModel(selectedModel);
        return;
      }
      const resolvedModel = await performLoadModel(selectedModel);
      if (!resolvedModel) return;
      targetModel = resolvedModel;
    }

    const effectiveContextSize =
      engineRef.current?.getActiveContextSize() ?? settings.contextSize;
    const displayPrompt = text || `Analyze the attached file${activeFiles.length > 1 ? "s" : ""}.`;
    const modelPrompt = buildPromptWithAttachments(
      displayPrompt,
      activeFiles,
      effectiveContextSize,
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
      effectiveContextSize,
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

  const handleToggleSpeakMessage = useCallback(
    (msg: ChatMessage) => {
      if (speakingMessageId === msg.id) {
        speakMessageAbortRef.current?.abort();
        speakMessageAbortRef.current = null;
        neuralVoiceRuntime.stopPlayback();
        stopPocketPlayback();
        setSpeakingMessageId(null);
        return;
      }
      speakMessageAbortRef.current?.abort();
      const controller = new AbortController();
      speakMessageAbortRef.current = controller;
      const clean = cleanTextForVoice(msg.content);
      if (!clean) return;
      setSpeakingMessageId(msg.id);

      const speakPromise =
        voice.engineMode === "clone" && voice.selectedClonedVoiceId
          ? pocketTtsEngine.speakStream(clean, voice.selectedClonedVoiceId, {
              primaryGateway: settings.primaryGateway,
              fallbackGateway: settings.fallbackGateway,
              preferLocal: isLocalPreview,
              strictSha256: settings.strictSha256,
              modelSpec: POCKET_TTS_CLONE_MODEL,
              signal: controller.signal,
            })
          : neuralVoiceRuntime.speakStreaming({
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
            });

      void speakPromise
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
      voice.engineMode,
      voice.selectedClonedVoiceId,
      voiceModelId,
      voicePresetId,
      voiceSpeed,
      settings.primaryGateway,
      settings.fallbackGateway,
      settings.strictSha256,
      isLocalPreview,
    ],
  );

  function handleEndVoice() {
    setCameraActive(false);
    setVoiceActive(false);
    setVoiceSettingsOpen(false);
  }

  function handleSnapCameraInVoice() {
    if (!voiceActive || !cameraActive || generating) return;
    voice.submitTypedVoicePrompt("What do you see right now?");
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
  const canSend =
    promptInput.trim().length > 0 || attachments.length > 0 || Boolean(attachedImage);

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
        composerTool={composerTool}
        onSelectTool={handleSelectTool}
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
          <span className="fm-banner-sep" aria-hidden="true">·</span>
          <span className="fm-banner-token">
            <button
              type="button"
              className="fm-banner-ca"
              title="Copy contract address: 9vv3fTog9tHyUV14QyxoRf1zT8WaerH7pLfCbYj6pump"
              onClick={() => {
                void navigator.clipboard
                  ?.writeText("9vv3fTog9tHyUV14QyxoRf1zT8WaerH7pLfCbYj6pump")
                  .then(() => {
                    setCopiedCa(true);
                    window.setTimeout(() => setCopiedCa(false), 1800);
                  })
                  .catch(() => {});
              }}
            >
              <span>{copiedCa ? "Copied CA" : "CA: 9vv3f...pump"}</span>
              {copiedCa ? <CheckIcon size={11} /> : <CopyIcon size={11} />}
            </button>
            <a
              className="fm-banner-pump"
              href="https://pump.fun/coin/9vv3fTog9tHyUV14QyxoRf1zT8WaerH7pLfCbYj6pump"
              target="_blank"
              rel="noopener noreferrer"
            >
              <span>View on Pump</span>
              <ArrowUpRightIcon size={12} />
            </a>
          </span>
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
                onSelectAndLoad={requestLoadModel}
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
                  engineMode={voice.engineMode}
                  canCloneVoice={voice.canCloneVoice}
                  ttsModelId={voiceModelId}
                  voicePresetId={voicePresetId}
                  speed={voiceSpeed}
                  voices={voice.availableVoices}
                  selectedVoiceUri={voice.selectedVoiceUri}
                  clonedVoices={voice.clonedVoices}
                  selectedClonedVoiceId={voice.selectedClonedVoiceId}
                  phase={voice.phase}
                  lastMetrics={voice.lastMetrics}
                  onChangeEngineMode={voice.setEngineMode}
                  onChangeTtsModelId={setVoiceModelId}
                  onChangeVoicePresetId={setVoicePresetId}
                  onSelectClonedVoice={voice.selectClonedVoice}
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

        <div className="chat-mode-shell">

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
              <h1 className="hero-heading">
                {composerTool === "image"
                  ? "What would you like to create?"
                  : composerTool === "music"
                    ? "What would you like to compose?"
                    : "What can I help with?"}
              </h1>
              <p className="hero-subtitle">
                {SITE_DOMAIN} · Permanent on-chain open weights
              </p>
            </section>
          ) : (
            <section className="thread-view" aria-label="Conversation">
              {(() => {
                const items: React.ReactNode[] = [];
                let lastAssistantModel: string | undefined;
                const isInlineMediaModel = (name?: string) =>
                  name === LFM2_VL_MODEL.shortName ||
                  name === SDXS_IMAGE_MODEL.shortName ||
                  name === SD_TURBO_IMAGE_MODEL.shortName ||
                  name === MUSICGEN_SMALL_MODEL.shortName;

                for (let i = 0; i < activeChat.messages.length; i += 1) {
                  const msg = activeChat.messages[i];
                  const nextMsg = activeChat.messages[i + 1];
                  if (
                    msg.role === "user" &&
                    nextMsg?.role === "assistant" &&
                    nextMsg.modelName &&
                    !isInlineMediaModel(nextMsg.modelName) &&
                    lastAssistantModel &&
                    !isInlineMediaModel(lastAssistantModel) &&
                    nextMsg.modelName !== lastAssistantModel
                  ) {
                    items.push(renderModelSwitchDivider(`switch-${nextMsg.id}`, nextMsg.modelName));
                  } else if (
                    msg.role === "assistant" &&
                    msg.modelName &&
                    !isInlineMediaModel(msg.modelName) &&
                    lastAssistantModel &&
                    !isInlineMediaModel(lastAssistantModel) &&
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
                      isBusy={generating || Boolean(upscalingState)}
                      canUpscaleImage={upscalerAvailable}
                      upscaleProgress={
                        upscalingState && upscalingState.messageId === msg.id
                          ? { percent: upscalingState.percent, label: upscalingState.label }
                          : null
                      }
                      onToggleSpeak={handleToggleSpeakMessage}
                      onUpscaleImage={(messageId, item) => void handleUpscaleImage(messageId, item)}
                      onInscribeMedia={(messageId, item) =>
                        setInscribeModalState({ messageId, item })
                      }
                      onRegenerateImage={(p) => void runInlineImageTurn(p)}
                      onVariationAudio={(p) => void runInlineMusicTurn(p)}
                    />,
                  );
                  if (msg.role === "assistant" && msg.modelName && !isInlineMediaModel(msg.modelName)) {
                    lastAssistantModel = msg.modelName;
                  }
                }
                const currentModelName = selectedModel ? getModelShortName(selectedModel) : undefined;
                if (
                  !generating &&
                  lastAssistantModel &&
                  !isInlineMediaModel(lastAssistantModel) &&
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
          data-centered={isEmptyChat && !voiceActive ? "true" : "false"}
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
              engineMode={voice.engineMode}
              ttsModelId={voiceModelId}
              voicePresetId={voicePresetId}
              canCloneVoice={voice.canCloneVoice}
              isLocalPreview={isLocalPreview}
              primaryGateway={settings.primaryGateway}
              fallbackGateway={settings.fallbackGateway}
              strictSha256={settings.strictSha256}
              clonedVoices={voice.clonedVoices}
              selectedClonedVoiceId={voice.selectedClonedVoiceId}
              onChangeEngineMode={voice.setEngineMode}
              onSelectClonedVoice={voice.selectClonedVoice}
              onRefreshClonedVoices={voice.refreshClonedVoices}
              onDeleteClonedVoice={voice.removeClonedVoice}
              onBeforeCloneAction={voice.pauseHandsFree}
              onInscribeClonedClip={(clip, onInscribed) =>
                setInscribeModalState({
                  messageId: null,
                  item: clip,
                  onInscribedExtra: onInscribed,
                })
              }
              onOpenVoiceSettings={() => setVoiceSettingsOpen((prev) => !prev)}
              cameraActive={cameraActive}
              cameraVideoRef={cameraVideoRef}
              onFlipCamera={() =>
                setCameraFacing((prev) => (prev === "environment" ? "user" : "environment"))
              }
              onSnapCamera={handleSnapCameraInVoice}
              onOrbClick={voice.handleOrbClick}
            />
          ) : null}

          <form
            className="composer-card"
            onDragOver={(event) => {
              event.preventDefault();
            }}
            onDrop={(event) => {
              event.preventDefault();
              if (event.dataTransfer?.files?.length) {
                void handleAttachFiles(event.dataTransfer.files);
              }
            }}
            onSubmit={(event) => {
              event.preventDefault();
              submitComposer();
            }}
          >
            {attachedImage || attachments.length > 0 ? (
              <div className="attachment-list" aria-label="Attached files">
                {attachedImage ? (
                  <span className="attachment-image-chip" data-testid="attached-image-chip">
                    <img
                      src={attachedImage.dataUrl}
                      alt={attachedImage.name}
                      className="attachment-image-thumb"
                    />
                    <button
                      type="button"
                      className="attachment-image-remove"
                      title={`Remove ${attachedImage.name}`}
                      aria-label={`Remove ${attachedImage.name}`}
                      onClick={() => setAttachedImage(null)}
                    >
                      <CloseIcon size={11} />
                    </button>
                  </span>
                ) : null}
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
              aria-label="Attach photo, text, or code file"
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
            <div
              className="composer-row"
              data-has-tool={composerTool !== "chat" && !voiceActive ? "true" : "false"}
            >
              <div ref={plusMenuRef} className="composer-plus-wrap">
                <button
                  type="button"
                  className="composer-icon-btn composer-attach-btn"
                  data-testid="btn-composer-plus"
                  aria-expanded={plusMenuOpen}
                  aria-haspopup="menu"
                  title="Add photos, create image, or create music"
                  aria-label="Add photos, create image, or create music"
                  onClick={() => setPlusMenuOpen((prev) => !prev)}
                >
                  <PlusIcon size={20} />
                </button>
                {plusMenuOpen ? (
                  <div className="composer-plus-menu" role="menu" data-testid="composer-plus-menu">
                    <button
                      type="button"
                      role="menuitem"
                      className="composer-plus-item"
                      onClick={() => {
                        setPlusMenuOpen(false);
                        fileInputRef.current?.click();
                      }}
                    >
                      <FileTextIcon size={16} />
                      <span>Add photos &amp; files</span>
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="composer-plus-item"
                      data-active={composerTool === "image" ? "true" : "false"}
                      data-testid="menu-tool-image"
                      onClick={() => handleSelectTool("image")}
                    >
                      <ImageIcon size={16} />
                      <span>Create image</span>
                    </button>
                    <button
                      type="button"
                      role="menuitem"
                      className="composer-plus-item"
                      data-active={composerTool === "music" ? "true" : "false"}
                      data-testid="menu-tool-music"
                      onClick={() => handleSelectTool("music")}
                    >
                      <MusicIcon size={16} />
                      <span>Create music</span>
                    </button>
                  </div>
                ) : null}
              </div>

              {composerTool === "image" && !voiceActive ? (
                <span className="composer-tool-pill" data-testid="active-tool-image">
                  <ImageIcon size={13} />
                  <span>Image</span>
                  <button
                    type="button"
                    className="composer-tool-clear"
                    aria-label="Exit image tool"
                    onClick={() => setComposerTool("chat")}
                  >
                    <CloseIcon size={11} />
                  </button>
                </span>
              ) : composerTool === "music" && !voiceActive ? (
                <span className="composer-tool-pill" data-testid="active-tool-music">
                  <MusicIcon size={13} />
                  <span>Music</span>
                  <button
                    type="button"
                    className="composer-tool-clear"
                    aria-label="Exit music tool"
                    onClick={() => setComposerTool("chat")}
                  >
                    <CloseIcon size={11} />
                  </button>
                </span>
              ) : null}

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
                  onPaste={handlePasteImage}
                  onKeyDown={(event) => {
                    if (event.key === "Enter" && !event.shiftKey) {
                      event.preventDefault();
                      submitComposer();
                    }
                  }}
                  placeholder={
                    voiceActive
                      ? cameraActive
                        ? "Ask about what the camera sees..."
                        : "Type"
                      : attachedImage
                        ? "Ask about this image..."
                        : composerTool === "image"
                          ? "Describe an image..."
                          : composerTool === "music"
                            ? "Describe a beat, melody, or mood..."
                            : "Ask anything"
                  }
                  autoComplete="off"
                  spellCheck
                />
              </div>

              <div className="composer-tools-right">
                {!voiceActive && composerTool === "image" && fullVaeAvailable ? (
                  <div className="music-duration-pills" role="group" aria-label="Image quality">
                    <button
                      type="button"
                      className="music-dur-btn"
                      data-active={imageVaeQuality === "hd" ? "true" : "false"}
                      data-testid="img-mode-hd"
                      disabled={generating || Boolean(upscalingState)}
                      title="SDXS-512 HD (Full AutoencoderKL VAE)"
                      onClick={() => setImageVaeQuality("hd")}
                    >
                      HD
                    </button>
                    <button
                      type="button"
                      className="music-dur-btn"
                      data-active={imageVaeQuality === "fast" ? "true" : "false"}
                      data-testid="img-mode-fast"
                      disabled={generating || Boolean(upscalingState)}
                      title="SDXS-512 Fast (TAESD VAE)"
                      onClick={() => setImageVaeQuality("fast")}
                    >
                      Fast
                    </button>
                  </div>
                ) : null}

                {!voiceActive && composerTool === "music" ? (
                  <div className="music-duration-pills" role="group" aria-label="Track length">
                    {MUSIC_DURATIONS.map((sec) => (
                      <button
                        key={sec}
                        type="button"
                        className="music-dur-btn"
                        data-active={musicDurationSec === sec ? "true" : "false"}
                        disabled={generating}
                        onClick={() => setMusicDurationSec(sec)}
                      >
                        {sec}s
                      </button>
                    ))}
                  </div>
                ) : null}

                {!voiceActive && composerTool === "chat" && currentSupportsThinking ? (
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
                      className="composer-icon-btn voice-camera-toggle"
                      data-active={cameraActive ? "true" : "false"}
                      data-testid="btn-toggle-voice-camera"
                      title={cameraActive ? "Turn off camera" : "Turn on live camera"}
                      aria-label={cameraActive ? "Turn off camera" : "Turn on live camera"}
                      onClick={() => setCameraActive((prev) => !prev)}
                    >
                      {cameraActive ? <CameraIcon size={18} /> : <CameraOffIcon size={18} />}
                    </button>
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
                    ) : canVoiceMode && composerTool === "chat" ? (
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

          {isEmptyChat && !voiceActive && composerTool === "chat" ? (
            <div className="suggestion-pills" aria-label="Suggested prompts">
              {STARTER_CHIPS.map((chip) => (
                <button
                  key={chip.id}
                  type="button"
                  className="suggestion-pill"
                  disabled={Boolean(loadingModelId) || generating}
                  onClick={() => void handleSendPrompt(chip.prompt, chip.tool)}
                >
                  {chip.icon === "sparkle" ? <SparkleIcon size={15} /> : null}
                  {chip.icon === "image" ? <ImageIcon size={15} /> : null}
                  {chip.icon === "music" ? <MusicIcon size={15} /> : null}
                  {chip.icon === "code" ? <CodeIcon size={15} /> : null}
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
      </div>

      {inscribeModalState ? (
        <Suspense fallback={null}>
          <InscribeModal
            image={inscribeModalState.item}
            defaultRpcUrl={settings.solanaRpcUrl}
            onClose={() => setInscribeModalState(null)}
            onInscribed={(_id, record) =>
              handleMarkMediaInscribed(
                inscribeModalState.messageId,
                record,
                inscribeModalState.onInscribedExtra,
              )
            }
          />
        </Suspense>
      ) : null}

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

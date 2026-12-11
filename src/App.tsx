import { useEffect, useMemo, useRef, useState } from "react";
import { CharacterPanel } from "./components/CharacterPanel.tsx";
import { ElizaModal } from "./components/ElizaModal.tsx";
import { MessageView } from "./components/MessageView.tsx";
import { ModelCatalog } from "./components/ModelCatalog.tsx";
import {
  BOARD_PDA,
  BRAND_NAME,
  DEFAULT_GATEWAY,
  DEFAULT_N_CTX,
  DEFAULT_N_THREADS,
  FALLBACK_GATEWAY,
  FOREVER_MAGNET_URL,
  SITE_DOMAIN,
  VERIFIED_MODELS,
} from "./config.ts";
import {
  buildCharacterSystemPrompt,
  DEFAULT_ELIZA_CHARACTER,
  loadSavedCharacters,
  loadSavedMessages,
  PRESET_CHARACTERS,
  saveCustomCharacters,
  saveMessages,
} from "./eliza.ts";
import {
  formatBytes,
  isLoopbackHost,
  mergeCatalogWithBoard,
  parseDeepLinkModel,
  resolveModelUrl,
  syncForeverMagnetBoard,
} from "./forever-magnet.ts";
import type { ChatMessage, ChatMode, ElizaCharacter, ModelEntry } from "./types.ts";
import { BrowserWeightEngine, type LoadProgressEvent } from "./wllama-engine.ts";

const RAW_SYSTEM_PROMPT =
  "You are a concise, accurate local AI assistant running directly in the browser on open-weight GGUF models.";

export function App() {
  const engineRef = useRef<BrowserWeightEngine | null>(null);
  const abortLoadRef = useRef<AbortController | null>(null);
  const abortGenRef = useRef<AbortController | null>(null);

  const isLocalPreview =
    typeof window !== "undefined" && isLoopbackHost(window.location.hostname);

  const [gateway] = useState(DEFAULT_GATEWAY);
  const [boardModels, setBoardModels] = useState<readonly ModelEntry[]>([]);
  const [boardStatus, setBoardStatus] = useState(
    `Syncing Forever Magnet board (${BOARD_PDA.slice(0, 8)}...)...`,
  );
  const [syncingBoard, setSyncingBoard] = useState(false);

  const [directModel, setDirectModel] = useState<ModelEntry | null>(() =>
    typeof window !== "undefined"
      ? parseDeepLinkModel(window.location.search, VERIFIED_MODELS)
      : null,
  );

  const [strictSha256, setStrictSha256] = useState(false);
  const [activeModel, setActiveModel] = useState<ModelEntry | null>(null);
  const [loadingModelId, setLoadingModelId] = useState<string | null>(null);
  const [loadProgress, setLoadProgress] = useState<LoadProgressEvent | null>(null);
  const [verifiedDigest, setVerifiedDigest] = useState<string | null>(null);
  const [rangeVerified, setRangeVerified] = useState(false);
  const [runtimeError, setRuntimeError] = useState<string | null>(null);

  const [mode, setMode] = useState<ChatMode>("raw");
  const [customCharacters, setCustomCharacters] = useState<ElizaCharacter[]>(() =>
    loadSavedCharacters(),
  );
  const allCharacters = useMemo(() => {
    const map = new Map<string, ElizaCharacter>();
    for (const preset of PRESET_CHARACTERS) map.set(preset.name, preset);
    for (const custom of customCharacters) map.set(custom.name, custom);
    return Array.from(map.values());
  }, [customCharacters]);
  const [activeCharacterName, setActiveCharacterName] = useState(DEFAULT_ELIZA_CHARACTER.name);
  const activeCharacter =
    allCharacters.find((c) => c.name === activeCharacterName) ?? DEFAULT_ELIZA_CHARACTER;

  const chatStorageKey = mode === "eliza" ? `eliza:${activeCharacter.name}` : "raw";
  const [messages, setMessages] = useState<ChatMessage[]>(() => loadSavedMessages("raw"));
  const [promptInput, setPromptInput] = useState("");
  const [generating, setGenerating] = useState(false);
  const [liveTokPerSec, setLiveTokPerSec] = useState<number>(0);
  const [elizaModalModel, setElizaModalModel] = useState<ModelEntry | null>(null);

  const { verified, community } = useMemo(
    () => mergeCatalogWithBoard(VERIFIED_MODELS, boardModels),
    [boardModels],
  );

  useEffect(() => {
    setMessages(loadSavedMessages(chatStorageKey));
  }, [chatStorageKey]);

  useEffect(() => {
    saveMessages(chatStorageKey, messages);
  }, [chatStorageKey, messages]);

  async function runBoardSync() {
    setSyncingBoard(true);
    try {
      const result = await syncForeverMagnetBoard({
        gateways: [FALLBACK_GATEWAY, gateway],
        boardPda: BOARD_PDA,
      });
      setBoardModels(result.models);
      if (result.error) {
        setBoardStatus(result.error);
      } else {
        setBoardStatus(
          `Synced ${result.totalSignatures} Forever Magnet board entries via ${new URL(result.gatewayUsed).host} (${result.models.length} .gguf).`,
        );
      }
    } catch {
      setBoardStatus("Board sync offline. Verified local/curated catalog remains ready.");
    } finally {
      setSyncingBoard(false);
    }
  }

  useEffect(() => {
    void runBoardSync();
    return () => {
      abortLoadRef.current?.abort();
      abortGenRef.current?.abort();
      void engineRef.current?.unload();
    };
  }, []);

  async function handleLoadModel(model: ModelEntry) {
    const resolvedUrl = resolveModelUrl(model, gateway, isLocalPreview);
    if (!resolvedUrl) {
      setRuntimeError(
        `No on-chain sourceSig or local preview path is bound for ${model.name} yet.`,
      );
      return;
    }

    abortLoadRef.current?.abort();
    const controller = new AbortController();
    abortLoadRef.current = controller;

    setRuntimeError(null);
    setLoadingModelId(model.id);
    setVerifiedDigest(null);
    setRangeVerified(false);

    if (!engineRef.current) {
      engineRef.current = new BrowserWeightEngine();
    }

    try {
      const result = await engineRef.current.loadModel({
        modelKey: model.id,
        url: resolvedUrl,
        expectedSha256: model.sha256,
        strictSha256,
        signal: controller.signal,
        onProgress: (event) => setLoadProgress(event),
      });
      setActiveModel(model);
      setVerifiedDigest(result.verifiedSha256);
      setRangeVerified(result.rangeSupported);
    } catch (error) {
      if (!controller.signal.aborted) {
        setRuntimeError(
          error instanceof Error ? error.message : "Failed to load GGUF model into wllama.",
        );
      }
    } finally {
      setLoadingModelId(null);
    }
  }

  function handleSelectDirectSig(signature: string) {
    const entry: ModelEntry = {
      id: `direct-${signature.slice(0, 12)}`,
      name: `${signature.slice(0, 10)}.gguf`,
      displayName: `On-Chain Model (${signature.slice(0, 8)}...${signature.slice(-6)})`,
      family: "Direct Solana Signature",
      quantization: "GGUF",
      bytes: 0,
      sha256: "",
      verified: false,
      origin: "direct",
      summary: "Loaded directly from Solana IQ Gateway signature.",
      sourceSig: signature,
      manifestSig: signature,
    };
    setDirectModel(entry);
  }

  function handleImportCharacter(character: ElizaCharacter) {
    setCustomCharacters((prev) => {
      const next = [...prev.filter((item) => item.name !== character.name), character];
      saveCustomCharacters(next);
      return next;
    });
    setActiveCharacterName(character.name);
  }

  async function handleSendPrompt(overridePrompt?: string) {
    const text = (overridePrompt ?? promptInput).trim();
    if (!text || generating) return;
    if (!activeModel || !engineRef.current?.isLoaded()) {
      setRuntimeError("Load a model from the catalog on the left before sending a prompt.");
      return;
    }

    setRuntimeError(null);
    if (!overridePrompt) setPromptInput("");

    const userMsg: ChatMessage = {
      id: `u-${Date.now()}`,
      role: "user",
      content: text,
      createdAt: Date.now(),
    };
    const assistantId = `a-${Date.now() + 1}`;
    const placeholder: ChatMessage = {
      id: assistantId,
      role: "assistant",
      content: "",
      createdAt: Date.now() + 1,
      modelName: activeModel.displayName,
      characterName: mode === "eliza" ? activeCharacter.name : undefined,
    };

    const historyBefore = messages.slice(-8);
    setMessages((prev) => [...prev, userMsg, placeholder]);
    setGenerating(true);
    setLiveTokPerSec(0);

    const controller = new AbortController();
    abortGenRef.current = controller;

    const systemPrompt =
      mode === "eliza" ? buildCharacterSystemPrompt(activeCharacter) : RAW_SYSTEM_PROMPT;

    try {
      const result = await engineRef.current.generateReply({
        messages: [
          { role: "system", content: systemPrompt },
          ...historyBefore.map((m) => ({ role: m.role, content: m.content })),
          { role: "user", content: text },
        ],
        maxTokens: 256,
        temperature: mode === "eliza" ? 0.7 : 0.55,
        abortSignal: controller.signal,
        onToken: (partial, tokPerSec) => {
          setLiveTokPerSec(tokPerSec);
          setMessages((prev) =>
            prev.map((item) =>
              item.id === assistantId ? { ...item, content: partial } : item,
            ),
          );
        },
      });

      setMessages((prev) =>
        prev.map((item) =>
          item.id === assistantId
            ? {
                ...item,
                content: result.text || "(Model returned an empty response.)",
                tokenCount: result.tokenCount,
                tokensPerSecond: result.tokensPerSecond,
              }
            : item,
        ),
      );
      setLiveTokPerSec(result.tokensPerSecond);
    } catch (error) {
      if (!controller.signal.aborted) {
        const message =
          error instanceof Error ? error.message : "Inference failed in wllama runtime.";
        setRuntimeError(message);
        setMessages((prev) => prev.filter((item) => item.id !== assistantId));
      }
    } finally {
      setGenerating(false);
    }
  }

  function handleStopGeneration() {
    abortGenRef.current?.abort();
    setGenerating(false);
  }

  function insertSampleHtmlPreview() {
    const sampleMessage: ChatMessage = {
      id: `preview-${Date.now()}`,
      role: "assistant",
      content: [
        "Here is a minimal self-contained HTML artifact rendered inside a sandboxed iframe:",
        "",
        "```html",
        "<!doctype html>",
        "<html><body style=\"font-family:monospace;padding:16px;background:#faf7f2;color:#141210\">",
        "<h3 style=\"margin:0 0 8px\">weights.sol Sandboxed Artifact</h3>",
        "<p style=\"margin:0 0 12px\">Isolated via sandbox=&quot;allow-scripts&quot; (no same-origin access).</p>",
        "<button id=\"b\" style=\"padding:6px 12px;border:1px solid #141210;background:#fff;cursor:pointer\">Increment Counter: 0</button>",
        "<script>let n=0;document.getElementById('b').onclick=function(){n+=1;this.textContent='Increment Counter: '+n;};</script>",
        "</body></html>",
        "```",
      ].join("\n"),
      createdAt: Date.now(),
      modelName: activeModel?.displayName ?? "Sandbox Demo",
      characterName: mode === "eliza" ? activeCharacter.name : undefined,
    };
    setMessages((prev) => [...prev, sampleMessage]);
  }

  const progressPct =
    loadProgress && loadProgress.total > 0
      ? Math.min(100, Math.round((loadProgress.loaded / loadProgress.total) * 100))
      : 0;

  return (
    <div className="app-shell">
      <div className="fm-banner">
        <span>
          All models are stored permanently as torrents &amp; on-chain weights on Forever Magnet -&gt;{" "}
        </span>
        <a href={FOREVER_MAGNET_URL} target="_blank" rel="noreferrer">
          forevermagnet.sol.site
        </a>
      </div>

      <header className="studio-header">
        <div className="studio-header-inner">
          <div className="brand-lockup">
            <h1 className="brand-title">{BRAND_NAME}</h1>
            <span className="brand-domain">{SITE_DOMAIN}</span>
            <span className="brand-sub">
              Zero-backend static IQ Pages playground for on-chain GGUF weights and ElizaOS agents
            </span>
          </div>
          <div className="header-controls">
            <span className="gateway-pill">
              gateway: {new URL(gateway).host}
            </span>
            <button
              type="button"
              className="btn btn-small"
              disabled={syncingBoard}
              onClick={() => void runBoardSync()}
            >
              {syncingBoard ? "Syncing..." : "Sync Board"}
            </button>
          </div>
        </div>
      </header>

      <main className="workspace">
        <ModelCatalog
          verifiedModels={verified}
          communityModels={community}
          directModel={directModel}
          activeModelId={activeModel?.id ?? null}
          loadingModelId={loadingModelId}
          strictSha256={strictSha256}
          onToggleStrictSha256={setStrictSha256}
          gateway={gateway}
          boardStatus={boardStatus}
          onLoadModel={(model) => void handleLoadModel(model)}
          onOpenElizaModal={setElizaModalModel}
          onSelectDirectSig={handleSelectDirectSig}
        />

        <section className="panel playground" aria-label="In-browser LLM playground">
          <div className="panel-header">
            <h2 className="panel-title">Browser Inference Studio</h2>
            <div className="mode-switch" role="group" aria-label="Chat mode">
              <button
                type="button"
                className={`mode-btn ${mode === "raw" ? "active" : ""}`}
                onClick={() => setMode("raw")}
              >
                Raw Chat
              </button>
              <button
                type="button"
                className={`mode-btn ${mode === "eliza" ? "active" : ""}`}
                onClick={() => setMode("eliza")}
              >
                ElizaOS Character
              </button>
            </div>
          </div>

          <div className="runtime-bar">
            <div className="runtime-row">
              <strong>
                {activeModel
                  ? `Active: ${activeModel.displayName}`
                  : "No model loaded yet (select a GGUF archive on the left)"}
              </strong>
              <span className="runtime-metrics">
                n_ctx: {DEFAULT_N_CTX} | n_threads: {DEFAULT_N_THREADS}
                {rangeVerified ? " | HTTP 206" : ""}
                {verifiedDigest ? " | SHA-256 OK" : ""}
                {liveTokPerSec > 0 ? ` | ${liveTokPerSec.toFixed(1)} tok/s` : ""}
              </span>
            </div>

            {loadProgress && loadingModelId ? (
              <div>
                <div className="runtime-row">
                  <span className="runtime-metrics">{loadProgress.message}</span>
                  <span className="runtime-metrics">
                    {loadProgress.total > 0
                      ? `${formatBytes(loadProgress.loaded)} / ${formatBytes(loadProgress.total)} (${progressPct}%)`
                      : "..."}
                  </span>
                </div>
                <div className="progress-track" aria-label="Model load progress">
                  <div className="progress-fill" style={{ width: `${progressPct}%` }} />
                </div>
              </div>
            ) : null}
          </div>

          {runtimeError ? <p className="error-banner">{runtimeError}</p> : null}

          {mode === "eliza" ? (
            <CharacterPanel
              characters={allCharacters}
              activeCharacter={activeCharacter}
              onSelectCharacter={setActiveCharacterName}
              onImportCharacter={handleImportCharacter}
            />
          ) : null}

          <div className="chat-feed" aria-live="polite">
            {messages.length === 0 ? (
              <div className="empty-state">
                {mode === "eliza" ? (
                  <>
                    <strong>{activeCharacter.name}</strong> character mode is active. Load any GGUF
                    model from the archive list to converse locally with your ElizaOS character
                    prompt. Chats and imported <code>character.json</code> files stay in local
                    browser storage.
                  </>
                ) : (
                  <>
                    Single-threaded WebAssembly inference (<code>@wllama/wllama@4.0.0</code>) with
                    zero COOP/COEP headers required. Load a GGUF archive on the left to stream
                    weights over HTTP 206 byte ranges and prompt directly on your device.
                  </>
                )}
              </div>
            ) : (
              messages.map((msg) => <MessageView key={msg.id} message={msg} />)
            )}
          </div>

          <div className="composer-area">
            <div className="quick-prompts">
              <button
                type="button"
                className="btn btn-small"
                onClick={() => setPromptInput("Explain Solana in 1 sentence.")}
              >
                Prompt: Explain Solana in 1 sentence
              </button>
              <button
                type="button"
                className="btn btn-small"
                onClick={() =>
                  setPromptInput(
                    "Write a tiny self-contained ```html``` widget showing a live Solana slot counter.",
                  )
                }
              >
                Prompt: HTML Widget
              </button>
              <button type="button" className="btn btn-small" onClick={insertSampleHtmlPreview}>
                Demo Sandboxed HTML Preview
              </button>
              {messages.length > 0 ? (
                <button
                  type="button"
                  className="btn btn-small"
                  onClick={() => setMessages([])}
                >
                  Clear Chat
                </button>
              ) : null}
            </div>

            <form
              className="composer-form"
              onSubmit={(event) => {
                event.preventDefault();
                void handleSendPrompt();
              }}
            >
              <textarea
                value={promptInput}
                onChange={(event) => setPromptInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void handleSendPrompt();
                  }
                }}
                placeholder={
                  mode === "eliza"
                    ? `Message ${activeCharacter.name} (local browser inference)...`
                    : "Ask the loaded on-chain GGUF model..."
                }
                aria-label="Prompt input"
              />
              <div className="composer-buttons">
                {generating ? (
                  <button
                    type="button"
                    className="btn"
                    onClick={handleStopGeneration}
                  >
                    Stop
                  </button>
                ) : (
                  <button
                    type="submit"
                    className="btn btn-primary"
                    disabled={!promptInput.trim() || !activeModel || Boolean(loadingModelId)}
                  >
                    Send
                  </button>
                )}
              </div>
            </form>
          </div>
        </section>
      </main>

      <footer className="studio-footer">
        <span>
          {BRAND_NAME} ({SITE_DOMAIN}) | Static IQ Pages bundle | Zero backend, zero tracking
        </span>
        <span>
          Forever Magnet Board PDA: <code>{BOARD_PDA}</code>
        </span>
      </footer>

      {elizaModalModel ? (
        <ElizaModal
          model={elizaModalModel}
          gateway={gateway}
          onClose={() => setElizaModalModel(null)}
        />
      ) : null}
    </div>
  );
}

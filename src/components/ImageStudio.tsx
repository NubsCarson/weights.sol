import { Suspense, lazy, useEffect, useRef, useState } from "react";
import { FOREVER_MAGNET_URL, IQLABS_URL, SDXS_IMAGE_MODEL } from "../config.ts";
import { formatBytes } from "../forever-magnet.ts";
import {
  SdxsImageEngine,
  checkSdxsCacheStatus,
  generateSeed,
  probeImageBackendCapability,
  type ImageBackendCapability,
  type ImageLoadProgress,
} from "../sdxs-engine.ts";
import type { ImageBackend } from "../types.ts";
import {
  CheckIcon,
  CloseIcon,
  CopyIcon,
  DownloadIcon,
  RefreshIcon,
  SparkleIcon,
  TrashIcon,
  UploadIcon,
  WeightsMarkIcon,
} from "./Icons.tsx";
import type { InscribedImageRecord } from "./InscribeModal.tsx";

const InscribeModal = lazy(() => import("./InscribeModal.tsx"));

const MAX_SESSION_IMAGES = 24;

interface SessionImageItem {
  readonly id: string;
  readonly prompt: string;
  readonly seed: number;
  readonly backend: ImageBackend;
  readonly elapsedMs: number;
  readonly blob: Blob;
  readonly objectUrl: string;
  readonly inscription?: InscribedImageRecord;
}

const IMAGE_STARTER_PROMPTS = [
  {
    id: "shiba",
    label: "Cyberpunk Shiba Inu",
    prompt: "a cute cyberpunk Shiba Inu wearing glowing neon sunglasses, digital art",
  },
  {
    id: "library",
    label: "Floating glass library",
    prompt: "a futuristic glass library floating in space, cinematic lighting",
  },
  {
    id: "solana",
    label: "Golden Solana coin",
    prompt: "golden Solana coin with emerald neon glow, studio photography",
  },
] as const;

function formatElapsedMs(ms: number): string {
  const rounded = Math.max(1, Math.round(ms));
  if (rounded < 1000) return `${rounded} ms`;
  return `${(rounded / 1000).toFixed(2)} s (${rounded} ms)`;
}

function backendLabel(backend: ImageBackend | null, capability: ImageBackendCapability | null): string {
  const resolved = backend ?? capability?.preferred ?? null;
  if (resolved === "webgpu") return "WebGPU";
  if (resolved === "wasm") {
    return capability && capability.wasmThreads > 1
      ? `WASM CPU · ${capability.wasmThreads}T`
      : "WASM CPU";
  }
  return "Detecting...";
}

export function ImageStudio({
  visible,
  isLocalPreview,
  primaryGateway,
  fallbackGateway,
  solanaRpcUrl,
  strictSha256,
  onBeforeLoadEngine,
  registerUnload,
  onStatusChange,
}: {
  readonly visible: boolean;
  readonly isLocalPreview: boolean;
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly solanaRpcUrl: string;
  readonly strictSha256: boolean;
  readonly onBeforeLoadEngine: () => Promise<void>;
  readonly registerUnload: (fn: (() => Promise<void>) | null) => void;
  readonly onStatusChange: (status: {
    readonly loaded: boolean;
    readonly loading: boolean;
    readonly generating: boolean;
    readonly backend: ImageBackend | null;
  }) => void;
}) {
  const engineRef = useRef<SdxsImageEngine | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const viewportRef = useRef<HTMLElement | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement | null>(null);
  const timerRef = useRef<number | null>(null);

  const [promptInput, setPromptInput] = useState("");
  const [capability, setCapability] = useState<ImageBackendCapability | null>(null);
  const [cachedLocally, setCachedLocally] = useState(false);
  const [loaded, setLoaded] = useState(false);
  const [loading, setLoading] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [activeBackend, setActiveBackend] = useState<ImageBackend | null>(null);
  const [loadProgress, setLoadProgress] = useState<ImageLoadProgress | null>(null);
  const [liveElapsedMs, setLiveElapsedMs] = useState(0);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);

  const [gallery, setGallery] = useState<SessionImageItem[]>([]);
  const galleryRef = useRef(gallery);
  galleryRef.current = gallery;
  const [activeImageId, setActiveImageId] = useState<string | null>(null);
  const [inscribeTargetId, setInscribeTargetId] = useState<string | null>(null);
  const [copiedImage, setCopiedImage] = useState(false);
  const [copiedSeed, setCopiedSeed] = useState(false);

  const onStatusChangeRef = useRef(onStatusChange);
  onStatusChangeRef.current = onStatusChange;

  useEffect(() => {
    onStatusChangeRef.current({
      loaded,
      loading,
      generating,
      backend: activeBackend ?? capability?.preferred ?? null,
    });
  }, [loaded, loading, generating, activeBackend, capability]);

  useEffect(() => {
    let cancelled = false;
    void probeImageBackendCapability().then((cap) => {
      if (!cancelled) setCapability(cap);
    });
    void checkSdxsCacheStatus().then((isCached) => {
      if (!cancelled) setCachedLocally(isCached);
    });

    registerUnload(async () => {
      abortRef.current?.abort();
      await engineRef.current?.unload();
      setLoaded(false);
    });

    return () => {
      cancelled = true;
      registerUnload(null);
      abortRef.current?.abort();
      if (timerRef.current !== null) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      void engineRef.current?.unload();
      for (const item of galleryRef.current) {
        URL.revokeObjectURL(item.objectUrl);
      }
    };
  }, [registerUnload]);

  useEffect(() => {
    if (visible && !generating && !loading) {
      window.setTimeout(() => textareaRef.current?.focus(), 20);
    }
  }, [visible, generating, loading]);

  const activeImage =
    gallery.find((item) => item.id === activeImageId) ?? gallery[0] ?? null;
  const inscribeTarget = inscribeTargetId
    ? gallery.find((item) => item.id === inscribeTargetId) ?? null
    : null;

  function stopElapsedTimer() {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
  }

  function handleCancelLoad() {
    abortRef.current?.abort();
    abortRef.current = null;
    setLoading(false);
    setGenerating(false);
    setLoadProgress(null);
    stopElapsedTimer();
  }

  async function handleGenerate(overridePrompt?: string, overrideSeed?: number) {
    const prompt = (overridePrompt ?? promptInput).trim();
    if (!prompt || loading || generating) return;

    if (overridePrompt) {
      setPromptInput(overridePrompt);
    }

    const seed = overrideSeed ?? generateSeed();
    setErrorMessage(null);
    setCopiedImage(false);
    setCopiedSeed(false);

    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;

    if (!engineRef.current) {
      engineRef.current = new SdxsImageEngine();
    }

    const needsLoad = !engineRef.current.isLoaded();
    try {
      if (needsLoad) {
        await onBeforeLoadEngine();
        if (controller.signal.aborted) return;
        setLoading(true);
        const loadResult = await engineRef.current.load({
          primaryGateway,
          fallbackGateway,
          preferLocal: isLocalPreview,
          strictSha256,
          signal: controller.signal,
          onProgress: (event) => {
            if (!controller.signal.aborted) {
              setLoadProgress(event);
              if (event.backend) {
                setActiveBackend(event.backend);
              }
            }
          },
        });
        if (controller.signal.aborted) return;
        setLoaded(true);
        setActiveBackend(loadResult.backend);
        setCachedLocally(true);
        setLoading(false);
        setLoadProgress(null);
      }

      setGenerating(true);
      const startedAt = performance.now();
      setLiveElapsedMs(0);
      stopElapsedTimer();
      timerRef.current = window.setInterval(() => {
        setLiveElapsedMs(Math.round(performance.now() - startedAt));
      }, 50);

      const result = await engineRef.current.generate({
        prompt,
        seed,
        primaryGateway,
        fallbackGateway,
        preferLocal: isLocalPreview,
        strictSha256,
        signal: controller.signal,
        onProgress: (event) => {
          if (!controller.signal.aborted) {
            setLoadProgress(event);
          }
        },
      });

      stopElapsedTimer();
      if (controller.signal.aborted) return;

      setActiveBackend(result.backend);
      setLiveElapsedMs(result.elapsedMs);
      const objectUrl = URL.createObjectURL(result.blob);
      const item: SessionImageItem = {
        id: `img-${Date.now()}-${seed}`,
        prompt: result.prompt,
        seed: result.seed,
        backend: result.backend,
        elapsedMs: result.elapsedMs,
        blob: result.blob,
        objectUrl,
      };

      const nextGallery = [item, ...galleryRef.current];
      const evicted = nextGallery.slice(MAX_SESSION_IMAGES);
      setGallery(nextGallery.slice(0, MAX_SESSION_IMAGES));
      for (const old of evicted) {
        URL.revokeObjectURL(old.objectUrl);
      }
      setActiveImageId(item.id);
      if (viewportRef.current) {
        viewportRef.current.scrollTop = 0;
      }
    } catch (error) {
      stopElapsedTimer();
      if (controller.signal.aborted) return;
      if (!engineRef.current?.isLoaded()) {
        setLoaded(false);
      }
      setErrorMessage(
        error instanceof Error ? error.message : "Failed to generate image locally.",
      );
    } finally {
      stopElapsedTimer();
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setLoading(false);
      setGenerating(false);
      setLoadProgress(null);
    }
  }

  function handleDownloadPng() {
    if (!activeImage) return;
    const link = document.createElement("a");
    link.href = activeImage.objectUrl;
    link.download = `weights-sol-sdxs-${activeImage.seed}.png`;
    document.body.appendChild(link);
    link.click();
    link.remove();
  }

  async function handleCopyImage() {
    if (!activeImage) return;
    if (typeof ClipboardItem === "undefined" || !navigator.clipboard?.write) {
      setErrorMessage("Image clipboard copy is not supported in this browser. Use Download PNG instead.");
      return;
    }
    try {
      await navigator.clipboard.write([new ClipboardItem({ "image/png": activeImage.blob })]);
      setCopiedImage(true);
      window.setTimeout(() => setCopiedImage(false), 1600);
    } catch {
      setErrorMessage("Could not copy image to clipboard. Use Download PNG instead.");
    }
  }

  async function handleCopySeed(seed: number) {
    try {
      await navigator.clipboard.writeText(String(seed));
      setCopiedSeed(true);
      window.setTimeout(() => setCopiedSeed(false), 1400);
    } catch {
      setCopiedSeed(false);
    }
  }

  function handleRegenerateNewSeed() {
    const targetPrompt = activeImage?.prompt || promptInput.trim();
    if (!targetPrompt) return;
    void handleGenerate(targetPrompt, generateSeed());
  }

  function handleRemoveGalleryItem(id: string) {
    const target = galleryRef.current.find((item) => item.id === id);
    const remaining = galleryRef.current.filter((item) => item.id !== id);
    setGallery(remaining);
    if (activeImageId === id) {
      setActiveImageId(remaining[0]?.id ?? null);
    }
    if (inscribeTargetId === id) {
      setInscribeTargetId(null);
    }
    if (target) {
      URL.revokeObjectURL(target.objectUrl);
    }
  }

  function handleClearGallery() {
    for (const item of gallery) {
      URL.revokeObjectURL(item.objectUrl);
    }
    setGallery([]);
    setActiveImageId(null);
    setInscribeTargetId(null);
  }

  function handleMarkInscribed(imageId: string, record: InscribedImageRecord) {
    setGallery((prev) =>
      prev.map((item) => (item.id === imageId ? { ...item, inscription: record } : item)),
    );
  }

  const progressPct =
    loadProgress && loadProgress.total > 0
      ? Math.min(100, Math.round((loadProgress.loaded / loadProgress.total) * 100))
      : 0;
  const isBusy = loading || generating;
  const isEmptyStudio = !activeImage && !isBusy;
  const canSubmit = promptInput.trim().length > 0 && !isBusy;
  const currentBackendText = backendLabel(activeBackend, capability);

  return (
    <div
      className="image-studio-shell"
      hidden={!visible}
      data-testid="image-studio"
    >
      {loading && loadProgress ? (
        <div className="load-strip" role="status" aria-live="polite" data-testid="image-load-strip">
          <div className="load-strip-inner">
            <div className="load-strip-row">
              <div className="image-load-label-wrap">
                <span className="load-strip-text">{loadProgress.message}</span>
                {loadProgress.fromCache ? (
                  <span className="model-badge image-cache-badge">Cache hit</span>
                ) : null}
              </div>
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

      {errorMessage ? (
        <div className="error-strip" role="alert">
          <span>{errorMessage}</span>
          <button
            type="button"
            className="icon-btn icon-btn-sm"
            aria-label="Dismiss error"
            onClick={() => setErrorMessage(null)}
          >
            <CloseIcon size={14} />
          </button>
        </div>
      ) : null}

      <main ref={viewportRef} className="chat-viewport image-viewport scroller">
        {isEmptyStudio ? (
          <section className="empty-state" aria-label="Image Studio">
            <div className="hero-mark" aria-hidden="true">
              <WeightsMarkIcon size={54} />
            </div>
            <h1 className="hero-heading">Create an image</h1>
            <p className="hero-subtitle">
              {SDXS_IMAGE_MODEL.displayName} · 512x512 · 1-step local diffusion
            </p>
            <div className="image-status-row">
              <span className="model-badge" data-testid="image-backend-badge">
                {currentBackendText}
              </span>
              <span className="model-badge" data-testid="image-cache-status">
                {cachedLocally
                  ? "Cached locally"
                  : `${formatBytes(SDXS_IMAGE_MODEL.totalBytes)} · Cached after first load`}
              </span>
            </div>
          </section>
        ) : (
          <section className="image-stage" aria-label="Generated image">
            <div className="image-frame" data-busy={isBusy ? "true" : "false"}>
              {activeImage ? (
                <img
                  src={activeImage.objectUrl}
                  alt={activeImage.prompt}
                  width={512}
                  height={512}
                  className="image-output"
                  data-testid="generated-image-output"
                />
              ) : (
                <div className="image-placeholder" aria-hidden="true" />
              )}

              {isBusy ? (
                <div className="image-busy-overlay" role="status" aria-live="polite">
                  <span className="thinking-orb" aria-hidden="true" />
                  <span className="image-busy-text">
                    {loading ? "Loading SDXS-512..." : `Generating 512x512 · ${liveElapsedMs} ms`}
                  </span>
                </div>
              ) : null}
            </div>

            {activeImage ? (
              <div className="image-details-card">
                <p className="image-prompt-caption">{activeImage.prompt}</p>

                <div className="image-meta-row">
                  <span className="model-badge" data-testid="image-backend-badge">
                    {activeImage.backend === "webgpu" ? "WebGPU" : "WASM CPU"}
                  </span>
                  <span className="image-meta-item" data-testid="image-gen-time">
                    {formatElapsedMs(activeImage.elapsedMs)}
                  </span>
                  <button
                    type="button"
                    className="image-seed-btn"
                    title="Copy seed"
                    data-testid="image-seed-display"
                    onClick={() => void handleCopySeed(activeImage.seed)}
                  >
                    {copiedSeed ? "Seed copied" : `Seed ${activeImage.seed}`}
                  </button>
                </div>

                <div className="image-actions-row">
                  <button
                    type="button"
                    className={
                      activeImage.inscription
                        ? "image-action-btn image-action-btn-inscribed"
                        : "image-action-btn image-action-btn-inscribe"
                    }
                    disabled={isBusy}
                    data-testid="btn-inscribe-profile"
                    onClick={() => setInscribeTargetId(activeImage.id)}
                  >
                    {activeImage.inscription ? <CheckIcon size={14} /> : <UploadIcon size={14} />}
                    <span>{activeImage.inscription ? "Inscribed" : "Inscribe to Profile"}</span>
                  </button>
                  <button
                    type="button"
                    className="image-action-btn"
                    data-testid="btn-download-png"
                    onClick={handleDownloadPng}
                  >
                    <DownloadIcon size={14} />
                    <span>Download PNG</span>
                  </button>
                  <button
                    type="button"
                    className="image-action-btn"
                    data-testid="btn-copy-image"
                    onClick={() => void handleCopyImage()}
                  >
                    {copiedImage ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
                    <span>{copiedImage ? "Copied" : "Copy Image"}</span>
                  </button>
                  <button
                    type="button"
                    className="image-action-btn"
                    disabled={isBusy}
                    data-testid="btn-regenerate-seed"
                    onClick={handleRegenerateNewSeed}
                  >
                    <RefreshIcon size={14} />
                    <span>New Seed</span>
                  </button>
                </div>
              </div>
            ) : null}

            {gallery.length > 0 ? (
              <div className="image-gallery" aria-label="Session gallery" data-testid="image-gallery">
                <div className="image-gallery-head">
                  <span className="image-gallery-title">
                    Session gallery ({gallery.length})
                  </span>
                  <button
                    type="button"
                    className="image-gallery-clear"
                    onClick={handleClearGallery}
                  >
                    <TrashIcon size={12} />
                    <span>Clear</span>
                  </button>
                </div>
                <div className="image-gallery-strip scroller">
                  {gallery.map((item) => {
                    const isSelected = item.id === activeImage?.id;
                    return (
                      <div
                        key={item.id}
                        className="image-thumb-wrap"
                        data-active={isSelected ? "true" : "false"}
                      >
                        <button
                          type="button"
                          className="image-thumb-btn"
                          title={item.prompt}
                          aria-label={`Select image: ${item.prompt}`}
                          onClick={() => {
                            setActiveImageId(item.id);
                            setPromptInput(item.prompt);
                            if (viewportRef.current) {
                              viewportRef.current.scrollTop = 0;
                            }
                          }}
                        >
                          <img
                            src={item.objectUrl}
                            alt={item.prompt}
                            width={56}
                            height={56}
                            className="image-thumb-img"
                          />
                        </button>
                        {item.inscription ? (
                          <span
                            className="image-thumb-inscribed"
                            title="Inscribed on Solana"
                            aria-label="Inscribed on Solana"
                            data-testid="image-thumb-inscribed-badge"
                          >
                            <CheckIcon size={10} />
                          </span>
                        ) : null}
                        <button
                          type="button"
                          className="image-thumb-remove"
                          title="Remove from session gallery"
                          aria-label="Remove image"
                          onClick={() => handleRemoveGalleryItem(item.id)}
                        >
                          <CloseIcon size={11} />
                        </button>
                      </div>
                    );
                  })}
                </div>
              </div>
            ) : null}
          </section>
        )}
      </main>

      <div
        className="composer-shell"
        data-centered={visible && isEmptyStudio ? "true" : "false"}
      >
        <form
          className="composer-card"
          onSubmit={(event) => {
            event.preventDefault();
            void handleGenerate();
          }}
        >
          <div className="composer-row">
            <div className="growable-textarea" data-replicated-value={promptInput}>
              <label htmlFor="image-prompt-input" className="visually-hidden">
                Describe an image
              </label>
              <textarea
                ref={textareaRef}
                id="image-prompt-input"
                data-testid="image-prompt-input"
                className="prompt-input image-prompt-input"
                rows={1}
                value={promptInput}
                onChange={(event) => setPromptInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void handleGenerate();
                  }
                }}
                placeholder="Describe an image to generate..."
                autoComplete="off"
                spellCheck
              />
            </div>

            <div className="composer-tools-right">
              <button
                type="submit"
                className="image-generate-btn"
                disabled={!canSubmit}
                data-testid="btn-generate-image"
              >
                <SparkleIcon size={14} />
                <span>{generating ? `${liveElapsedMs} ms` : loading ? "Loading" : "Generate"}</span>
              </button>
            </div>
          </div>
        </form>

        {isEmptyStudio ? (
          <div className="suggestion-pills" aria-label="Suggested image prompts">
            {IMAGE_STARTER_PROMPTS.map((chip) => (
              <button
                key={chip.id}
                type="button"
                className="suggestion-pill"
                disabled={isBusy}
                onClick={() => void handleGenerate(chip.prompt)}
              >
                <SparkleIcon size={15} />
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

      {inscribeTarget ? (
        <Suspense fallback={null}>
          <InscribeModal
            image={inscribeTarget}
            defaultRpcUrl={solanaRpcUrl}
            onClose={() => setInscribeTargetId(null)}
            onInscribed={handleMarkInscribed}
          />
        </Suspense>
      ) : null}
    </div>
  );
}

export default ImageStudio;

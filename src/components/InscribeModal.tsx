import { useEffect, useRef, useState } from "react";
import { formatBytes } from "../forever-magnet.ts";
import type {
  EncodedInscriptionImage,
  InscribeProgressEvent,
  InscriptionCostEstimate,
  InscriptionLinks,
  InscriptionQuote,
} from "../iq-inscribe.ts";
import { DEFAULT_SOLANA_RPC, sanitizeHttpUrl } from "../settings.ts";
import {
  connectSolanaWallet,
  disconnectSolanaWallet,
  formatSol,
  getActiveWallet,
  listSolanaWallets,
  onWalletsChanged,
  restoreSolanaWallet,
  shortenSolanaAddress,
  type SolanaWalletAdapter,
} from "../solana-wallets.ts";
import {
  ArrowUpRightIcon,
  CheckIcon,
  ChevronRightIcon,
  CloseIcon,
  CopyIcon,
  MusicIcon,
  RefreshIcon,
  UploadIcon,
  WalletIcon,
} from "./Icons.tsx";
import { useEscapeKey } from "./useEscapeKey.ts";

export interface InscribedImageRecord {
  readonly sig: string;
  readonly owner: string;
  readonly refundedLamports: number;
}

export function getInscribeMediaLabels(mimeOrKind: string | null | undefined): {
  readonly isAudio: boolean;
  readonly directLabel: "Direct Audio" | "Direct Image";
  readonly copyUrlLabel: "Copy Audio URL" | "Copy Image URL";
} {
  const normalized = (mimeOrKind ?? "").trim().toLowerCase();
  const isAudio = normalized === "audio" || normalized.startsWith("audio/");
  return isAudio
    ? {
        isAudio: true,
        directLabel: "Direct Audio",
        copyUrlLabel: "Copy Audio URL",
      }
    : {
        isAudio: false,
        directLabel: "Direct Image",
        copyUrlLabel: "Copy Image URL",
      };
}

export function InscribeModal({
  image,
  defaultRpcUrl,
  onClose,
  onInscribed,
}: {
  readonly image: {
    readonly id: string;
    readonly prompt: string;
    readonly seed: number;
    readonly blob: Blob;
    readonly objectUrl: string;
    readonly inscription?: InscribedImageRecord;
  };
  readonly defaultRpcUrl: string;
  readonly onClose: () => void;
  readonly onInscribed: (imageId: string, record: InscribedImageRecord) => void;
}) {
  const initialCustomRpc =
    defaultRpcUrl && defaultRpcUrl !== DEFAULT_SOLANA_RPC ? defaultRpcUrl : "";

  const modRef = useRef<typeof import("../iq-inscribe.ts") | null>(null);
  const [modReady, setModReady] = useState(false);

  const [wallets, setWallets] = useState<SolanaWalletAdapter[]>(() => listSolanaWallets());
  const [wallet, setWallet] = useState<SolanaWalletAdapter | null>(() => getActiveWallet());
  const [pickingWallet, setPickingWallet] = useState(false);
  const [connectingWalletId, setConnectingWalletId] = useState<string | null>(null);

  const [customRpcInput, setCustomRpcInput] = useState(initialCustomRpc);
  const [activeRpcUrl, setActiveRpcUrl] = useState(() =>
    initialCustomRpc ? sanitizeHttpUrl(initialCustomRpc, DEFAULT_SOLANA_RPC) : DEFAULT_SOLANA_RPC,
  );

  const [encoded, setEncoded] = useState<EncodedInscriptionImage | null>(null);
  const [encodingError, setEncodingError] = useState<string | null>(null);
  const [fallbackCost, setFallbackCost] = useState<InscriptionCostEstimate | null>(null);
  const [quote, setQuote] = useState<InscriptionQuote | null>(null);
  const [quoteLoading, setQuoteLoading] = useState(false);

  const [phase, setPhase] = useState<"ready" | "inscribing" | "sweeping" | "success">(
    image.inscription ? "success" : "ready",
  );
  const [progress, setProgress] = useState<InscribeProgressEvent | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [sweepNotice, setSweepNotice] = useState<string | null>(null);
  const [burnerMayHoldSol, setBurnerMayHoldSol] = useState(false);
  const [strandedLamports, setStrandedLamports] = useState(0);

  const [successRecord, setSuccessRecord] = useState<InscribedImageRecord | null>(
    image.inscription ?? null,
  );
  const [links, setLinks] = useState<InscriptionLinks | null>(null);
  const [copiedField, setCopiedField] = useState<"profile" | "image" | null>(null);

  const isBusy = phase === "inscribing" || phase === "sweeping";
  useEscapeKey(!isBusy, onClose);

  // Sync wallet discovery and attempt silent reconnect on modal open.
  useEffect(() => {
    let cancelled = false;
    const syncWallets = () => {
      if (cancelled) return;
      setWallets(listSolanaWallets());
      setWallet(getActiveWallet());
    };
    const unsubscribe = onWalletsChanged(syncWallets);
    const lateTimer = window.setTimeout(syncWallets, 300);

    void restoreSolanaWallet().then((restored) => {
      if (!cancelled && restored) {
        setWallet(restored);
        setWallets(listSolanaWallets());
      }
    });

    return () => {
      cancelled = true;
      window.clearTimeout(lateTimer);
      unsubscribe();
    };
  }, []);

  // Load lazy inscription helper module once on modal mount and warm live Solana rent immediately.
  const initialInscriptionRef = useRef(image.inscription);
  const initialRpcRef = useRef(activeRpcUrl);
  useEffect(() => {
    let cancelled = false;
    void import("../iq-inscribe.ts")
      .then((mod) => {
        if (cancelled) return;
        modRef.current = mod;
        setModReady(true);
        const initial = initialInscriptionRef.current;
        if (initial) {
          setLinks(mod.buildInscriptionLinks(initial.sig, initial.owner));
        } else {
          void mod.fetchLiveRentBaseline(initialRpcRef.current);
        }
      })
      .catch((error) => {
        if (!cancelled) {
          setErrorMessage(
            error instanceof Error ? error.message : "Failed to load Solana inscription engine.",
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, []);

  // Encode active image to adaptive WebP (0.85 -> 0.75 if 10-12 chunks drop to <= 9).
  useEffect(() => {
    if (!modReady || !modRef.current || successRecord) return;
    let cancelled = false;
    setEncodingError(null);
    const mod = modRef.current;

    void mod
      .encodeImageForInscription(image.blob, image.seed)
      .then((result) => {
        if (cancelled) return;
        setEncoded(result);
        setFallbackCost(mod.estimateInscriptionCost(result.rowByteLength));
      })
      .catch((error) => {
        if (!cancelled) {
          setEncodingError(
            error instanceof Error
              ? error.message
              : image.blob.type.startsWith("audio/")
                ? "Could not prepare audio for inscription."
                : "Could not prepare image for inscription.",
          );
        }
      });

    return () => {
      cancelled = true;
    };
  }, [modReady, image.blob, image.seed, successRecord]);

  // Quote live Solana rent and cached burner status when encoded payload or RPC updates.
  useEffect(() => {
    if (!modReady || !modRef.current || !encoded || successRecord) return;
    let cancelled = false;
    const mod = modRef.current;
    const owner = wallet?.publicKey ?? null;
    const rowBytes = owner
      ? mod.buildFeedImageRow(encoded.dataUrl, owner).byteLength
      : encoded.rowByteLength;

    setQuoteLoading(true);
    void mod
      .quoteInscription({
        byteLength: rowBytes,
        owner,
        rpcUrl: activeRpcUrl,
      })
      .then((nextQuote) => {
        if (cancelled) return;
        setQuote(nextQuote);
        if (nextQuote.burnerBalanceLamports > 5_000) {
          setStrandedLamports(nextQuote.burnerBalanceLamports);
        }
      })
      .catch(() => {
        // Keep fallback estimate when live RPC quote is temporarily unreachable.
      })
      .finally(() => {
        if (!cancelled) setQuoteLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [modReady, encoded, wallet?.publicKey, activeRpcUrl, successRecord]);

  async function handleConnectWallet(walletId: string) {
    setErrorMessage(null);
    setSweepNotice(null);
    setConnectingWalletId(walletId);
    try {
      const connected = await connectSolanaWallet(walletId);
      setQuote(null);
      setWallet(connected);
      setWallets(listSolanaWallets());
      setPickingWallet(false);
    } catch (error) {
      setErrorMessage(error instanceof Error ? error.message : "Could not connect wallet.");
    } finally {
      setConnectingWalletId(null);
    }
  }

  async function handleDisconnectWallet() {
    setErrorMessage(null);
    setSweepNotice(null);
    setBurnerMayHoldSol(false);
    setStrandedLamports(0);
    await disconnectSolanaWallet();
    setQuote(null);
    setWallet(null);
    setWallets(listSolanaWallets());
    setPickingWallet(false);
  }

  function handleApplyRpc() {
    const trimmed = customRpcInput.trim();
    if (!trimmed) {
      setActiveRpcUrl(DEFAULT_SOLANA_RPC);
      return;
    }
    const sanitized = sanitizeHttpUrl(trimmed, DEFAULT_SOLANA_RPC);
    setActiveRpcUrl(sanitized);
    if (sanitized !== trimmed) {
      setCustomRpcInput(sanitized === DEFAULT_SOLANA_RPC ? "" : sanitized);
    }
  }

  function handleResetRpc() {
    setCustomRpcInput("");
    setActiveRpcUrl(DEFAULT_SOLANA_RPC);
  }

  async function handleInscribe() {
    if (!wallet || !encoded || isBusy) return;
    const mod = modRef.current ?? (await import("../iq-inscribe.ts"));
    modRef.current = mod;

    setErrorMessage(null);
    setSweepNotice(null);
    setPhase("inscribing");
    setProgress({
      stage: "deriving",
      label: "Deriving inscription burner (free signature)...",
      percent: 5,
    });

    try {
      const result = await mod.inscribeImageToProfile({
        wallet,
        encoded,
        rpcUrl: activeRpcUrl,
        onProgress: (event) => setProgress(event),
        onBurnerFunded: () => setBurnerMayHoldSol(true),
      });
      const record: InscribedImageRecord = {
        sig: result.sig,
        owner: result.owner,
        refundedLamports: result.refundedLamports,
      };
      setSuccessRecord(record);
      setLinks(result.links);
      setBurnerMayHoldSol(false);
      setStrandedLamports(0);
      setPhase("success");
      onInscribed(image.id, record);
    } catch (error) {
      setPhase("ready");
      setProgress(null);
      setErrorMessage(
        error instanceof Error
          ? error.message
          : mediaLabels.isAudio
            ? "Failed to inscribe audio on Solana."
            : "Failed to inscribe image on Solana.",
      );
      if (wallet.publicKey && mod.hasCachedBurner(wallet.publicKey)) {
        void mod
          .getDerivedBurnerBalance({ owner: wallet.publicKey, rpcUrl: activeRpcUrl })
          .then((bal) => {
            setStrandedLamports(bal);
            if (bal > 5_000) setBurnerMayHoldSol(true);
          })
          .catch(() => {});
      }
    }
  }

  async function handleSweepBurner() {
    if (!wallet || isBusy) return;
    const mod = modRef.current ?? (await import("../iq-inscribe.ts"));
    modRef.current = mod;

    setErrorMessage(null);
    setSweepNotice(null);
    setPhase("sweeping");
    setProgress({
      stage: "sweeping",
      label: "Sweeping leftover SOL back to your wallet...",
      percent: 50,
    });

    try {
      const { refundedLamports } = await mod.sweepDerivedBurner({
        wallet,
        rpcUrl: activeRpcUrl,
      });
      setStrandedLamports(0);
      setBurnerMayHoldSol(false);
      setQuote((prev) =>
        prev
          ? {
              ...prev,
              burnerBalanceLamports: 0,
              topUpShortfallLamports: prev.cost.totalFundingLamports,
            }
          : prev,
      );
      setSweepNotice(
        refundedLamports > 0
          ? `Swept ${formatSol(refundedLamports)} SOL back to your wallet.`
          : "Burner balance is already empty (nothing left to sweep).",
      );
    } catch (error) {
      setErrorMessage(
        error instanceof Error ? error.message : "Could not sweep SOL from burner.",
      );
    } finally {
      setPhase("ready");
      setProgress(null);
    }
  }

  async function handleCopyText(text: string, field: "profile" | "image") {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedField(field);
      window.setTimeout(() => {
        setCopiedField((prev) => (prev === field ? null : prev));
      }, 1500);
    } catch {
      setCopiedField(null);
    }
  }

  const mediaLabels = getInscribeMediaLabels(encoded?.mime ?? image.blob.type);
  const displayCost = quote?.cost ?? (!quoteLoading ? fallbackCost : null);
  const showSweepAction =
    Boolean(wallet) && !isBusy && (burnerMayHoldSol || strandedLamports > 5_000);
  const canSubmit = Boolean(wallet && encoded && !isBusy && !encodingError && !pickingWallet);

  return (
    <div
      className="modal-backdrop"
      role="presentation"
      onClick={() => {
        if (!isBusy) onClose();
      }}
    >
      <div
        className="modal-card modal-inscribe"
        role="dialog"
        aria-modal="true"
        aria-labelledby="inscribe-modal-title"
        data-testid="inscribe-modal"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="modal-header">
          <div className="inscribe-title-wrap">
            <h2 id="inscribe-modal-title" className="modal-title">
              {phase === "success" ? "Inscribed on Solana" : "Inscribe to Profile"}
            </h2>
          </div>
          <button
            type="button"
            className="icon-btn"
            aria-label="Close inscription modal"
            disabled={isBusy}
            onClick={onClose}
          >
            <CloseIcon size={18} />
          </button>
        </div>

        <div className="modal-body inscribe-body">
          <div className="inscribe-preview-row">
            {image.blob.type.startsWith("audio/") ? (
              <div className="inscribe-preview-thumb inscribe-preview-audio" aria-hidden="true">
                <MusicIcon size={24} />
              </div>
            ) : (
              <img
                src={image.objectUrl}
                alt={image.prompt}
                width={64}
                height={64}
                className="inscribe-preview-thumb"
              />
            )}
            <div className="inscribe-preview-meta">
              <p className="inscribe-preview-prompt">{image.prompt}</p>
              <div className="inscribe-preview-badges">
                {encoded ? (
                  <>
                    <span className="model-badge">
                      {encoded.mime === "audio/wav"
                        ? "WAV 32 kHz"
                        : encoded.mime === "image/webp"
                          ? "WebP 512x512"
                          : "PNG 512x512"}
                    </span>
                    <span className="model-badge">{formatBytes(encoded.imageBytes)}</span>
                    <span className="model-badge">
                      {encoded.chunks} {encoded.chunks === 1 ? "chunk" : "chunks"}
                    </span>
                  </>
                ) : phase === "success" ? (
                  <span className="model-badge inscribe-status-ok-badge">Permanent on-chain</span>
                ) : (
                  <span className="model-badge">
                    {image.blob.type.startsWith("audio/") ? "Preparing WAV..." : "Preparing WebP..."}
                  </span>
                )}
              </div>
            </div>
          </div>

          {phase === "success" && successRecord ? (
            <div className="inscribe-success-stack" data-testid="inscribe-success-view">
              <div className="inscribe-success-banner">
                <CheckIcon size={16} />
                <span>
                  Indexed on your IQ profile ({shortenSolanaAddress(successRecord.owner)}).
                  {successRecord.refundedLamports > 0
                    ? ` Swept ${formatSol(successRecord.refundedLamports)} SOL cushion back.`
                    : ""}
                </span>
              </div>

              {links ? (
                <>
                  <div className="inscribe-links-list">
                    <a
                      href={links.profileUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inscribe-link-row"
                      data-testid="inscribe-link-profile"
                    >
                      <span>View on IQ Profile</span>
                      <ArrowUpRightIcon size={14} />
                    </a>
                    <a
                      href={links.boardUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inscribe-link-row"
                      data-testid="inscribe-link-board"
                    >
                      <span>View on IQ Board</span>
                      <ArrowUpRightIcon size={14} />
                    </a>
                    <a
                      href={links.imageUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inscribe-link-row"
                      data-testid="inscribe-link-image"
                    >
                      <span>{mediaLabels.directLabel}</span>
                      <ArrowUpRightIcon size={14} />
                    </a>
                    <a
                      href={links.nftUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inscribe-link-row"
                      data-testid="inscribe-link-nft"
                    >
                      <span>Mint 1/1 NFT</span>
                      <ArrowUpRightIcon size={14} />
                    </a>
                    <a
                      href={links.solscanUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                      className="inscribe-link-row"
                      data-testid="inscribe-link-solscan"
                    >
                      <span>Solscan Tx</span>
                      <ArrowUpRightIcon size={14} />
                    </a>
                  </div>

                  <div className="inscribe-copy-row">
                    <button
                      type="button"
                      className="secondary-btn inscribe-copy-btn"
                      onClick={() => void handleCopyText(links.profileUrl, "profile")}
                    >
                      {copiedField === "profile" ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
                      <span>{copiedField === "profile" ? "Copied Profile" : "Copy Profile Link"}</span>
                    </button>
                    <button
                      type="button"
                      className="secondary-btn inscribe-copy-btn"
                      onClick={() => void handleCopyText(links.imageUrl, "image")}
                    >
                      {copiedField === "image" ? <CheckIcon size={14} /> : <CopyIcon size={14} />}
                      <span>{copiedField === "image" ? "Copied URL" : mediaLabels.copyUrlLabel}</span>
                    </button>
                  </div>
                </>
              ) : null}
            </div>
          ) : (
            <>
              {displayCost ? (
                <div className="inscribe-cost-card" data-testid="inscribe-cost-card">
                  <div className="inscribe-cost-row">
                    <span>Protocol + network ({displayCost.chunks} {displayCost.chunks === 1 ? "chunk" : "chunks"})</span>
                    <span className="inscribe-cost-val">
                      ~{formatSol(displayCost.protocolFeeLamports + displayCost.networkLamports)} SOL
                    </span>
                  </div>
                  <div className="inscribe-cost-row" data-testid="inscribe-app-fee-row">
                    <span>App fee</span>
                    <span
                      className={
                        displayCost.appFeeLamports === 0 || displayCost.feeDiscountPercent > 0
                          ? "inscribe-cost-val inscribe-cost-ok"
                          : "inscribe-cost-val"
                      }
                    >
                      {displayCost.feeDiscountPercent === 100
                        ? "0 SOL (100% off · 1M+ $WEIGHTS)"
                        : displayCost.appFeeLamports === 0
                          ? "0 SOL"
                          : displayCost.feeDiscountPercent === 50
                            ? `${formatSol(displayCost.appFeeLamports)} SOL (50% off · 100k+ $WEIGHTS)`
                            : `${formatSol(displayCost.appFeeLamports)} SOL`}
                    </span>
                  </div>
                  {displayCost.sessionRentLamports > 0 ? (
                    <div className="inscribe-cost-row">
                      <span>Session rent (10+ chunks)</span>
                      <span className="inscribe-cost-val">
                        ~{formatSol(displayCost.sessionRentLamports)} SOL
                      </span>
                    </div>
                  ) : null}
                  <div className="inscribe-cost-row">
                    <span>IQ burner setup</span>
                    <span
                      className={
                        quote?.burnerChecked && quote.isReturningUser
                          ? "inscribe-cost-val inscribe-cost-ok"
                          : "inscribe-cost-val"
                      }
                    >
                      {quote?.burnerChecked
                        ? quote.isReturningUser
                          ? "0 SOL (returning user)"
                          : `~${formatSol(displayCost.initRentLamports)} SOL`
                        : `0 SOL returning / ~${formatSol(displayCost.initRentLamports)} SOL new`}
                    </span>
                  </div>
                  <div className="inscribe-cost-row inscribe-cost-muted">
                    <span>Refundable funding cushion (sweeps back)</span>
                    <span className="inscribe-cost-val">
                      +{formatSol(displayCost.cushionLamports)} SOL
                    </span>
                  </div>
                  {quote && quote.burnerBalanceLamports > 5_000 ? (
                    <div className="inscribe-cost-row inscribe-cost-ok">
                      <span>Existing burner balance</span>
                      <span className="inscribe-cost-val inscribe-cost-inline-action">
                        -{formatSol(quote.burnerBalanceLamports)} SOL
                        {!isBusy ? (
                          <button
                            type="button"
                            className="inscribe-text-btn"
                            onClick={() => void handleSweepBurner()}
                          >
                            Sweep
                          </button>
                        ) : null}
                      </span>
                    </div>
                  ) : null}
                  <p className="inscribe-cost-note">
                    {quoteLoading
                      ? "Refreshing live Solana rent..."
                      : "Returning iqlabs.dev and inscribe.codes users reuse their burner and pay 0 init rent. Unused funding cushion sweeps back automatically."}
                  </p>
                  {!quoteLoading &&
                  displayCost.appFeeLamports > 0 &&
                  displayCost.feeDiscountPercent < 100 ? (
                    <p className="inscribe-cost-note" data-testid="inscribe-weights-tier-hint">
                      {displayCost.feeDiscountPercent === 50
                        ? "Hold 1M $WEIGHTS for 0 app fee."
                        : "Hold 100k $WEIGHTS for 50% off app fee, or 1M for 0 app fee."}
                    </p>
                  ) : null}
                </div>
              ) : encoded && quoteLoading ? (
                <div className="inscribe-cost-card" data-testid="inscribe-cost-card">
                  <p className="inscribe-cost-note">Checking live Solana rent...</p>
                </div>
              ) : null}

              <div className="inscribe-wallet-section">
                <div className="inscribe-section-head">
                  <span className="setting-label">Solana wallet</span>
                  {wallet && !pickingWallet && !isBusy ? (
                    <div className="inscribe-wallet-actions">
                      <button
                        type="button"
                        className="inscribe-text-btn"
                        onClick={() => {
                          setWallets(listSolanaWallets());
                          setPickingWallet(true);
                        }}
                      >
                        Switch
                      </button>
                      <button
                        type="button"
                        className="inscribe-text-btn"
                        onClick={() => void handleDisconnectWallet()}
                      >
                        Disconnect
                      </button>
                    </div>
                  ) : null}
                  {wallet && pickingWallet && !isBusy ? (
                    <button
                      type="button"
                      className="inscribe-text-btn"
                      onClick={() => setPickingWallet(false)}
                    >
                      Cancel
                    </button>
                  ) : null}
                </div>

                {wallet && !pickingWallet ? (
                  <div className="inscribe-wallet-bar" data-testid="inscribe-connected-wallet">
                    <div className="inscribe-wallet-identity">
                      {wallet.icon ? (
                        <img
                          src={wallet.icon}
                          alt=""
                          width={18}
                          height={18}
                          className="inscribe-wallet-icon"
                        />
                      ) : (
                        <WalletIcon size={16} />
                      )}
                      <span className="inscribe-wallet-name">{wallet.name}</span>
                    </div>
                    <span className="inscribe-wallet-addr">
                      {shortenSolanaAddress(wallet.publicKey ?? "")}
                    </span>
                  </div>
                ) : wallets.length > 0 ? (
                  <div className="inscribe-wallet-list" data-testid="inscribe-wallet-picker">
                    {wallets.map((item) => (
                      <button
                        key={item.id}
                        type="button"
                        className="inscribe-wallet-option"
                        disabled={isBusy || connectingWalletId !== null}
                        onClick={() => void handleConnectWallet(item.id)}
                      >
                        <span className="inscribe-wallet-identity">
                          {item.icon ? (
                            <img
                              src={item.icon}
                              alt=""
                              width={18}
                              height={18}
                              className="inscribe-wallet-icon"
                            />
                          ) : (
                            <WalletIcon size={16} />
                          )}
                          <span className="inscribe-wallet-name">{item.name}</span>
                        </span>
                        <span className="inscribe-wallet-status">
                          {connectingWalletId === item.id ? "Connecting..." : "Connect"}
                        </span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <div className="inscribe-wallet-empty">
                    <p className="inscribe-cost-note">
                      No Solana wallet detected. Install Phantom, Backpack, Solflare, or any Wallet Standard extension.
                    </p>
                    <button
                      type="button"
                      className="secondary-btn inscribe-refresh-btn"
                      onClick={() => setWallets(listSolanaWallets())}
                    >
                      <RefreshIcon size={13} />
                      <span>Refresh wallets</span>
                    </button>
                  </div>
                )}
              </div>

              <details className="inscribe-rpc-details">
                <summary className="inscribe-rpc-summary">
                  <ChevronRightIcon size={13} className="inscribe-rpc-chevron" />
                  <span>Custom RPC</span>
                  {activeRpcUrl !== DEFAULT_SOLANA_RPC ? (
                    <span className="inscribe-rpc-pill">Active</span>
                  ) : null}
                </summary>
                <div className="inscribe-rpc-body">
                  <label htmlFor="inscribe-custom-rpc" className="visually-hidden">
                    Custom Solana RPC URL
                  </label>
                  <input
                    id="inscribe-custom-rpc"
                    type="url"
                    className="modal-input"
                    disabled={isBusy}
                    value={customRpcInput}
                    onChange={(event) => setCustomRpcInput(event.target.value)}
                    onBlur={handleApplyRpc}
                    onKeyDown={(event) => {
                      if (event.key === "Enter") {
                        event.preventDefault();
                        handleApplyRpc();
                      }
                    }}
                    placeholder={DEFAULT_SOLANA_RPC}
                  />
                  <div className="inscribe-rpc-actions">
                    <button
                      type="button"
                      className="inscribe-text-btn"
                      disabled={isBusy}
                      onClick={handleApplyRpc}
                    >
                      Apply
                    </button>
                    {customRpcInput || activeRpcUrl !== DEFAULT_SOLANA_RPC ? (
                      <button
                        type="button"
                        className="inscribe-text-btn"
                        disabled={isBusy}
                        onClick={handleResetRpc}
                      >
                        Reset default
                      </button>
                    ) : null}
                  </div>
                </div>
              </details>

              {isBusy && progress ? (
                <div
                  className="inscribe-progress-box"
                  role="status"
                  aria-live="polite"
                  data-testid="inscribe-progress"
                >
                  <div className="inscribe-progress-head">
                    <span>{progress.label}</span>
                    <span className="inscribe-cost-val">{progress.percent}%</span>
                  </div>
                  <div className="load-progress-track">
                    <div
                      className="load-progress-fill"
                      style={{ width: `${Math.max(4, progress.percent)}%` }}
                    />
                  </div>
                  <p className="inscribe-cost-note">
                    Keep this window open until on-chain confirmation completes.
                  </p>
                </div>
              ) : null}

              {sweepNotice ? (
                <div className="inscribe-success-banner" role="status">
                  <CheckIcon size={15} />
                  <span>{sweepNotice}</span>
                </div>
              ) : null}

              {encodingError || errorMessage ? (
                <div className="inscribe-error-box" role="alert" data-testid="inscribe-error">
                  <p className="inscribe-error-text">{encodingError ?? errorMessage}</p>
                  <div className="inscribe-error-actions">
                    {canSubmit ? (
                      <button
                        type="button"
                        className="secondary-btn inscribe-inline-btn"
                        onClick={() => void handleInscribe()}
                      >
                        <RefreshIcon size={13} />
                        <span>Retry</span>
                      </button>
                    ) : null}
                    {showSweepAction ? (
                      <button
                        type="button"
                        className="secondary-btn inscribe-inline-btn"
                        data-testid="btn-sweep-burner"
                        onClick={() => void handleSweepBurner()}
                      >
                        <span>
                          {strandedLamports > 5_000
                            ? `Sweep ${formatSol(strandedLamports)} SOL`
                            : "Sweep burner SOL"}
                        </span>
                      </button>
                    ) : null}
                  </div>
                </div>
              ) : null}
            </>
          )}
        </div>

        <div className="modal-footer">
          {phase === "success" ? (
            <button type="button" className="primary-btn" onClick={onClose}>
              Done
            </button>
          ) : (
            <>
              <button
                type="button"
                className="secondary-btn"
                disabled={isBusy}
                onClick={onClose}
              >
                Cancel
              </button>
              <button
                type="button"
                className="primary-btn inscribe-submit-btn"
                disabled={!canSubmit}
                data-testid="btn-confirm-inscribe"
                onClick={() => void handleInscribe()}
              >
                <UploadIcon size={14} />
                <span>{isBusy ? "Inscribing..." : "Inscribe to Profile"}</span>
              </button>
            </>
          )}
        </div>
      </div>
    </div>
  );
}

export default InscribeModal;

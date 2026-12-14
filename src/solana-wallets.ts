// Zero-web3 Solana wallet discovery: prefers injected Phantom/Backpack for
// cross-site burner parity with iqlabs.dev, merged with Wallet Standard
// discovery, solana:mainnet account checks, and silent localStorage reconnect.

export const SOLANA_MAINNET = "solana:mainnet";
const REMEMBER_KEY = "weights_sol_wallet_v1";
const DISCONNECTED_SENTINEL = "disconnected";
const BASE58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";
const BASE58_MAP = new Int16Array(128).fill(-1);
for (let i = 0; i < BASE58_ALPHABET.length; i += 1) {
  BASE58_MAP[BASE58_ALPHABET.charCodeAt(i)] = i;
}

export interface WalletStandardAccount {
  readonly address: string;
  readonly publicKey?: Uint8Array;
  readonly chains?: readonly string[];
}

export interface WalletStandardWallet {
  readonly name: string;
  readonly icon?: string;
  readonly chains?: readonly string[];
  readonly accounts?: readonly WalletStandardAccount[];
  readonly features: Record<string, unknown>;
}

interface InjectedSolanaProvider {
  readonly publicKey?: { toBase58?: () => string; toString: () => string } | string | null;
  readonly isPhantom?: boolean;
  readonly isBackpack?: boolean;
  readonly isSolflare?: boolean;
  connect(opts?: { readonly onlyIfTrusted?: boolean }): Promise<unknown>;
  disconnect?(): Promise<unknown>;
  signMessage(message: Uint8Array): Promise<{ readonly signature: Uint8Array } | Uint8Array>;
  signTransaction<T>(tx: T): Promise<T>;
}

export interface SolanaWalletAdapter {
  readonly id: string;
  readonly name: string;
  readonly icon: string | null;
  readonly kind: "injected" | "standard";
  readonly publicKey: string | null;
  connect(opts?: { readonly silent?: boolean }): Promise<SolanaWalletAdapter>;
  disconnect(): Promise<void>;
  signMessage(message: Uint8Array): Promise<Uint8Array>;
  signSerializedTransaction(txBytes: Uint8Array): Promise<Uint8Array>;
  signTransactionObject?<T>(tx: T): Promise<T>;
}

const registeredStandard = new Map<string, WalletStandardWallet>();
const standardAdapters = new WeakMap<WalletStandardWallet, SolanaWalletAdapter>();
const changeListeners = new Set<() => void>();
let activeWallet: SolanaWalletAdapter | null = null;
let connectGeneration = 0;
let pendingRestore: Promise<SolanaWalletAdapter | null> | null = null;

function notifyChanged(): void {
  for (const listener of [...changeListeners]) {
    try {
      listener();
    } catch {
      // Ignore listener errors so other subscribers still update.
    }
  }
}

export function onWalletsChanged(listener: () => void): () => void {
  changeListeners.add(listener);
  return () => {
    changeListeners.delete(listener);
  };
}

function asBytes(input: unknown): Uint8Array | null {
  return ArrayBuffer.isView(input)
    ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
    : null;
}

export function encodeBase58(input: Uint8Array): string {
  if (!input.length) return "";
  let zeros = 0;
  while (zeros < input.length && input[zeros] === 0) zeros += 1;
  let value = 0n;
  for (let i = zeros; i < input.length; i += 1) {
    value = (value << 8n) | BigInt(input[i]);
  }
  let out = "";
  while (value > 0n) {
    out = BASE58_ALPHABET[Number(value % 58n)] + out;
    value /= 58n;
  }
  return "1".repeat(zeros) + out;
}

function decodeBase58Length(input: string): number {
  let ones = 0;
  while (ones < input.length && input[ones] === "1") ones += 1;
  let value = 0n;
  for (let i = ones; i < input.length; i += 1) {
    const code = input.charCodeAt(i);
    const digit = code < 128 ? BASE58_MAP[code] : -1;
    if (digit < 0) return -1;
    value = value * 58n + BigInt(digit);
  }
  let tail = 0;
  while (value > 0n) {
    tail += 1;
    value >>= 8n;
  }
  return ones + tail;
}

function isSolanaStandardWallet(w: unknown): w is WalletStandardWallet {
  if (!w || typeof w !== "object") return false;
  const candidate = w as Partial<WalletStandardWallet>;
  return Boolean(
    typeof candidate.name === "string" &&
      candidate.name &&
      candidate.features &&
      typeof candidate.features === "object" &&
      "standard:connect" in candidate.features &&
      Array.isArray(candidate.chains) &&
      candidate.chains.some((c) => typeof c === "string" && c.startsWith("solana:")),
  );
}

export function registerStandardWallets(...list: readonly unknown[]): () => void {
  let added = false;
  const unregisters: Array<() => void> = [];
  for (const item of list) {
    if (!isSolanaStandardWallet(item)) continue;
    const key = `std:${item.name}`;
    registeredStandard.set(key, item);
    added = true;
    unregisters.push(() => {
      if (registeredStandard.get(key) === item) {
        registeredStandard.delete(key);
        notifyChanged();
      }
    });
  }
  if (added) notifyChanged();
  return () => {
    for (const fn of unregisters) fn();
  };
}

const standardApi = Object.freeze({ register: registerStandardWallets });

if (typeof window !== "undefined" && typeof window.addEventListener === "function") {
  window.addEventListener("wallet-standard:register-wallet", (event: Event) => {
    try {
      const detail = (event as CustomEvent<unknown>).detail;
      if (typeof detail === "function") {
        (detail as (api: typeof standardApi) => void)(standardApi);
      }
    } catch {
      // Ignore malformed third-party wallet registration events.
    }
  });
  try {
    if (typeof CustomEvent === "function" && typeof window.dispatchEvent === "function") {
      window.dispatchEvent(new CustomEvent("wallet-standard:app-ready", { detail: standardApi }));
    }
  } catch {
    // Ignore environments without CustomEvent dispatch support.
  }
}

function declaredChains(account: WalletStandardAccount | null, wallet: WalletStandardWallet): readonly string[] {
  if (account && account.chains != null) {
    return Array.isArray(account.chains) ? account.chains : [];
  }
  return Array.isArray(wallet.chains) ? wallet.chains : [];
}

function verifyStandardAccount(
  account: WalletStandardAccount | null,
  expectedAddress: string | null,
  wallet: WalletStandardWallet,
): string {
  const name = wallet.name || "Wallet";
  if (!account) throw new Error(`${name} is not connected.`);
  if (typeof account.address !== "string" || decodeBase58Length(account.address) !== 32) {
    throw new Error(`${name} returned an invalid Solana account address.`);
  }
  if (expectedAddress && account.address !== expectedAddress) {
    throw new Error(`${name} connected account does not match active address.`);
  }
  if (account.publicKey != null) {
    const rawKey = asBytes(account.publicKey);
    if (!rawKey || rawKey.length !== 32 || encodeBase58(rawKey) !== account.address) {
      throw new Error(`${name} account publicKey bytes do not match account address.`);
    }
  }
  if (!declaredChains(account, wallet).includes(SOLANA_MAINNET)) {
    throw new Error(
      `${name} is not connected to Solana mainnet (${SOLANA_MAINNET}). Switch your wallet network to mainnet and try again.`,
    );
  }
  return account.address;
}

function createStandardAdapter(wallet: WalletStandardWallet): SolanaWalletAdapter {
  const cached = standardAdapters.get(wallet);
  if (cached) return cached;

  let account: WalletStandardAccount | null = null;
  let pubkey: string | null = null;
  const features = wallet.features;

  const adapter: SolanaWalletAdapter = {
    id: `std:${wallet.name}`,
    name: wallet.name,
    icon: wallet.icon || null,
    kind: "standard",
    get publicKey() {
      return pubkey;
    },
    async connect(opts) {
      const feature = features["standard:connect"] as {
        connect(input?: { readonly silent?: boolean }): Promise<{ readonly accounts?: readonly WalletStandardAccount[] } | undefined>;
      };
      const res = await feature.connect(opts?.silent ? { silent: true } : undefined);
      const list = (res?.accounts?.length ? res.accounts : wallet.accounts) ?? [];
      const chosen = list.find((item) => declaredChains(item, wallet).includes(SOLANA_MAINNET)) ?? list[0] ?? null;
      if (!chosen) throw new Error("Select a Solana mainnet account in your wallet.");
      pubkey = verifyStandardAccount(chosen, null, wallet);
      account = chosen;
      return adapter;
    },
    async signMessage(message) {
      const feature = features["solana:signMessage"] as
        | { signMessage(input: { account: WalletStandardAccount; message: Uint8Array }): Promise<Array<{ signature: Uint8Array }>> }
        | undefined;
      if (!feature) throw new Error(`${wallet.name} cannot sign messages.`);
      if (!pubkey || !account) throw new Error(`${wallet.name} is not connected.`);
      verifyStandardAccount(account, pubkey, wallet);
      const [out] = await feature.signMessage({ account, message });
      const sig = asBytes(out?.signature);
      if (!sig || !sig.length) throw new Error(`${wallet.name} did not return a message signature.`);
      return sig;
    },
    async signSerializedTransaction(txBytes) {
      const feature = features["solana:signTransaction"] as
        | {
            signTransaction(input: {
              account: WalletStandardAccount;
              transaction: Uint8Array;
              chain: string;
            }): Promise<Array<{ signedTransaction: Uint8Array }>>;
          }
        | undefined;
      if (!feature) throw new Error(`${wallet.name} cannot sign transactions.`);
      if (!pubkey || !account) throw new Error(`${wallet.name} is not connected.`);
      verifyStandardAccount(account, pubkey, wallet);
      const [out] = await feature.signTransaction({
        account,
        transaction: txBytes,
        chain: SOLANA_MAINNET,
      });
      const signed = asBytes(out?.signedTransaction);
      if (!signed || !signed.length) {
        throw new Error(`${wallet.name} did not return signed transaction bytes.`);
      }
      return signed;
    },
    async disconnect() {
      account = null;
      pubkey = null;
      const feature = features["standard:disconnect"] as { disconnect(): Promise<void> } | undefined;
      if (feature) {
        await feature.disconnect().catch(() => {});
      }
    },
  };

  try {
    const events = features["standard:events"] as
      | { on(event: "change", cb: (props: { accounts?: readonly WalletStandardAccount[] }) => void): () => void }
      | undefined;
    if (events && typeof events.on === "function") {
      events.on("change", (props) => {
        if (!props || !("accounts" in props)) return;
        const list = props.accounts ?? [];
        const next = list.find((item) => declaredChains(item, wallet).includes(SOLANA_MAINNET)) ?? list[0] ?? null;
        if (!next) {
          if (pubkey) {
            account = null;
            pubkey = null;
            if (activeWallet === adapter) activeWallet = null;
            notifyChanged();
          }
          return;
        }
        try {
          const verified = verifyStandardAccount(next, null, wallet);
          if (verified !== pubkey) {
            account = next;
            pubkey = verified;
            notifyChanged();
          }
        } catch {
          if (pubkey) {
            account = null;
            pubkey = null;
            if (activeWallet === adapter) activeWallet = null;
            notifyChanged();
          }
        }
      });
    }
  } catch {
    // Ignore optional standard:events registration failures.
  }

  standardAdapters.set(wallet, adapter);
  return adapter;
}

function readProviderPubkey(provider: InjectedSolanaProvider): string | null {
  const pk = provider.publicKey;
  if (!pk) return null;
  const value =
    typeof pk === "string"
      ? pk
      : typeof pk.toBase58 === "function"
        ? pk.toBase58()
        : typeof pk.toString === "function"
          ? pk.toString()
          : "";
  return value && decodeBase58Length(value) === 32 ? value : null;
}

function createInjectedAdapter(
  provider: InjectedSolanaProvider,
  name: string,
  icon: string | null,
): SolanaWalletAdapter {
  return {
    id: `inj:${name}`,
    name,
    icon,
    kind: "injected",
    get publicKey() {
      return readProviderPubkey(provider);
    },
    async connect(opts) {
      await provider.connect(opts?.silent ? { onlyIfTrusted: true } : undefined);
      if (!readProviderPubkey(provider)) {
        throw new Error(`${name} did not return a connected account.`);
      }
      return this;
    },
    async signMessage(message) {
      const out = await provider.signMessage(message);
      const sig = asBytes(out) ?? asBytes((out as { signature?: unknown } | null)?.signature);
      if (!sig || !sig.length) throw new Error(`${name} did not return a message signature.`);
      return sig;
    },
    async signSerializedTransaction() {
      throw new Error(`${name} requires a Transaction object for signing.`);
    },
    signTransactionObject<T>(tx: T) {
      return provider.signTransaction(tx);
    },
    async disconnect() {
      if (typeof provider.disconnect === "function") {
        await provider.disconnect().catch(() => {});
      }
    },
  };
}

export function listSolanaWallets(): SolanaWalletAdapter[] {
  const win =
    typeof window !== "undefined"
      ? (window as unknown as {
          readonly phantom?: { readonly solana?: InjectedSolanaProvider };
          readonly backpack?: InjectedSolanaProvider;
          readonly solflare?: InjectedSolanaProvider;
          readonly solana?: InjectedSolanaProvider;
        })
      : null;
  const standardIcons = new Map<string, string>();
  for (const w of registeredStandard.values()) {
    if (w.icon) standardIcons.set(w.name.toLowerCase(), w.icon);
  }

  const options = new Map<string, SolanaWalletAdapter>();

  // Prefer injected Phantom and Backpack first so returning iqlabs.dev users
  // derive the exact same deterministic burner keypair.
  const phantom = win?.phantom?.solana;
  if (typeof phantom?.connect === "function") {
    options.set("phantom", createInjectedAdapter(phantom, "Phantom", standardIcons.get("phantom") ?? null));
  }
  const backpack = win?.backpack;
  if (typeof backpack?.connect === "function") {
    options.set("backpack", createInjectedAdapter(backpack, "Backpack", standardIcons.get("backpack") ?? null));
  }

  for (const wallet of registeredStandard.values()) {
    const key = wallet.name.toLowerCase();
    if (!options.has(key)) {
      options.set(key, createStandardAdapter(wallet));
    }
  }

  const solflare = win?.solflare;
  if (typeof solflare?.connect === "function" && !options.has("solflare")) {
    options.set("solflare", createInjectedAdapter(solflare, "Solflare", standardIcons.get("solflare") ?? null));
  }

  if (!options.size && typeof win?.solana?.connect === "function") {
    const fallbackName = win.solana.isPhantom
      ? "Phantom"
      : win.solana.isBackpack
        ? "Backpack"
        : win.solana.isSolflare
          ? "Solflare"
          : "Solana Wallet";
    options.set(fallbackName.toLowerCase(), createInjectedAdapter(win.solana, fallbackName, null));
  }

  return [...options.values()].sort((a, b) => a.name.localeCompare(b.name));
}

export function getActiveWallet(): SolanaWalletAdapter | null {
  return activeWallet && activeWallet.publicKey ? activeWallet : null;
}

export async function connectSolanaWallet(walletId: string): Promise<SolanaWalletAdapter> {
  const list = listSolanaWallets();
  if (!list.length) {
    throw new Error("No Solana wallet found. Install Phantom, Backpack, Solflare, or any Wallet Standard wallet.");
  }
  const pick = list.find((w) => w.id === walletId);
  if (!pick) throw new Error("Selected wallet is no longer available.");
  const req = ++connectGeneration;
  const connected = await pick.connect();
  if (req !== connectGeneration) {
    throw new Error("Wallet selection changed. Try again.");
  }
  if (!connected.publicKey) {
    throw new Error(`${pick.name} did not return an account.`);
  }
  activeWallet = connected;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(REMEMBER_KEY, connected.id);
    }
  } catch {
    // Ignore storage errors.
  }
  notifyChanged();
  return connected;
}

export async function restoreSolanaWallet(): Promise<SolanaWalletAdapter | null> {
  const existing = getActiveWallet();
  if (existing) return existing;
  if (pendingRestore) return pendingRestore;
  let savedId: string | null = null;
  try {
    if (typeof localStorage !== "undefined") {
      savedId = localStorage.getItem(REMEMBER_KEY);
    }
  } catch {
    return null;
  }
  if (!savedId || savedId === DISCONNECTED_SENTINEL) return null;

  const list = listSolanaWallets();
  let pick = list.find((w) => w.id === savedId);
  if (!pick && (savedId.startsWith("inj:") || savedId.startsWith("std:"))) {
    const savedName = savedId.slice(4).toLowerCase();
    pick = list.find((w) => w.name.toLowerCase() === savedName);
  }
  if (!pick) return null;

  const req = connectGeneration;
  pendingRestore = pick
    .connect({ silent: true })
    .then((connected) => {
      if (req === connectGeneration && connected.publicKey) {
        activeWallet = connected;
        try {
          if (typeof localStorage !== "undefined" && connected.id !== savedId) {
            localStorage.setItem(REMEMBER_KEY, connected.id);
          }
        } catch {
          // Ignore storage errors.
        }
        notifyChanged();
      }
      return getActiveWallet();
    })
    .catch(() => null)
    .finally(() => {
      pendingRestore = null;
    });

  return pendingRestore;
}

export async function disconnectSolanaWallet(): Promise<void> {
  const previous = activeWallet;
  connectGeneration += 1;
  activeWallet = null;
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(REMEMBER_KEY, DISCONNECTED_SENTINEL);
    }
  } catch {
    // Ignore storage errors.
  }
  notifyChanged();
  try {
    await previous?.disconnect();
  } catch {
    // Session is already cleared locally.
  }
}

export function shortenSolanaAddress(address: string): string {
  if (address.length <= 12) return address;
  return `${address.slice(0, 4)}...${address.slice(-4)}`;
}

export function formatSol(lamports: number): string {
  return (Math.max(0, lamports) / 1_000_000_000).toFixed(4);
}

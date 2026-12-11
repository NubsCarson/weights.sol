import {
  DEFAULT_GATEWAY,
  DEFAULT_MAX_TOKENS_FAST,
  DEFAULT_N_CTX,
  FALLBACK_GATEWAY,
} from "./config.ts";

export const DEFAULT_SOLANA_RPC = "https://solana-rpc.publicnode.com";
const SETTINGS_STORAGE_KEY = "weights_sol_settings_v1";

export type ContextSizeOption = 1024 | 2048 | 4096;

export interface AppSettings {
  readonly primaryGateway: string;
  readonly fallbackGateway: string;
  readonly solanaRpcUrl: string;
  readonly strictSha256: boolean;
  readonly temperature: number;
  readonly contextSize: ContextSizeOption;
  readonly maxTokens: number;
}

export const DEFAULT_SETTINGS: AppSettings = {
  primaryGateway: DEFAULT_GATEWAY,
  fallbackGateway: FALLBACK_GATEWAY,
  solanaRpcUrl: DEFAULT_SOLANA_RPC,
  strictSha256: false,
  temperature: 0.55,
  contextSize: DEFAULT_N_CTX as ContextSizeOption,
  maxTokens: DEFAULT_MAX_TOKENS_FAST,
};

export function sanitizeHttpUrl(value: unknown, fallback: string): string {
  if (typeof value !== "string") return fallback;
  const trimmed = value.trim().replace(/\/+$/, "");
  if (!trimmed) return fallback;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol === "https:" || parsed.protocol === "http:") {
      return trimmed;
    }
  } catch {
    // invalid URL
  }
  return fallback;
}

function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
  if (typeof value !== "number" || !Number.isFinite(value)) return fallback;
  return Math.min(max, Math.max(min, value));
}

function normalizeContextSize(value: unknown): ContextSizeOption {
  if (value === 1024 || value === 2048 || value === 4096) return value;
  return 2048;
}

export function normalizeSettings(raw: unknown): AppSettings {
  if (!raw || typeof raw !== "object") {
    return DEFAULT_SETTINGS;
  }
  const rec = raw as Record<string, unknown>;
  return {
    primaryGateway: sanitizeHttpUrl(rec.primaryGateway, DEFAULT_SETTINGS.primaryGateway),
    fallbackGateway: sanitizeHttpUrl(rec.fallbackGateway, DEFAULT_SETTINGS.fallbackGateway),
    solanaRpcUrl: sanitizeHttpUrl(rec.solanaRpcUrl, DEFAULT_SETTINGS.solanaRpcUrl),
    strictSha256: typeof rec.strictSha256 === "boolean" ? rec.strictSha256 : false,
    temperature: Number(clampNumber(rec.temperature, 0, 1.5, DEFAULT_SETTINGS.temperature).toFixed(2)),
    contextSize: normalizeContextSize(rec.contextSize),
    maxTokens: Math.round(clampNumber(rec.maxTokens, 128, 2048, DEFAULT_SETTINGS.maxTokens)),
  };
}

export function loadSettings(): AppSettings {
  if (typeof localStorage === "undefined") return DEFAULT_SETTINGS;
  try {
    const raw = localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    return normalizeSettings(JSON.parse(raw));
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function saveSettings(settings: AppSettings): void {
  if (typeof localStorage === "undefined") return;
  try {
    localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(normalizeSettings(settings)));
  } catch {
    // ignore storage quota errors
  }
}

export type ModelOrigin = "verified" | "community" | "direct";

export type DeviceCompatibility = "phone-desktop" | "desktop-recommended";

export type ThemeChoice = "system" | "dark" | "light";

export interface ModelEntry {
  readonly id: string;
  readonly name: string;
  readonly displayName: string;
  readonly shortName?: string;
  readonly family: string;
  readonly quantization: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly verified: boolean;
  readonly origin: ModelOrigin;
  readonly supportsThinking?: boolean;
  readonly summary?: string;
  readonly sourceSig?: string;
  readonly manifestSig?: string;
  readonly infoHash?: string;
  readonly localPath?: string;
}

export interface ChatMessage {
  readonly id: string;
  readonly role: "user" | "assistant";
  readonly content: string;
  readonly attachmentNames?: readonly string[];
  readonly thinking?: string;
  readonly thinkingTokenCount?: number;
  readonly isThinkingOpen?: boolean;
  readonly isStreaming?: boolean;
  readonly createdAt: number;
  readonly tokensPerSecond?: number;
  readonly tokenCount?: number;
  readonly modelName?: string;
}

export interface ChatThread {
  readonly id: string;
  readonly title: string;
  readonly modelId?: string;
  readonly createdAt: number;
  readonly updatedAt: number;
  readonly messages: readonly ChatMessage[];
}

export interface BoardSyncResult {
  readonly models: readonly ModelEntry[];
  readonly gatewayUsed: string;
  readonly totalSignatures: number;
  readonly error?: string;
}

export interface GgufHeaderCheck {
  readonly valid: boolean;
  readonly rangeSupported: boolean;
  readonly totalBytes: number | null;
  readonly magic: string;
}

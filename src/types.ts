export type ModelOrigin = "verified" | "community" | "direct";

export type DeviceCompatibility = "phone-desktop" | "desktop-recommended";

export interface ModelEntry {
  readonly id: string;
  readonly name: string;
  readonly displayName: string;
  readonly family: string;
  readonly quantization: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly verified: boolean;
  readonly origin: ModelOrigin;
  readonly summary?: string;
  readonly sourceSig?: string;
  readonly manifestSig?: string;
  readonly infoHash?: string;
  readonly localPath?: string;
}

export type ChatMode = "raw" | "eliza";

export interface ChatMessage {
  readonly id: string;
  readonly role: "user" | "assistant";
  readonly content: string;
  readonly createdAt: number;
  readonly tokensPerSecond?: number;
  readonly tokenCount?: number;
  readonly modelName?: string;
  readonly characterName?: string;
}

export interface ElizaMessageTurn {
  readonly user: string;
  readonly content: {
    readonly text: string;
  };
}

export interface ElizaCharacter {
  readonly name: string;
  readonly system?: string;
  readonly bio?: string | readonly string[];
  readonly lore?: readonly string[];
  readonly adjectives?: readonly string[];
  readonly topics?: readonly string[];
  readonly style?: {
    readonly all?: readonly string[];
    readonly chat?: readonly string[];
    readonly post?: readonly string[];
  };
  readonly messageExamples?: readonly (readonly ElizaMessageTurn[])[];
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

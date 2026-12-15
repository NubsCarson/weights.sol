export type AppMode = "chat" | "image";

export type ImageBackend = "webgpu" | "wasm";

export type VoiceTtsModelId = "kokoro-82m-q8" | "kitten-nano-0.8-int8";

export interface VoiceAssetSpec {
  readonly key: string;
  readonly filename: string;
  readonly label: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly localPath: string;
  readonly sourceSig?: string;
}

export interface TtsVoicePreset {
  readonly id: string;
  readonly label: string;
  readonly accent: string;
  readonly gender: "female" | "male";
  readonly speedPrior?: number;
  readonly asset: VoiceAssetSpec;
}

export interface VoiceTtsModelSpec {
  readonly id: VoiceTtsModelId;
  readonly displayName: string;
  readonly shortName: string;
  readonly tagline: string;
  readonly sampleRate: number;
  readonly modelAsset: VoiceAssetSpec;
  readonly voices: readonly TtsVoicePreset[];
}

export interface SdxsAssetSpec {
  readonly key: "textEncoder" | "unet" | "vaeDecoder" | "vocab" | "merges";
  readonly filename: string;
  readonly label: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly localPath: string;
  readonly sourceSig?: string;
}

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
  readonly origin: "verified" | "community" | "direct";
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

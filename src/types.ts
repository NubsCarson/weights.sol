export type AppMode = "chat" | "image" | "music";

export type ComposerTool = "chat" | "image" | "music";

export type ImageBackend = "webgpu" | "wasm";

export type ImageModelId = "sdxs-512" | "sd-turbo-4step";

export type ImageVaeQuality = "hd" | "fast";

export interface InscribedMediaRecord {
  readonly sig: string;
  readonly owner: string;
  readonly refundedLamports: number;
}

export interface UpscaledImageMeta {
  readonly scale: 2 | 4;
  readonly elapsedMs: number;
  readonly backend: ImageBackend;
}

export interface GeneratedImagePayload {
  readonly id: string;
  readonly prompt: string;
  readonly seed: number;
  readonly modelId: ImageModelId;
  readonly backend: ImageBackend;
  readonly elapsedMs: number;
  readonly vaeQuality?: ImageVaeQuality;
  readonly width?: number;
  readonly height?: number;
  readonly upscaled?: UpscaledImageMeta;
  readonly blob: Blob;
  readonly objectUrl: string;
  readonly inscription?: InscribedMediaRecord;
}

export interface GeneratedAudioPayload {
  readonly id: string;
  readonly prompt: string;
  readonly seed: number;
  readonly durationSec: number;
  readonly elapsedMs: number;
  readonly backend: ImageBackend;
  readonly blob: Blob;
  readonly objectUrl: string;
  readonly peaks: readonly number[];
  readonly inscription?: InscribedMediaRecord;
}

export interface InlineMediaProgress {
  readonly kind: "image" | "music";
  readonly label: string;
  readonly percent: number;
  readonly detail?: string;
}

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

export interface SdxsFullVaeAssetSpec {
  readonly key: string;
  readonly filename: string;
  readonly label: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly localPath: string;
  readonly sourceSig?: string;
}

export interface UpscalerAssetSpec {
  readonly key: string;
  readonly filename: string;
  readonly label: string;
  readonly bytes: number;
  readonly sha256: string;
  readonly localPath: string;
  readonly sourceSig?: string;
}

export interface UpscalerModelSpec {
  readonly id: string;
  readonly displayName: string;
  readonly shortName: string;
  readonly nativeScale: 4;
  readonly summary: string;
  readonly totalBytes: number;
  readonly model: UpscalerAssetSpec;
}

export interface PocketTtsModelSpec {
  readonly id: "pocket-tts-100m-int8";
  readonly displayName: string;
  readonly shortName: string;
  readonly tagline: string;
  readonly sampleRate: number;
  readonly frameRate: number;
  readonly conditioningDim: number;
  readonly maxReferenceSec: number;
  readonly totalBytes: number;
  readonly meta: VoiceAssetSpec;
  readonly mimiEncoder: VoiceAssetSpec;
  readonly textConditioner: VoiceAssetSpec;
  readonly flowLmMain: VoiceAssetSpec;
  readonly flowLmFlow: VoiceAssetSpec;
  readonly mimiDecoder: VoiceAssetSpec;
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
  readonly imageDataUrl?: string;
  readonly imageName?: string;
  readonly generatedImage?: GeneratedImagePayload;
  readonly generatedAudio?: GeneratedAudioPayload;
  readonly mediaProgress?: InlineMediaProgress;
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

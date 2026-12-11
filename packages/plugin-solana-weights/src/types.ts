export const MODEL_TYPES = {
  TEXT_SMALL: "TEXT_SMALL",
  TEXT_LARGE: "TEXT_LARGE",
} as const;

export type SolanaModelType = (typeof MODEL_TYPES)[keyof typeof MODEL_TYPES];

export type InferenceBackend = "llama-cpp" | "node-llama-cpp" | "ollama";

export interface GenerateTextParams {
  readonly prompt: string;
  readonly system?: string;
  readonly temperature?: number;
  readonly maxTokens?: number;
  readonly stopSequences?: readonly string[];
}

export interface IAgentRuntime {
  getSetting?: (key: string) => string | undefined;
  registerModel?: (
    modelType: string,
    handler: ModelHandler,
    provider: string,
    priority?: number,
  ) => void;
}

export type ModelHandler = (
  runtime: IAgentRuntime,
  params: GenerateTextParams,
) => Promise<string>;

export interface SolanaInferenceAdapter {
  readonly name: string;
  generate(modelPath: string, params: GenerateTextParams): Promise<string>;
}

export interface SolanaWeightsPluginConfig {
  readonly modelSig?: string;
  readonly infoHash?: string;
  readonly gatewayUrl?: string;
  readonly fallbackGatewayUrl?: string;
  readonly boardPda?: string;
  readonly expectedSha256?: string;
  readonly cacheDir?: string;
  readonly fileName?: string;
  readonly chunkBytes?: number;
  readonly backend?: InferenceBackend;
  readonly llamaServerUrl?: string;
  readonly ollamaUrl?: string;
  readonly ollamaModel?: string;
  readonly adapter?: SolanaInferenceAdapter;
}

export interface ElizaPlugin {
  readonly name: string;
  readonly description: string;
  readonly models: Record<SolanaModelType, ModelHandler>;
  init?: (config: Record<string, string | undefined>, runtime?: IAgentRuntime) => Promise<void>;
}

export interface VerifiedDownloadResult {
  readonly filePath: string;
  readonly sha256: string;
  readonly bytes: number;
  readonly fromCache: boolean;
  readonly gatewayUsed: string;
  readonly sourceSig: string;
  readonly rangeRequestsUsed: number;
}

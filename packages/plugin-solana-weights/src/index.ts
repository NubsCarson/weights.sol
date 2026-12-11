import {
  DEFAULT_BOARD_PDA,
  DEFAULT_SOLANA_GATEWAY,
  downloadVerifiedSolanaModel,
  FALLBACK_SOLANA_GATEWAY,
  resolveSolanaModelFromInfoHash,
  Sha256MismatchError,
} from "./downloader.js";
import {
  createLlamaServerAdapter,
  createNodeLlamaCppAdapter,
  createOllamaAdapter,
  resolveInferenceAdapter,
} from "./provider.js";
import {
  MODEL_TYPES,
  type ElizaPlugin,
  type GenerateTextParams,
  type IAgentRuntime,
  type InferenceBackend,
  type ModelHandler,
  type SolanaInferenceAdapter,
  type SolanaModelType,
  type SolanaWeightsPluginConfig,
  type VerifiedDownloadResult,
} from "./types.js";

function readSetting(
  runtime: IAgentRuntime | undefined,
  overrides: Record<string, string | undefined>,
  key: string,
): string | undefined {
  return runtime?.getSetting?.(key) ?? overrides[key] ?? process.env[key];
}

export function createSolanaWeightsPlugin(
  pluginConfig: SolanaWeightsPluginConfig = {},
): ElizaPlugin {
  let cachedDownload: VerifiedDownloadResult | null = null;
  let runtimeSettings: Record<string, string | undefined> = {};

  async function ensureModelPath(runtime?: IAgentRuntime): Promise<string> {
    if (cachedDownload) {
      return cachedDownload.filePath;
    }

    const modelSig =
      pluginConfig.modelSig ?? readSetting(runtime, runtimeSettings, "SOLANA_MODEL_SIG");
    const infoHash =
      pluginConfig.infoHash ?? readSetting(runtime, runtimeSettings, "SOLANA_MODEL_INFOHASH");
    const gatewayUrl =
      pluginConfig.gatewayUrl ??
      readSetting(runtime, runtimeSettings, "SOLANA_GATEWAY_URL") ??
      DEFAULT_SOLANA_GATEWAY;
    const fallbackGatewayUrl =
      pluginConfig.fallbackGatewayUrl ??
      readSetting(runtime, runtimeSettings, "SOLANA_FALLBACK_GATEWAY_URL") ??
      FALLBACK_SOLANA_GATEWAY;
    const expectedSha256 =
      pluginConfig.expectedSha256 ?? readSetting(runtime, runtimeSettings, "SOLANA_MODEL_SHA256");
    const cacheDir =
      pluginConfig.cacheDir ?? readSetting(runtime, runtimeSettings, "SOLANA_MODEL_CACHE_DIR");
    const boardPda =
      pluginConfig.boardPda ??
      readSetting(runtime, runtimeSettings, "SOLANA_BOARD_PDA") ??
      DEFAULT_BOARD_PDA;

    cachedDownload = await downloadVerifiedSolanaModel({
      modelSig,
      infoHash,
      gatewayUrl,
      fallbackGatewayUrl,
      boardPda,
      expectedSha256,
      cacheDir,
      fileName: pluginConfig.fileName,
      chunkBytes: pluginConfig.chunkBytes,
    });
    return cachedDownload.filePath;
  }

  function buildHandler(): ModelHandler {
    return async (runtime: IAgentRuntime, params: GenerateTextParams): Promise<string> => {
      const modelPath = await ensureModelPath(runtime);
      const backend = (pluginConfig.backend ??
        readSetting(runtime, runtimeSettings, "SOLANA_INFERENCE_BACKEND") ??
        "llama-cpp") as InferenceBackend;
      const adapter = resolveInferenceAdapter({
        backend,
        llamaServerUrl:
          pluginConfig.llamaServerUrl ??
          readSetting(runtime, runtimeSettings, "SOLANA_LLAMA_SERVER_URL"),
        ollamaUrl:
          pluginConfig.ollamaUrl ?? readSetting(runtime, runtimeSettings, "SOLANA_OLLAMA_URL"),
        ollamaModel:
          pluginConfig.ollamaModel ?? readSetting(runtime, runtimeSettings, "SOLANA_OLLAMA_MODEL"),
        adapter: pluginConfig.adapter,
      });
      return adapter.generate(modelPath, params);
    };
  }

  const handler = buildHandler();

  return {
    name: "plugin-solana-weights",
    description:
      "Loads SHA-256 verified open-weight GGUF models directly from Solana IQ gateways and Forever Magnet manifests for ElizaOS TEXT_SMALL and TEXT_LARGE inference.",
    models: {
      [MODEL_TYPES.TEXT_SMALL]: handler,
      [MODEL_TYPES.TEXT_LARGE]: handler,
    },
    async init(config: Record<string, string | undefined>, runtime?: IAgentRuntime): Promise<void> {
      runtimeSettings = { ...config };
      if (runtime?.registerModel) {
        runtime.registerModel(MODEL_TYPES.TEXT_SMALL, handler, "solana-weights", 10);
        runtime.registerModel(MODEL_TYPES.TEXT_LARGE, handler, "solana-weights", 10);
      }
    },
  };
}

export const solanaWeightsPlugin: ElizaPlugin = createSolanaWeightsPlugin();

export {
  DEFAULT_BOARD_PDA,
  DEFAULT_SOLANA_GATEWAY,
  FALLBACK_SOLANA_GATEWAY,
  MODEL_TYPES,
  Sha256MismatchError,
  createLlamaServerAdapter,
  createNodeLlamaCppAdapter,
  createOllamaAdapter,
  downloadVerifiedSolanaModel,
  resolveInferenceAdapter,
  resolveSolanaModelFromInfoHash,
};

export type {
  ElizaPlugin,
  GenerateTextParams,
  IAgentRuntime,
  InferenceBackend,
  ModelHandler,
  SolanaInferenceAdapter,
  SolanaModelType,
  SolanaWeightsPluginConfig,
  VerifiedDownloadResult,
};

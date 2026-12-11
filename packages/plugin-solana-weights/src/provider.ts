import type {
  GenerateTextParams,
  InferenceBackend,
  SolanaInferenceAdapter,
} from "./types.js";

export function createLlamaServerAdapter(baseUrl = "http://127.0.0.1:8080"): SolanaInferenceAdapter {
  const endpoint = `${baseUrl.replace(/\/+$/, "")}/v1/chat/completions`;
  return {
    name: "llama-cpp",
    async generate(modelPath: string, params: GenerateTextParams): Promise<string> {
      const messages: Array<{ role: "system" | "user"; content: string }> = [];
      if (params.system) {
        messages.push({ role: "system", content: params.system });
      }
      messages.push({ role: "user", content: params.prompt });

      const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: modelPath,
          messages,
          temperature: params.temperature ?? 0.7,
          max_tokens: params.maxTokens ?? 512,
          stop: params.stopSequences,
        }),
      });
      if (!response.ok) {
        throw new Error(`llama.cpp server returned HTTP ${response.status}.`);
      }
      const data = (await response.json()) as {
        choices?: Array<{ message?: { content?: string } }>;
      };
      return data.choices?.[0]?.message?.content?.trim() ?? "";
    },
  };
}

export function createOllamaAdapter(
  baseUrl = "http://127.0.0.1:11434",
  defaultModel?: string,
): SolanaInferenceAdapter {
  const endpoint = `${baseUrl.replace(/\/+$/, "")}/api/chat`;
  return {
    name: "ollama",
    async generate(modelPath: string, params: GenerateTextParams): Promise<string> {
      const messages: Array<{ role: "system" | "user"; content: string }> = [];
      if (params.system) {
        messages.push({ role: "system", content: params.system });
      }
      messages.push({ role: "user", content: params.prompt });

      const response = await fetch(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model: defaultModel || modelPath,
          messages,
          stream: false,
          options: {
            temperature: params.temperature ?? 0.7,
            num_predict: params.maxTokens ?? 512,
          },
        }),
      });
      if (!response.ok) {
        throw new Error(`Ollama server returned HTTP ${response.status}.`);
      }
      const data = (await response.json()) as { message?: { content?: string } };
      return data.message?.content?.trim() ?? "";
    },
  };
}

export function createNodeLlamaCppAdapter(): SolanaInferenceAdapter {
  return {
    name: "node-llama-cpp",
    async generate(modelPath: string, params: GenerateTextParams): Promise<string> {
      const moduleName = "node-llama-cpp";
      const mod = (await import(moduleName)) as {
        getLlama: () => Promise<{
          loadModel: (opts: { modelPath: string }) => Promise<{
            createContext: () => Promise<{ getSequence: () => unknown }>;
          }>;
        }>;
        LlamaChatSession: new (opts: {
          contextSequence: unknown;
          systemPrompt?: string;
        }) => {
          prompt: (text: string, opts?: { temperature?: number; maxTokens?: number }) => Promise<string>;
        };
      };
      const llama = await mod.getLlama();
      const model = await llama.loadModel({ modelPath });
      const context = await model.createContext();
      const session = new mod.LlamaChatSession({
        contextSequence: context.getSequence(),
        systemPrompt: params.system,
      });
      return session.prompt(params.prompt, {
        temperature: params.temperature ?? 0.7,
        maxTokens: params.maxTokens ?? 512,
      });
    },
  };
}

export function resolveInferenceAdapter(options: {
  readonly backend?: InferenceBackend;
  readonly llamaServerUrl?: string;
  readonly ollamaUrl?: string;
  readonly ollamaModel?: string;
  readonly adapter?: SolanaInferenceAdapter;
}): SolanaInferenceAdapter {
  if (options.adapter) return options.adapter;
  if (options.backend === "ollama") {
    return createOllamaAdapter(options.ollamaUrl, options.ollamaModel);
  }
  if (options.backend === "node-llama-cpp") {
    return createNodeLlamaCppAdapter();
  }
  return createLlamaServerAdapter(options.llamaServerUrl);
}

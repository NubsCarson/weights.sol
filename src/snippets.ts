import { DEFAULT_GATEWAY } from "./config.ts";
import { normalizeBaseUrl, resolveModelUrl } from "./forever-magnet.ts";
import type { ModelEntry } from "./types.ts";

export function buildCurlLlamaSnippet(model: ModelEntry, gateway = DEFAULT_GATEWAY): string {
  const url =
    resolveModelUrl(model, gateway, false) ??
    `${normalizeBaseUrl(gateway)}/media/<SOLANA_MODEL_SIG>`;
  const shaCheck = model.sha256
    ? `\necho "${model.sha256}  ${model.name}" | shasum -a 256 -c -`
    : "";

  return [
    `# 1. Download ${model.name} directly from Solana IQ Gateway`,
    `curl -L --fail --continue-at - -o "${model.name}" "${url}"${shaCheck}`,
    "",
    "# 2. Run locally with llama.cpp (zero Hugging Face dependency)",
    `llama-cli -m "${model.name}" -c 2048 -p "Explain Solana in one sentence."`,
  ].join("\n");
}

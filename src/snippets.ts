import { DEFAULT_GATEWAY, FALLBACK_GATEWAY } from "./config.ts";
import { resolveModelUrl } from "./forever-magnet.ts";
import type { ModelEntry } from "./types.ts";

export function buildCurlLlamaSnippet(model: ModelEntry, gateway = DEFAULT_GATEWAY): string {
  const url =
    resolveModelUrl(model, gateway, false) ??
    `${gateway.replace(/\/+$/, "")}/view/<SOLANA_MODEL_SIG>`;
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

export function buildElizaPluginSnippet(model: ModelEntry, gateway = DEFAULT_GATEWAY): string {
  const sig = model.sourceSig ?? "<SOLANA_MODEL_SIG>";
  const sha = model.sha256 || "<EXPECTED_SHA256>";
  return [
    "// .env (ElizaOS project)",
    `SOLANA_MODEL_SIG="${sig}"`,
    `SOLANA_MODEL_SHA256="${sha}"`,
    `SOLANA_GATEWAY_URL="${gateway}"`,
    `SOLANA_FALLBACK_GATEWAY_URL="${FALLBACK_GATEWAY}"`,
    "",
    "// character.ts / agent startup",
    'import { solanaWeightsPlugin } from "@weights-sol/plugin-solana-weights";',
    "",
    "export const agentConfig = {",
    '  name: "Eliza",',
    "  plugins: [solanaWeightsPlugin],",
    "};",
  ].join("\n");
}

# Weights (`weights.sol`)

Zero-backend, 100% static IQ Pages playground for running on-chain open-weight GGUF LLMs and ElizaOS characters directly in your browser.

All models are stored permanently as torrents and on-chain weights on Forever Magnet (`https://forevermagnet.sol.site`).

## Architecture

- **Static IQ Pages Bundle (`dist/`)**: Pure relative URLs (`base: "./"`), `iqpages.json` (`{"entry":"index.html"}`), and bundled single-threaded `@wllama/wllama@4.0.0` + `@wllama/wllama-compat@4.0.0` WASM binaries requiring zero COOP/COEP headers.
- **Forever Magnet Sync (`src/forever-magnet.ts`)**: Reads the live Forever Magnet board PDA (`H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4`) via `gateway.solanainternet.com` (fallback `gateway.iqlabs.dev`) and lists verified curated weights alongside permissionless community `.gguf` uploads.
- **Dual Playground Modes**:
  - **Raw Chat**: Direct local inference over HTTP 206 byte ranges (`n_threads: 1`, `n_ctx: 2048`) with GGUF header probing and optional strict SHA-256 verification.
  - **ElizaOS Character**: Built-in Eliza preset plus paste/drop/upload support for any `elizaOS/eliza` `character.json`, local persistence, and sandboxed `<iframe sandbox="allow-scripts">` HTML code-fence previews.
- **ElizaOS Plugin (`packages/plugin-solana-weights/`)**: Standalone TypeScript plugin (`solanaWeightsPlugin`) registering `TEXT_SMALL` and `TEXT_LARGE` model providers with HTTP 206 streaming, fail-closed SHA-256 verification, and local `llama.cpp` / `node-llama-cpp` / Ollama adapters (zero Hugging Face dependency).

## Commands

```bash
npm run typecheck
npm test
npm run build
npm run preview
```

## Configurable Domain

Edit `src/config.ts` to swap `SITE_DOMAIN`, `SITE_HOST`, gateways, or `BOARD_PDA` in one place.

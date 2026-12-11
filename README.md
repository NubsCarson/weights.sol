# Weights (`weights.sol`)

Zero-backend, 100% static IQ Pages AI chat app for running permanent on-chain open-weight GGUF LLMs directly in your browser via WebAssembly.

All models are stored permanently on Solana via [IQLabs](https://iqlabs.dev) and indexed on [Forever Magnet](https://forevermagnet.sol.site). Even this site's source code is stored on-chain via IQ Git (`weights.sol.site`) alongside GitHub.

- **Live site:** `https://weights.sol.site`
- **On-chain source (IQ Git):** `https://git.iqlabs.dev/Axo6KLwdT9ecCMMT3DMQTh67xxoiGdpusJwZdVoGJGLW/weights.sol.site`
- **GitHub:** `https://github.com/NubsCarson/weights-sol`

## Architecture

- **Static IQ Pages Bundle (`dist/` and `pages-dist/`)**: Pure relative URLs (`base: "./"`), `iqpages.json` (`{"entry":"index.html"}`), and single-threaded `@wllama/wllama@4.0.0` + `@wllama/wllama-compat@4.0.0` WASM runtimes requiring zero COOP/COEP headers.
- **Optional On-Chain WASM Streaming (`src/config.ts`, `src/wllama-engine.ts`)**: Localhost preview always loads local `./wasm/wllama.wasm` and `./wasm/wllama-compat.wasm` for offline development. When `WLLAMA_WASM_SIG` and `WLLAMA_COMPAT_WASM_SIG` are set in `src/config.ts`, production hosts stream WASM from `<gateway>/media/<sig>` (with fallback gateway support), and `npm run build:pages` exports a lightweight `pages-dist/` bundle (~600 KB) omitting local `.wasm` files.
- **Forever Magnet Sync (`src/forever-magnet.ts`)**: Reads the live Forever Magnet board PDA (`H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4`) via `gateway.solanainternet.com` (fallback `gateway.iqlabs.dev`), streams GGUF weights over HTTP 206 byte ranges (`/media/<sourceSig>`), probes GGUF magic bytes, supports optional strict SHA-256 verification, and deep-links every model straight to its Forever Magnet archive page (`https://forevermagnet.sol.site/?id=<sig>`).
- **Local Browser Chat & Voice**: Multi-thread local chat storage, Thinking mode toggle for reasoning-capable models, text/code file attachments, sandboxed HTML preview, and zero-server Web Speech dictation + voice mode.
- **ElizaOS Plugin (`packages/plugin-solana-weights/`)**: Standalone TypeScript package (`@weights-sol/plugin-solana-weights`) registering `TEXT_SMALL` and `TEXT_LARGE` model providers with HTTP 206 streaming, fail-closed SHA-256 verification, and local `llama.cpp` / `node-llama-cpp` / Ollama adapters (zero Hugging Face dependency).

## Commands

```bash
npm run typecheck
npm test
npm run build
npm run build:pages
npm run preview
```

## Configuration

Edit `src/config.ts` to configure `SITE_DOMAIN`, `SITE_HOST`, source links (`ONCHAIN_SOURCE_URL`, `GITHUB_SOURCE_URL`), gateways, `BOARD_PDA`, `VERIFIED_MODELS`, or on-chain WASM signatures (`WLLAMA_WASM_SIG`, `WLLAMA_COMPAT_WASM_SIG`).

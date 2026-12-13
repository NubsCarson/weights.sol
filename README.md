# Weights (`weights.sol`)

> **You can't KYC math.**

100% on-chain open-weight LLMs running locally in your browser via WebAssembly. Zero servers, zero accounts, zero telemetry.

Every byte of the stack lives permanently on Solana mainnet via [IQLabs](https://iqlabs.dev) and is indexed on [Forever Magnet](https://forevermagnet.sol.site): the GGUF model weights, the `wllama` WebAssembly inference runtimes, and the site UI itself (served as an IQ Pages static bundle from IQ Git).

- **Live site:** `https://weights.sol.site`
- **On-chain source (IQ Git):** `https://git.iqlabs.dev/Axo6KLwdT9ecCMMT3DMQTh67xxoiGdpusJwZdVoGJGLW/weights.sol.site`
- **GitHub:** `https://github.com/NubsCarson/weights.sol`
- **Forever Magnet:** `https://forevermagnet.sol.site`

## Verified Solana Mainnet V1 Receipts

All V1 artifacts are permanently inscribed on Solana mainnet (`txv1`) and streamable directly from `https://gateway.solanainternet.com/media/<sig>` (fallback `https://gateway.iqlabs.dev/media/<sig>`).

### WebAssembly Runtimes

| Artifact | Size | Mainnet `sourceSig` |
| --- | --- | --- |
| `wllama.wasm` (`@wllama/wllama@4.0.0`) | 10.34 MiB | `2DUNwwwJkkpeX5eGnEegwFEJ2UvUhjrpiNUkJHvFeQv47rUh54otmHoPkvbYcDXLanKMtK2dfhq2xPDG4KAfJjZz` |
| `wllama-compat.wasm` (`@wllama/wllama-compat@4.0.0`) | 17.64 MiB | `3fgwiACQzAGSYoKHY8B4qXWqiGAkUHVUYLGNPdz3PybinJjb4hD331xP3fWB78nitkFX8jh3JRrFgrUVTeh8MH9k` |

### GGUF Open-Weight Models

| Model | Size | Target | Receipts |
| --- | --- | --- | --- |
| `LFM2-350M-Q4_K_M.gguf` | 218.69 MiB | Phone + desktop | `sourceSig`: `2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6`<br>`manifestSig`: `5af4QiQBbyUGGS3m8JFHrtHec3CPkmRb7NjSUfnD1U2vcpUuVyMvarXfu4QyRH7ajwqCuKXfmsiAJ6kVZk32Kk5r`<br>`sha256`: `a4d000c7064bd3b2e42c6845836286a899a4e79cf1791da1a6797b58d575957d` |
| `Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf` | 503.07 MiB | Uncensored Thinking | `sourceSig`: `3XMJhJnk5r53e33f8is93KPQyFaHxMQU3MiYA6GVGc9GAcDDSw93sBUBvwPsBGj884oNnGYHAHGZWtHvRykHDTjM`<br>`manifestSig`: `5d37E3F4YY3p1Vo6KzrpwQkwyNpfVXbCdpF37okGBPSMMfKTRDT71FfakyLPLKA24A4TGxyx8akNhvhP2YFhwmuW`<br>`sha256`: `411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0` |

### On-Chain Site Source (IQ Git)

- **IQ Git repo (`weights.sol.site`) V1.3 tree sig:** `2A7ijC5cqgRG3HFCfxP5739YbEn2szRRdHCkmhdtoryHn4z3cKc3WSKaLuFu8ZyUC8dhdCXVjPSgLs51VqWVLMVG`

## Offline Verification (`curl` + `shasum`)

Download either model directly from Solana mainnet through any IQ gateway and verify its SHA-256 digest offline:

```bash
# LFM2-350M-Q4_K_M.gguf (218.69 MiB)
curl -fL "https://gateway.solanainternet.com/media/2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6" \
  -o LFM2-350M-Q4_K_M.gguf
echo "a4d000c7064bd3b2e42c6845836286a899a4e79cf1791da1a6797b58d575957d  LFM2-350M-Q4_K_M.gguf" | shasum -a 256 -c -

# Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf (503.07 MiB)
curl -fL "https://gateway.solanainternet.com/media/3XMJhJnk5r53e33f8is93KPQyFaHxMQU3MiYA6GVGc9GAcDDSw93sBUBvwPsBGj884oNnGYHAHGZWtHvRykHDTjM" \
  -o Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf
echo "411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0  Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf" | shasum -a 256 -c -
```

You can swap `https://gateway.solanainternet.com` with `https://gateway.iqlabs.dev` or your own self-hosted IQ gateway.

## Architecture

- **Static IQ Pages Bundle (`dist/` and `pages-dist/`)**: Pure relative URLs (`base: "./"`), `iqpages.json` (`{"entry":"index.html"}`), and `_site.json` (`{"crossOriginIsolation":"require-corp"}`) enabling opt-in COOP/COEP multi-threaded `@wllama/wllama@4.0.0` + `@wllama/wllama-compat@4.0.0` WASM inference with automatic single-thread fallback.
- **On-Chain WASM Streaming (`src/config.ts`, `src/wllama-engine.ts`)**: Localhost dev/preview loads local `./wasm/wllama.wasm` and `./wasm/wllama-compat.wasm`. Production hosts stream the verified WASM binaries from `<gateway>/media/<sig>` (with automatic fallback gateway), keeping the IQ Pages bundle lightweight (~650 KB) without bundling ~28 MiB of WASM.
- **Forever Magnet Sync (`src/forever-magnet.ts`)**: Reads the live Forever Magnet board PDA (`H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4`) via `gateway.solanainternet.com` (fallback `gateway.iqlabs.dev`), streams GGUF weights over HTTP 206 byte ranges (`/media/<sourceSig>`), probes GGUF magic bytes, supports optional strict SHA-256 verification, and deep-links every model to its Forever Magnet archive page (`https://forevermagnet.sol.site/?id=<sig>`).
- **Local Browser Chat & Voice**: Multi-thread local chat storage (`localStorage`), Thinking mode toggle for reasoning-capable models, text/code file attachments, sandboxed HTML preview, and zero-server Web Speech dictation + voice mode.
- **ElizaOS Plugin (`packages/plugin-solana-weights/`)**: Standalone TypeScript package (`@weights-sol/plugin-solana-weights`) registering `TEXT_SMALL` and `TEXT_LARGE` model providers with HTTP 206 streaming, fail-closed SHA-256 verification, and local `llama.cpp` / `node-llama-cpp` / Ollama adapters (zero Hugging Face dependency).

## Local Development & Build

```bash
# Install dependencies
npm install

# Run local dev server (copies local wllama WASM binaries into public/wasm/)
npm run dev

# Typecheck and run test suite
npm run typecheck && npm test

# Build full static bundle (dist/)
npm run build

# Build lightweight IQ Pages export (pages-dist/, streams WASM from Solana mainnet)
npm run build:pages

# Serve dist/ locally with HTTP 206 range support (optional LOCAL_MODELS_DIR=./local-models)
npm run preview
```

## Configuration

Edit `src/config.ts` to configure `SITE_DOMAIN`, source links (`ONCHAIN_SOURCE_URL`, `GITHUB_SOURCE_URL`), gateways, `BOARD_PDA`, `VERIFIED_MODELS`, or on-chain WASM signatures (`WLLAMA_WASM_SIG`, `WLLAMA_COMPAT_WASM_SIG`).

## License

MIT

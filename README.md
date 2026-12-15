# Weights (`weights.sol`)

> **You can't KYC math.**

100% on-chain open-weight AI running locally in your browser via WebAssembly and WebGPU. Chat with GGUF LLMs, generate 512x512 images in 1 step with SDXS-512 DreamShaper (INT8), have full offline neural voice-to-voice conversations with Kokoro-82M (Q8), KittenTTS Nano 0.8 (INT8), and Moonshine-Tiny (INT8), and permanently inscribe generated images to your IQ Profile on Solana. Zero servers, zero accounts, zero telemetry.

Every byte of the stack lives permanently on Solana mainnet via [IQLabs](https://iqlabs.dev) and is indexed on [Forever Magnet](https://forevermagnet.sol.site): the GGUF LLM weights, the SDXS-512 INT8 ONNX diffusion weights, the `wllama` and `onnxruntime-web` WebAssembly inference runtimes, and the site UI itself (served as an IQ Pages static bundle from IQ Git).

- **Live site:** `https://weights.sol.site`
- **On-chain source (IQ Git):** `https://git.iqlabs.dev/Axo6KLwdT9ecCMMT3DMQTh67xxoiGdpusJwZdVoGJGLW/weights.sol.site`
- **GitHub:** `https://github.com/NubsCarson/weights.sol`
- **Forever Magnet:** `https://forevermagnet.sol.site`

## Verified Solana Mainnet Receipts

All artifacts are permanently inscribed on Solana mainnet (`txv1`) and streamable directly from `https://gateway.solanainternet.com/media/<sig>` (fallback `https://gateway.iqlabs.dev/media/<sig>`).

### WebAssembly Runtimes

| Artifact | Size | Receipts |
| --- | --- | --- |
| `wllama.wasm` (`@wllama/wllama@4.0.0`) | 10.34 MiB | `sourceSig`: `2DUNwwwJkkpeX5eGnEegwFEJ2UvUhjrpiNUkJHvFeQv47rUh54otmHoPkvbYcDXLanKMtK2dfhq2xPDG4KAfJjZz` |
| `wllama-compat.wasm` (`@wllama/wllama-compat@4.0.0`) | 17.64 MiB | `sourceSig`: `3fgwiACQzAGSYoKHY8B4qXWqiGAkUHVUYLGNPdz3PybinJjb4hD331xP3fWB78nitkFX8jh3JRrFgrUVTeh8MH9k` |
| `ort-wasm-simd-threaded.asyncify.wasm` (`onnxruntime-web@1.31.1`) | 27.42 MiB (28,747,738 B) | `sourceSig`: `531JRUxxcrDZgJGanK2WcjHGRG4VDf2UFYj8BNVrgHtUGzj1TfthUzpfDaJ2D6oSZMJoFMP14orWFCEefD5sYnPz`<br>`sha256`: `ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec` |
| `ort-wasm-simd-threaded.jspi.wasm` (`onnxruntime-web@1.31.1`) | 17.09 MiB (17,920,659 B) | `sourceSig`: `zs8mH3DpvRqzFnShtBE8iEDES9drB4uuPPQutoXYLQXukbWD3fM2ygNtEFUuMusqv8ZmSuDm7FN7wyhrtCtcyVG`<br>`sha256`: `b89a3efceeb6df2ba29a66fef59f48fd7b7c22a62af54c3cfe05e63863a07fd5` |
| `ort-wasm-simd-threaded.wasm` (`onnxruntime-web@1.31.1`) | 14.16 MiB (14,848,852 B) | `sourceSig`: `3AU2t5zSoMQKU7y63mb67rvF6L6CEYebJR3axNC84jtH6cV27AuZUiQ1peLqeZDHzhedGJgmefWsFL2mR5cNM5vb`<br>`sha256`: `4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d` |

### GGUF Open-Weight Chat Models

| Model | Size | Target | Receipts |
| --- | --- | --- | --- |
| `LFM2-350M-Q4_K_M.gguf` | 218.69 MiB | Phone + desktop | `sourceSig`: `2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6`<br>`manifestSig`: `5af4QiQBbyUGGS3m8JFHrtHec3CPkmRb7NjSUfnD1U2vcpUuVyMvarXfu4QyRH7ajwqCuKXfmsiAJ6kVZk32Kk5r`<br>`sha256`: `a4d000c7064bd3b2e42c6845836286a899a4e79cf1791da1a6797b58d575957d` |
| `Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf` | 503.07 MiB | Uncensored Thinking | `sourceSig`: `3XMJhJnk5r53e33f8is93KPQyFaHxMQU3MiYA6GVGc9GAcDDSw93sBUBvwPsBGj884oNnGYHAHGZWtHvRykHDTjM`<br>`manifestSig`: `5d37E3F4YY3p1Vo6KzrpwQkwyNpfVXbCdpF37okGBPSMMfKTRDT71FfakyLPLKA24A4TGxyx8akNhvhP2YFhwmuW`<br>`sha256`: `411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0` |

### SDXS-512 DreamShaper (INT8) Image Generation Assets

1-step 512x512 diffusion pipeline (423.62 MiB total, 444,195,832 B across 5 verified Solana mainnet artifacts):

| Asset | Size | Role | Receipts |
| --- | --- | --- | --- |
| `vocab.json` | 1.01 MiB (1,059,962 B) | CLIP tokenizer vocab | `sourceSig`: `29pN9wNnhhXDnpr6qUtzwZxHd7zKwgsewzsiwN76xxayYeTaCArtK3YS8KCRnWLxZizCEs66i6XgSr3XU858r39Q`<br>`sha256`: `e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349` |
| `merges.txt` | 512.3 KiB (524,619 B) | CLIP BPE merges | `sourceSig`: `2DiBTWueqg66ZKxd5WurK8H5qVnGE9wk3Lmi4Q4a94GAiU6T5hWumkZ7gvnfrMzTWF9KfXWowubQqb4murQFDLNs`<br>`sha256`: `9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a` |
| `vae_decoder.onnx` | 2.35 MiB (2,467,568 B) | TAESD VAE decoder | `sourceSig`: `oqwiSHrg7ekU6TFaqwpYxjpCEZPDKBZCoyb39raGEbtVLFJqwzFWV6tPBeBSV1BZouv92ywSrfRTcM263JZtrRa`<br>`sha256`: `75c5e431703b1d87bcc44f5610b49f6b73594b09857a2263958123afe0be7190` |
| `cm_text_encoder.onnx` | 117.89 MiB (123,618,150 B) | CLIP text encoder (INT8) | `sourceSig`: `MdYymus2vfhRTmSrZb8JN2v6mdcv3ckSfiJyrFG5yKfbSLwMtpWwEk5j1qBXr6DE7MEsS7pab2oKwjFiof9ZJBR`<br>`manifestSig`: `5B16yTd7SxB5iJFXLWTvw5uYTGaUfMeNKyXagwNJodLQ3f6SNz1kyU8fnxbdFx6XBXVpKwTDqHmd524Y77aQ6zao`<br>`infoHash`: `79504560ec4087ed3dbe0caa8816d26204f18281`<br>`sha256`: `61a0e2ce88d383e17cbb9be044a2bf01d5c3c1200095f4824c10ca4e2f1de374` |
| `cm_unet.onnx` | 301.86 MiB (316,525,533 B) | SDXS UNet (INT8) | `sourceSig`: `4pe6jguWm74qdAVKenES2H8LUYSMjxTEfAagdxsqGQkyQh4LDoMeQerMGX4NGvDtAnYAt2CFnqTHNVMKrxCvxGXQ`<br>`manifestSig`: `4bjZoxamiJcSisyMsbBe6BrP5284Tducu6mpiB71euBNWPXGVnsyiVSrPHsUxVb8fL5PCzYqre3cegZV1W4RVWJV`<br>`infoHash`: `7c81866558a6b98407d6b19a62d4a36d926da848`<br>`sha256`: `a802eb2183e734ed338077e31ba679e69a54eb1e29bb06752fe5d11fef6df08b` |

### Neural Voice Mode Assets (Kokoro-82M, KittenTTS Nano 0.8, Moonshine-Tiny)

100% offline WebAssembly neural TTS and speech-to-text across 20 verified Solana mainnet artifacts (reusing the on-chain `onnxruntime-web@1.31.1` WASM runtime):

| Artifact | Size | Role | Receipts |
| --- | --- | --- | --- |
| `kokoro-82m-q8.onnx` | 88.08 MiB (92,361,116 B) | Kokoro-82M Q8 studio TTS (7 voices) | `sourceSig`: `3xHgRqyyZAAD152QKbXruAswkCgeRg6RLUAvyk5L6skNzcvdghM4N2DLpfGniJd7u8KcY6XtEggeyYvKhu9yG9zd`<br>`manifestSig`: `5AKgr3GEj96qonvTwWjFECn6YBJa7dJGnXCzxPqNhjdAAf4JNFfroiqhepDw7PgxyEZ5MQipvu4mVNkvV5kC5jkz`<br>`infoHash`: `dd08923377abf4eb9cbe18144e6ad41857ca2579`<br>`sha256`: `fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478` |
| `kitten-tts-nano-0.8-int8.onnx` | 23.24 MiB (24,369,971 B) | KittenTTS Nano 0.8 INT8 fast TTS (8 voices) | `sourceSig`: `32iuNkhP6ZpRXrxmWo13xFY2g6MdPsbXCWKibJEuzDFTxRTZNpMN4Qeyk2fu4Tk8yHYshmwiX5eeABQ1ELH3Keov`<br>`manifestSig`: `5xAWKqZJRhAUY95boABsu95Ac4qLNuqB9i9fhqjtSUfjjxJVKbTWRuvr6ynmEYkCwsVmNduxtz7JttGfQZRbbYyA`<br>`infoHash`: `31e50f8e0cabbeb396c196092a6d4e7faa5fb294`<br>`sha256`: `f7b0afcbee92870b32b8e0276d855b954dc25470c9f051b376ac7eee537c76fc` |
| `moonshine-tiny-encoder-int8.onnx` | 7.55 MiB (7,919,835 B) | Moonshine-Tiny INT8 offline STT encoder | `sourceSig`: `3UZwPtqCRshwwbeHsaXoF9LiLFwZin7CBQpqk2kf7PyH8ok7Bs1jgmS6mvpd8NjbavjUFNAac9EyKwtzYhz6pGU1`<br>`manifestSig`: `3REZCzEKhVZYEU39oQZTQnfWM8eieqDnX4HDWe8DKW8SJ6Y2BRzGvxZ2AGMSWPeMZ7ekFpTxLUhgSAc4UitRJCHP`<br>`infoHash`: `4a980f2c7094937e487a60aa88c508c303d1ad34`<br>`sha256`: `2981b85cfd6a4647ec37fe139e268cbc2c8a24102bf1fbb70dedeb7964995be8` |
| `moonshine-tiny-decoder-int8.onnx` | 19.25 MiB (20,189,512 B) | Moonshine-Tiny INT8 offline STT decoder | `sourceSig`: `3xnFHx8khq5trNpLiKmTfArE6Nzqf6qoKJkFdZUZCa1uNrU5dp5xJZ9xCFayfsWp1W2MrWjNSHKwcE1CS9Y4ZrTi`<br>`manifestSig`: `4GtK9FhHnr3ChPL4jaYJ1Go2hnFtTe34H6jDZgcdFZadq7jeoaXPw4qr73acorCLMbJtDBcXWauhyuB8ntmCayM9`<br>`infoHash`: `dd6664d4927da4e3fbf7ceeb0af53bcd6a30cb73`<br>`sha256`: `bd126e9e95c62b2236116f676f80877ddde488599631014149f92196cd8ae3a7` |
| `moonshine-tiny-vocab.json` | 300.1 KiB (307,260 B) | Moonshine-Tiny tokenizer vocab | `sourceSig`: `2aa7b9JoowLneAiKAToiW3skR5kRo2g8Nz85yoscvZ7P7Gdcutfx28uyWYT6k8fH9Lyc9SuGDAXHbdXByVk54EjH`<br>`sha256`: `608ca83fc874507e0ff72d0505dc39d9cc95b100e0ce979dbc1625aedd94b532` |

All 7 Kokoro-82M voice embeddings (`af_heart`, `af_bella`, `af_sky`, `am_michael`, `am_adam`, `bf_emma`, `bm_george`) and all 8 KittenTTS Nano 0.8 voice embeddings (`bella`, `jasper`, `luna`, `bruno`, `rosie`, `hugo`, `kiki`, `leo`) are pinned with verified `sourceSig` and SHA-256 digests in `src/config.ts`.

### On-Chain Site Source (IQ Git)

- **IQ Git repo (`weights.sol.site`) V2.2.0 tree sig:** `3LGPenzLPtNF5jAextJtionsDQKnkAsxsEpM8KPuyuf8kQTBFKHhpADLR9X36DpcPPHdgFRTAAnD4rSecYiZRkwa`

## Offline Verification (`curl` + `shasum`)

Download any model or runtime directly from Solana mainnet through any IQ gateway and verify its SHA-256 digest offline:

```bash
# LFM2-350M-Q4_K_M.gguf (218.69 MiB)
curl -fL "https://gateway.solanainternet.com/media/2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6" \
  -o LFM2-350M-Q4_K_M.gguf
echo "a4d000c7064bd3b2e42c6845836286a899a4e79cf1791da1a6797b58d575957d  LFM2-350M-Q4_K_M.gguf" | shasum -a 256 -c -

# Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf (503.07 MiB)
curl -fL "https://gateway.solanainternet.com/media/3XMJhJnk5r53e33f8is93KPQyFaHxMQU3MiYA6GVGc9GAcDDSw93sBUBvwPsBGj884oNnGYHAHGZWtHvRykHDTjM" \
  -o Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf
echo "411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0  Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf" | shasum -a 256 -c -

# onnxruntime-web@1.31.1 WASM runtimes (JSPI, basic WASM, asyncify fallback)
curl -fL "https://gateway.solanainternet.com/media/zs8mH3DpvRqzFnShtBE8iEDES9drB4uuPPQutoXYLQXukbWD3fM2ygNtEFUuMusqv8ZmSuDm7FN7wyhrtCtcyVG" \
  -o ort-wasm-simd-threaded.jspi.wasm
echo "b89a3efceeb6df2ba29a66fef59f48fd7b7c22a62af54c3cfe05e63863a07fd5  ort-wasm-simd-threaded.jspi.wasm" | shasum -a 256 -c -

curl -fL "https://gateway.solanainternet.com/media/3AU2t5zSoMQKU7y63mb67rvF6L6CEYebJR3axNC84jtH6cV27AuZUiQ1peLqeZDHzhedGJgmefWsFL2mR5cNM5vb" \
  -o ort-wasm-simd-threaded.wasm
echo "4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d  ort-wasm-simd-threaded.wasm" | shasum -a 256 -c -

curl -fL "https://gateway.solanainternet.com/media/531JRUxxcrDZgJGanK2WcjHGRG4VDf2UFYj8BNVrgHtUGzj1TfthUzpfDaJ2D6oSZMJoFMP14orWFCEefD5sYnPz" \
  -o ort-wasm-simd-threaded.asyncify.wasm
echo "ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec  ort-wasm-simd-threaded.asyncify.wasm" | shasum -a 256 -c -

# SDXS-512 DreamShaper (INT8) assets (423.62 MiB total)
curl -fL "https://gateway.solanainternet.com/media/29pN9wNnhhXDnpr6qUtzwZxHd7zKwgsewzsiwN76xxayYeTaCArtK3YS8KCRnWLxZizCEs66i6XgSr3XU858r39Q" -o vocab.json
curl -fL "https://gateway.solanainternet.com/media/2DiBTWueqg66ZKxd5WurK8H5qVnGE9wk3Lmi4Q4a94GAiU6T5hWumkZ7gvnfrMzTWF9KfXWowubQqb4murQFDLNs" -o merges.txt
curl -fL "https://gateway.solanainternet.com/media/oqwiSHrg7ekU6TFaqwpYxjpCEZPDKBZCoyb39raGEbtVLFJqwzFWV6tPBeBSV1BZouv92ywSrfRTcM263JZtrRa" -o vae_decoder.onnx
curl -fL "https://gateway.solanainternet.com/media/MdYymus2vfhRTmSrZb8JN2v6mdcv3ckSfiJyrFG5yKfbSLwMtpWwEk5j1qBXr6DE7MEsS7pab2oKwjFiof9ZJBR" -o cm_text_encoder.onnx
curl -fL "https://gateway.solanainternet.com/media/4pe6jguWm74qdAVKenES2H8LUYSMjxTEfAagdxsqGQkyQh4LDoMeQerMGX4NGvDtAnYAt2CFnqTHNVMKrxCvxGXQ" -o cm_unet.onnx
shasum -a 256 -c <<'EOF'
e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349  vocab.json
9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a  merges.txt
75c5e431703b1d87bcc44f5610b49f6b73594b09857a2263958123afe0be7190  vae_decoder.onnx
61a0e2ce88d383e17cbb9be044a2bf01d5c3c1200095f4824c10ca4e2f1de374  cm_text_encoder.onnx
a802eb2183e734ed338077e31ba679e69a54eb1e29bb06752fe5d11fef6df08b  cm_unet.onnx
EOF
```

You can swap `https://gateway.solanainternet.com` with `https://gateway.iqlabs.dev` or your own self-hosted IQ gateway.

## Inscribe to Profile (IQ Model B)

Image Studio includes a lazy-loaded **Inscribe to Profile** flow (`src/iq-inscribe.ts`, `src/solana-wallets.ts`, `src/components/InscribeModal.tsx`) so you can permanently write any locally generated SDXS-512 image to Solana mainnet and your public IQ Profile (`https://browser.iqlabs.dev/<wallet>`):

- **Zero Initial Bundle Cost:** `@solana/web3.js`, `@iqlabs-official/solana-sdk`, and `buffer` are dynamically imported only when you open the Inscribe modal, keeping Chat and Image Studio fast.
- **Deterministic Burner Wallet (Model B):** Connect any Solana wallet (Phantom, Backpack, Solflare, or Wallet Standard) and sign a free off-chain message to derive your browser-local IQ inscription burner wallet. Fund the burner with one wallet approval, stream all chunks with zero extra popups, and automatically sweep 100% of unused SOL back to your main wallet.
- **Live Solana Rent Quoting:** Pre-connect and post-connect quotes query live `getMinimumBalanceForRentExemption` (SIMD-0437 aware) per RPC endpoint, showing exact protocol fee, session rent, first-time account init rent, and sweepable cushion before you sign.
- **Permanent Links:** Writes an RFC 2397 `data:image/webp` or `data:image/png` row to the IQ `global-feed` table PDA (`3p1BeC2h2YeR51n4yGp4shv21P6QQ6q6phev2JDN54gA`), notifies gateways, and returns direct links to your IQ Profile, Code-In Board post, bare `/img/<sig>`, inscribe.codes NFT view, and Solscan.

## Architecture

- **Static IQ Pages Bundle (`dist/` and `pages-dist/`)**: Pure relative URLs (`base: "./"`), `iqpages.json` (`{"entry":"index.html"}`), and `_site.json` (`{"crossOriginIsolation":"require-corp"}`) enabling opt-in COOP/COEP multi-threaded `@wllama/wllama@4.0.0`, `@wllama/wllama-compat@4.0.0`, and `onnxruntime-web@1.31.1` WASM/WebGPU inference with automatic single-thread fallback.
- **On-Chain WASM Streaming (`src/config.ts`, `src/wllama-engine.ts`, `src/sdxs-engine.ts`)**: Localhost dev/preview loads local `./wasm/wllama.wasm`, `./wasm/wllama-compat.wasm`, and the three `./wasm/ort/ort-wasm-simd-threaded*.wasm` variants. Production hosts automatically select `jspi` (17.1 MiB, WebGPU + `WebAssembly.Suspending`), `basic` (14.2 MiB, WASM-only), or `asyncify` (27.4 MiB, WebGPU fallback) and stream all verified WASM binaries from `<gateway>/media/<sig>` while keeping only the tiny same-origin `.mjs` glue files in `pages-dist/` for COOP/COEP worker safety.
- **Image Studio (`src/sdxs-engine.ts`, `src/onnx-stream-split.ts`, `src/sdxs-stage-worker.ts`, `src/clip-tokenizer.ts`, `src/components/ImageStudio.tsx`)**: Lazy-loaded 1-step 512x512 SDXS-512 DreamShaper (INT8) pipeline with OPFS persistence, optional strict SHA-256 verification, WebGPU (`shader-f16`) acceleration with automatic WASM fallback, fast resident desktop sessions, and invisible low-RAM mobile execution (4 MiB HTTP `Range` streaming into Worker OPFS `SyncAccessHandle` with incremental SHA-256, on-the-fly ONNX protobuf external-data splitting + JIT `QCast+QMul` node reordering, and ephemeral per-stage Dedicated Web Workers that terminate after CLIP, UNet, and VAE to release 100% of WASM/GPU memory).
- **Forever Magnet Sync (`src/forever-magnet.ts`)**: Reads the live Forever Magnet board PDA (`H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4`) via `gateway.solanainternet.com` (fallback `gateway.iqlabs.dev`), strictly filters for `.gguf` chat models (excluding `.onnx` and non-GGUF board entries), streams GGUF weights over HTTP 206 byte ranges (`/media/<sourceSig>`), probes GGUF magic bytes, supports optional strict SHA-256 verification, and deep-links every model to its Forever Magnet archive page (`https://forevermagnet.sol.site/?id=<sig>`).
- **Local Browser Chat & Voice**: Multi-thread local chat storage (`localStorage`), Thinking mode toggle for reasoning-capable models, text/code file attachments, sandboxed HTML preview, and zero-server Web Speech dictation + voice mode.
- **ElizaOS Plugin (`packages/plugin-solana-weights/`)**: Standalone TypeScript package (`@weights-sol/plugin-solana-weights`) registering `TEXT_SMALL` and `TEXT_LARGE` model providers with HTTP 206 streaming, fail-closed SHA-256 verification, and local `llama.cpp` / `node-llama-cpp` / Ollama adapters (zero Hugging Face dependency).

## Local Development & Build

```bash
# Install dependencies
npm install

# Run local dev server (copies local wllama and onnxruntime-web WASM binaries into public/wasm/)
npm run dev

# Typecheck and run test suite
npm run typecheck && npm test

# Build full static bundle (dist/)
npm run build

# Build lightweight IQ Pages export (pages-dist/, streams WASM binaries from Solana mainnet)
npm run build:pages

# Serve dist/ locally with HTTP 206 range support (optional LOCAL_MODELS_DIR=./local-models)
npm run preview
```

## Configuration

Edit `src/config.ts` to configure `SITE_DOMAIN`, source links (`ONCHAIN_SOURCE_URL`, `GITHUB_SOURCE_URL`), gateways, `BOARD_PDA`, `VERIFIED_MODELS`, `SDXS_IMAGE_MODEL`, or on-chain WASM signatures (`WLLAMA_WASM_SIG`, `WLLAMA_COMPAT_WASM_SIG`, `ORT_WASM_SIG`, `ORT_JSPI_WASM_SIG`, `ORT_BASIC_WASM_SIG`).

## License

MIT

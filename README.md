<p align="center">
  <img src="./docs/hero-orbital-eye.png" alt="weights.sol - Permanent Open-Weight AI on Solana" width="100%" />
</p>

# `weights.sol`

> **You can't KYC math.**

**3.40 GiB (`3,650,158,993 bytes`) of open-weight AI models and WebAssembly/WebGPU runtimes stored permanently inside Solana mainnet transactions (`txv1`) and running 100% locally in your browser.**

Chat, live camera vision, 1-step image generation, 32 kHz music generation, speech-to-text dictation, and neural voice-to-voice all live in one unified chat interface. Once a model caches to your device, turn off your Wi-Fi and keep using it. Zero cloud backend, zero accounts, zero API keys, zero prompt telemetry, zero kill switch.

- **Live app (IQ Git Pages):** https://weights.sol.site
- **Permissionless model index:** https://forevermagnet.sol.site
- **On-chain source (IQ Git):** https://git.iqlabs.dev/Axo6KLwdT9ecCMMT3DMQTh67xxoiGdpusJwZdVoGJGLW/weights.sol.site
- **Built on:** [IQLabs](https://iqlabs.dev) (`9KLLchQVJpGkw4jPuUmnvqESdR7mtNCYr3qS4iQLabs`)

---

## What Runs 100% Offline From Solana Mainnet

| Modality | On-Chain Models | On-Chain Size | Artifacts | Runtime |
| --- | --- | ---: | ---: | --- |
| **Uncensored Chat & Reasoning** | Qwen3.5 2B Abliterated, Qwen3.5 0.8B Abliterated, LFM2 350M | `1,933.69 MiB` | 3 | `wllama` WASM (GGUF) |
| **Photo & Live Camera Vision** | LFM2-VL 450M (Q4 / FP16) | `439.44 MiB` | 7 | `onnxruntime-web` WebGPU / WASM |
| **Image Generation** | SDXS-512 DreamShaper (INT8, 1-step 512x512) | `423.62 MiB` | 5 | `onnxruntime-web` WebGPU / WASM |
| **Music Generation** | MusicGen-Small 300M (Q4 / INT8, 32 kHz EnCodec) | `452.63 MiB` | 4 | `onnxruntime-web` WebGPU / WASM |
| **Neural Voice & Dictation** | Moonshine-Tiny STT, Kokoro-82M (7 voices), KittenTTS Nano 0.8 (8 voices) | `145.03 MiB` | 20 | `onnxruntime-web` WASM |
| **Inference Runtimes** | `@wllama/wllama@4.0.0`, `onnxruntime-web@1.31.1` (JSPI / WASM / Asyncify) | `86.65 MiB` | 5 | Served from Solana `/media/<sig>` |
| **Total Verified On-Chain Stack** | **All weights + WASM runtimes (+ 28-file IQ Pages UI bundle)** | **`3.40 GiB`** | **44** | **Zero external model hosts** |

Everything lives in one unified ChatGPT-style composer:
- Attach a photo or tap **Camera** inside Voice Mode to point your webcam/phone at anything offline (`LFM2-VL 450M`).
- Switch to **Image** (or type `/image ...`) to generate 512x512 images locally and optionally **Inscribe to Profile** permanently on Solana.
- Switch to **Music** (or type `/music ...`) to generate 5s / 8s / 12s 32 kHz WAV tracks locally (`MusicGen-Small`).
- Tap the **Mic** for offline dictation (`Moonshine-Tiny`) or **Voice Mode** for hands-free offline voice-to-voice (`Moonshine` -> `Qwen3.5` / `LFM2-VL` -> `Kokoro-82M` / `KittenTTS`).

---

## How It Works

```mermaid
flowchart LR
    SOL["Solana Mainnet (txv1)<br/>3.40 GiB Weights + WASM + UI"] --> GW["Any Stateless IQ Gateway<br/>HTTP 206 Byte Ranges"]
    FM["Forever Magnet PDA<br/>H1jcnTCa...3f4<br/>Permissionless Manifest Index"] --> GW
    GW --> VER["Browser Fail-Closed Verifier<br/>Incremental SHA-256 + OPFS Cache"]
    VER --> RUN["100% Local Offline Execution<br/>wllama WASM + onnxruntime-web WebGPU"]
    RUN --> OUT["Chat · Vision · Image · Music · Voice<br/>(Wi-Fi Off / Zero Packets Out)"]
```

1. **Public storage, private inference:** Model weights are immutable static bytes inscribed in Solana mainnet transactions via IQLabs Code-In (`txv1`). Gateways are stateless HTTP 206 byte-range streamers that you can swap or self-host at any time.
2. **Fail-closed SHA-256 verification:** The browser verifies GGUF magic headers and SHA-256 digests locally before execution and caches verified blobs in OPFS / Cache Storage so reloads and offline usage require zero network calls.
3. **Mobile low-RAM execution:** On phones and WebKit, large ONNX models stream in 4 MiB byte ranges directly into Worker OPFS `SyncAccessHandle`, split protobuf external data on the fly, and execute in ephemeral per-stage Dedicated Web Workers that terminate between stages to avoid OOM crashes.
4. **Permissionless model index:** Anyone can inscribe any GGUF or ONNX model to Solana and index it on [Forever Magnet](https://forevermagnet.sol.site) (`H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4`) with zero accounts or gatekeepers. `weights.sol` syncs GGUF chat models directly from that on-chain PDA.

---

## Verified Solana Mainnet Receipts

Every transaction signature below is permanently finalized on Solana mainnet (`5eykt4UsFv8P8NJdTREpY1vzqKqZKvdpKuc147dw2N9d`) and streamable from `https://gateway.solanainternet.com/media/<sourceSig>` (or `https://gateway.iqlabs.dev/media/<sourceSig>` / any self-hosted IQ gateway).

### Live On-Chain Site Deployment (IQ Git Pages `v2.3.1`)

| Field | Mainnet Receipt |
| --- | --- |
| **IQ Git Tree (`weights.sol.site`, 28 files)** | [`5fJUn7mpFjT6jYe9uSaGEwJv1emRNmeYcqiJECra7FKEXkN9BpgwkQv43zYnh269TC6nF9DuzZGRXSceQHA4ZsS5`](https://solscan.io/tx/5fJUn7mpFjT6jYe9uSaGEwJv1emRNmeYcqiJECra7FKEXkN9BpgwkQv43zYnh269TC6nF9DuzZGRXSceQHA4ZsS5) |
| **IQ Git Commit (`v2.3.1`)** | [`5RESTGBcrfnnhr5asZzADW3es79EmVBdagB2tV1jDKZhqjS46oYxewGvVgDAK8aUYmykETneDTD6iBiXTsSMFHPu`](https://solscan.io/tx/5RESTGBcrfnnhr5asZzADW3es79EmVBdagB2tV1jDKZhqjS46oYxewGvVgDAK8aUYmykETneDTD6iBiXTsSMFHPu) |
| **SNS V2 Pointer (`weights.sol`)** | [`4YPzSCi5WSnZNQJx9YRq9L3YQQUYT3ddk4vNWyQk8ZbibJ7J4CzT3cQLM7DikB67y8q5ACdoUJ8ot9QfMVNukbYe`](https://solscan.io/tx/4YPzSCi5WSnZNQJx9YRq9L3YQQUYT3ddk4vNWyQk8ZbibJ7J4CzT3cQLM7DikB67y8q5ACdoUJ8ot9QfMVNukbYe) |
| **Forever Magnet Board PDA** | [`H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4`](https://solscan.io/account/H1jcnTCaMhN6fsT81QyvpBLiNfXeeGn8j2LGTNHsd3f4) |

### GGUF Open-Weight Chat Models (3 Artifacts, `1,933.69 MiB`)

| Model | Size | Receipts |
| --- | ---: | --- |
| `Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf` | `1,211.94 MiB`<br>(`1,270,809,024 B`) | `sourceSig`: [`5QB5JBdH...8Ju9H`](https://solscan.io/tx/5QB5JBdH5ydaYJZYFx453xgZ8nswq14xgEF1HqG4spyDaJtbusTPjk4HJNSkhEWEo87w6zWWfXFPJ9yXZDF8Ju9H)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=4e5umH7JpNn4SJy5Z1uiQeVJz14BnLAwEagK9maSVCb2GAxbKhag5CFHYqMcXPAfdSjFVWoR2c2FuqSkrjtfMUpy) (`infoHash`: `b40b2f2ee3ac03e25c6abc174fae945bb70dab31`)<br>`sha256`: `aa25eea787afe56a097268f7ed3460cb623e1901d2e89cd2b654cabb42f80636` |
| `Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf` | `503.07 MiB`<br>(`527,503,840 B`) | `sourceSig`: [`3XMJhJnk...HDTjM`](https://solscan.io/tx/3XMJhJnk5r53e33f8is93KPQyFaHxMQU3MiYA6GVGc9GAcDDSw93sBUBvwPsBGj884oNnGYHAHGZWtHvRykHDTjM)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=5d37E3F4YY3p1Vo6KzrpwQkwyNpfVXbCdpF37okGBPSMMfKTRDT71FfakyLPLKA24A4TGxyx8akNhvhP2YFhwmuW) (`infoHash`: `863a40f1ceb0ba7c296ad89dede2aa5c9407ea8c`)<br>`sha256`: `411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0` |
| `LFM2-350M-Q4_K_M.gguf` | `218.69 MiB`<br>(`229,309,376 B`) | `sourceSig`: [`2BBysUe4...42aFR6`](https://solscan.io/tx/2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=5af4QiQBbyUGGS3m8JFHrtHec3CPkmRb7NjSUfnD1U2vcpUuVyMvarXfu4QyRH7ajwqCuKXfmsiAJ6kVZk32Kk5r)<br>`sha256`: `a4d000c7064bd3b2e42c6845836286a899a4e79cf1791da1a6797b58d575957d` |

### LFM2-VL 450M Vision + Live Camera (7 Artifacts, `439.44 MiB`)

| Asset | Size | Receipts |
| --- | ---: | --- |
| `decoder_model_merged_q4.onnx_data` | `248.03 MiB` (`260,075,520 B`) | `sourceSig`: [`4iiz8zbf...fwcX8Z`](https://solscan.io/tx/4iiz8zbfUjgbgaDpQZyjZvdyzVATKfozrzzCTYm8nYNkRQE9Tyx8P7XfUjsjaPqQwQhAMthTCuqbXUSMFPfwcX8Z)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=5vVKyamb33oHEM7DYQSeruhfPageCaQJCZ6rJAxosNPrw9ZiiChrmpjM73uoDHG37sfcC6ssbZWhrPNztQapGsXD) (`infoHash`: `ca700b91432b3c868ca9f69ae119939d33a4c2d5`)<br>`sha256`: `24fe2caafbec5348f359402c9535d397a92589b10294d591dff57e663ea7d43d` |
| `embed_tokens_fp16.onnx_data` | `128.00 MiB` (`134,217,728 B`) | `sourceSig`: [`3Mebvhxw...1ayJmR`](https://solscan.io/tx/3Mebvhxw1CzheDxermQZ6pW8ZUfFCSVyEVKBmYQKU9HK7SPMJpkoVy5JJvcvgBybFUhwAtMVB4tvVykU2W1ayJmR)<br>`sha256`: `22f5280b399bfd778e3ba20a0b27535b3b651eb54949b194c3bc88124dc0a53e` |
| `vision_encoder_q4.onnx_data` | `59.91 MiB` (`62,820,352 B`) | `sourceSig`: [`4V13LUrw...QxD8vtK`](https://solscan.io/tx/4V13LUrwCiACyUB2DH8Nr32Bv5r9hqBCsEwmjJQYzuXue87WrTPgAX4SXMZ6JS31mjYrBDvJfFm9FUr13QxD8vtK)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=2gGXjpkGyLSbhFs3towes7NdaZDSHkrLx7WJJwwC1iE6weVqwcmdLoixM8iLJwARjTDQXooiTJ8wGGZk3rQcvaB2) (`infoHash`: `9aaf62ab479018acec74a8271587fe3ae98845b8`)<br>`sha256`: `8b8e29c4628ca7d384ca117a1ba0a9d86923114f1b4a69f01cb4991b8887b8aa` |
| `lfm2-vl-tokenizer.json` | `3.14 MiB` (`3,297,552 B`) | `sourceSig`: [`3ki71WEo...msmkTvg`](https://solscan.io/tx/3ki71WEoM2dbnojZjrphnkN4WrohRJrbVraA8pnreHS4HCAahuQgSqpWwkdpEVyvUHtUrkbADh5tnjwW4msmkTvg)<br>`sha256`: `110f0ce6590eb6dfc502d56926e76935d2f2aee68fa78db2202295913fb73168` |
| `decoder_model_merged_q4.onnx` | `182.8 KiB` (`187,231 B`) | `sourceSig`: [`47S4UGdM...Vr1ovk3`](https://solscan.io/tx/47S4UGdMGJCH8bnyehKmwJ3PZ3j9AyjRMjpD4hep3RUNyvDgsvVMsgqNy2wMVCGS4s4qrpseH2EFYhyAqVr1ovk3)<br>`sha256`: `373d962a99a27a5e8b724fffdf8ecd9cbf2551c0cf98fe105355587298bca587` |
| `vision_encoder_q4.onnx` | `180.5 KiB` (`184,838 B`) | `sourceSig`: [`3v5iEFi8...GGX8ZkaS`](https://solscan.io/tx/3v5iEFi8KjBbn6AXezKib1LdtuSo4hp8A8YbgywwL3RgjsErwkKdQRNVuqCSMoBivEnFyrrd93n1EpoZGGX8ZkaS)<br>`sha256`: `b96aec6e314f5359f2a07cf1581947ee7c3030f61f4b74b524491a1151fa40ab` |
| `embed_tokens_fp16.onnx` | `637 B` | `sourceSig`: [`4WX4htzF...aPn6BTG1`](https://solscan.io/tx/4WX4htzFYX3E8Fx25d7zPJPSr9Xsarcdji8nrcN2YrDQcZNrfwCkEMyvyHZjxyMySRrv5fk5hECJsiNtaPn6BTG1)<br>`sha256`: `4e12bdaca4b895f95576c5dcc68324691cdcc7fd0912f3900809045381f82f79` |

### MusicGen-Small 300M (4 Artifacts, `452.63 MiB`)

| Asset | Size | Receipts |
| --- | ---: | --- |
| `decoder_model_merged_q4.onnx` | `288.37 MiB` (`302,373,739 B`) | `sourceSig`: [`35kJTh4w...mm5sa4f`](https://solscan.io/tx/35kJTh4wTdPw6cTLxBfdfQp2hkPbs862yYo345Vgn7dFVAZ3DQrGqPjsjdmKfEoXUNvKq1DYbx28j91cZmm5sa4f)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=36Si11D6r7rKiQXX5KAYazmTqd9LSbAfqruSLNL8u5pFNyjqaXB8Kg3a2NiYv8ebtyX8VfvPsVeExprSEcu2TCxc) (`infoHash`: `69397058ce8c64bbdbf14a87dd083a6039fdbd2e`)<br>`sha256`: `78915f801eb40fb323fa2362ffc97bdf05099eaf21b14f5441e13813ef5eef38` |
| `text_encoder_int8.onnx` | `104.93 MiB` (`110,027,935 B`) | `sourceSig`: [`2Mt1eJzj...BGatPzc`](https://solscan.io/tx/2Mt1eJzj4oD2YMsdSCDhRDc5oF7BrP8u3qraQEuR2ByJy36YNNSwSComxXQ2p1naU3TZFbHZCp7xpWyiKBGatPzc)<br>`sha256`: `77494d927d25ea09e6abc8d566281b5b9cd58f39c5f89a7da60e157b0a711607` |
| `encodec_decode_int8.onnx` | `57.03 MiB` (`59,796,619 B`) | `sourceSig`: [`511o9dGo...xzJXnCT`](https://solscan.io/tx/511o9dGozbuM3JjWJ3uKPKzZy8pMhPZb6Lxoj61z7mqsPrTvTqEWswBhXg26U7UTudhAcAaS1GtGavvHFxzJXnCT)<br>`sha256`: `49bc9dd34b782aa667bbf2d83f25b31ec19db39aadc55a61e4161736c98c99bf` |
| `musicgen-tokenizer.json` | `2.31 MiB` (`2,422,191 B`) | `sourceSig`: [`53Eoyb8N...fbeTSSv`](https://solscan.io/tx/53Eoyb8NQza41Rh2cstLczMKebV2rQXiVEZQSc1ee9HyeLZLeTpoEtDMRF4i8CayoosvzQK4QcFEzqfTLfbeTSSv)<br>`sha256`: `a45ba2af379e1d559dbbdf176bb6a338945019534a20e15e07d22bbd0a7544b3` |

### SDXS-512 DreamShaper INT8 Image Gen (5 Artifacts, `423.62 MiB`)

| Asset | Size | Receipts |
| --- | ---: | --- |
| `cm_unet.onnx` | `301.86 MiB` (`316,525,533 B`) | `sourceSig`: [`4pe6jguW...CvxGXQ`](https://solscan.io/tx/4pe6jguWm74qdAVKenES2H8LUYSMjxTEfAagdxsqGQkyQh4LDoMeQerMGX4NGvDtAnYAt2CFnqTHNVMKrxCvxGXQ)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=4bjZoxamiJcSisyMsbBe6BrP5284Tducu6mpiB71euBNWPXGVnsyiVSrPHsUxVb8fL5PCzYqre3cegZV1W4RVWJV) (`infoHash`: `7c81866558a6b98407d6b19a62d4a36d926da848`)<br>`sha256`: `a802eb2183e734ed338077e31ba679e69a54eb1e29bb06752fe5d11fef6df08b` |
| `cm_text_encoder.onnx` | `117.89 MiB` (`123,618,150 B`) | `sourceSig`: [`MdYymus2...of9ZJBR`](https://solscan.io/tx/MdYymus2vfhRTmSrZb8JN2v6mdcv3ckSfiJyrFG5yKfbSLwMtpWwEk5j1qBXr6DE7MEsS7pab2oKwjFiof9ZJBR)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=5B16yTd7SxB5iJFXLWTvw5uYTGaUfMeNKyXagwNJodLQ3f6SNz1kyU8fnxbdFx6XBXVpKwTDqHmd524Y77aQ6zao) (`infoHash`: `79504560ec4087ed3dbe0caa8816d26204f18281`)<br>`sha256`: `61a0e2ce88d383e17cbb9be044a2bf01d5c3c1200095f4824c10ca4e2f1de374` |
| `vae_decoder.onnx` | `2.35 MiB` (`2,467,568 B`) | `sourceSig`: [`oqwiSHrg...63JZtrRa`](https://solscan.io/tx/oqwiSHrg7ekU6TFaqwpYxjpCEZPDKBZCoyb39raGEbtVLFJqwzFWV6tPBeBSV1BZouv92ywSrfRTcM263JZtrRa)<br>`sha256`: `75c5e431703b1d87bcc44f5610b49f6b73594b09857a2263958123afe0be7190` |
| `vocab.json` | `1.01 MiB` (`1,059,962 B`) | `sourceSig`: [`29pN9wNn...XU858r39Q`](https://solscan.io/tx/29pN9wNnhhXDnpr6qUtzwZxHd7zKwgsewzsiwN76xxayYeTaCArtK3YS8KCRnWLxZizCEs66i6XgSr3XU858r39Q)<br>`sha256`: `e089ad92ba36837a0d31433e555c8f45fe601ab5c221d4f607ded32d9f7a4349` |
| `merges.txt` | `512.3 KiB` (`524,619 B`) | `sourceSig`: [`2DiBTWue...urQFDLNs`](https://solscan.io/tx/2DiBTWueqg66ZKxd5WurK8H5qVnGE9wk3Lmi4Q4a94GAiU6T5hWumkZ7gvnfrMzTWF9KfXWowubQqb4murQFDLNs)<br>`sha256`: `9fd691f7c8039210e0fced15865466c65820d09b63988b0174bfe25de299051a` |

### Neural Voice Mode & Offline STT (20 Artifacts, `145.03 MiB`)

| Artifact | Size | Role | Receipts |
| --- | ---: | --- | --- |
| `kokoro-82m-q8.onnx` | `88.08 MiB` (`92,361,116 B`) | Kokoro-82M Q8 TTS (7 voices) | `sourceSig`: [`3xHgRqyy...hu9yG9zd`](https://solscan.io/tx/3xHgRqyyZAAD152QKbXruAswkCgeRg6RLUAvyk5L6skNzcvdghM4N2DLpfGniJd7u8KcY6XtEggeyYvKhu9yG9zd)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=5AKgr3GEj96qonvTwWjFECn6YBJa7dJGnXCzxPqNhjdAAf4JNFfroiqhepDw7PgxyEZ5MQipvu4mVNkvV5kC5jkz)<br>`sha256`: `fbae9257e1e05ffc727e951ef9b9c98418e6d79f1c9b6b13bd59f5c9028a1478` |
| `kitten-tts-nano-0.8-int8.onnx` | `23.24 MiB` (`24,369,971 B`) | KittenTTS Nano 0.8 INT8 fast TTS (8 voices) | `sourceSig`: [`32iuNkhP...ELH3Keov`](https://solscan.io/tx/32iuNkhP6ZpRXrxmWo13xFY2g6MdPsbXCWKibJEuzDFTxRTZNpMN4Qeyk2fu4Tk8yHYshmwiX5eeABQ1ELH3Keov)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=5xAWKqZJRhAUY95boABsu95Ac4qLNuqB9i9fhqjtSUfjjxJVKbTWRuvr6ynmEYkCwsVmNduxtz7JttGfQZRbbYyA)<br>`sha256`: `f7b0afcbee92870b32b8e0276d855b954dc25470c9f051b376ac7eee537c76fc` |
| `moonshine-tiny-decoder-int8.onnx` | `19.25 MiB` (`20,189,512 B`) | Moonshine-Tiny INT8 STT decoder | `sourceSig`: [`3xnFHx8k...1CS9Y4ZrTi`](https://solscan.io/tx/3xnFHx8khq5trNpLiKmTfArE6Nzqf6qoKJkFdZUZCa1uNrU5dp5xJZ9xCFayfsWp1W2MrWjNSHKwcE1CS9Y4ZrTi)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=4GtK9FhHnr3ChPL4jaYJ1Go2hnFtTe34H6jDZgcdFZadq7jeoaXPw4qr73acorCLMbJtDBcXWauhyuB8ntmCayM9)<br>`sha256`: `bd126e9e95c62b2236116f676f80877ddde488599631014149f92196cd8ae3a7` |
| `moonshine-tiny-encoder-int8.onnx` | `7.55 MiB` (`7,919,835 B`) | Moonshine-Tiny INT8 STT encoder | `sourceSig`: [`3UZwPtqC...Yhz6pGU1`](https://solscan.io/tx/3UZwPtqCRshwwbeHsaXoF9LiLFwZin7CBQpqk2kf7PyH8ok7Bs1jgmS6mvpd8NjbavjUFNAac9EyKwtzYhz6pGU1)<br>`manifest`: [Forever Magnet](https://forevermagnet.sol.site/?id=3REZCzEKhVZYEU39oQZTQnfWM8eieqDnX4HDWe8DKW8SJ6Y2BRzGvxZ2AGMSWPeMZ7ekFpTxLUhgSAc4UitRJCHP)<br>`sha256`: `2981b85cfd6a4647ec37fe139e268cbc2c8a24102bf1fbb70dedeb7964995be8` |
| `moonshine-tiny-vocab.json` | `300.1 KiB` (`307,260 B`) | Moonshine-Tiny tokenizer vocab | `sourceSig`: [`2aa7b9Jo...ByVk54EjH`](https://solscan.io/tx/2aa7b9JoowLneAiKAToiW3skR5kRo2g8Nz85yoscvZ7P7Gdcutfx28uyWYT6k8fH9Lyc9SuGDAXHbdXByVk54EjH)<br>`sha256`: `608ca83fc874507e0ff72d0505dc39d9cc95b100e0ce979dbc1625aedd94b532` |

All 7 Kokoro-82M voice embeddings (`af_heart`, `af_bella`, `af_sky`, `am_michael`, `am_adam`, `bf_emma`, `bm_george`) and all 8 KittenTTS Nano 0.8 voice embeddings (`bella`, `jasper`, `luna`, `bruno`, `rosie`, `hugo`, `kiki`, `leo`) are pinned with verified `sourceSig` and SHA-256 digests in [`src/config.ts`](./src/config.ts).

### WebAssembly Runtimes (5 Artifacts, `86.65 MiB`)

| Artifact | Size | Receipts |
| --- | ---: | --- |
| `wllama.wasm` (`@wllama/wllama@4.0.0`) | `10.34 MiB` | `sourceSig`: [`2DUNwwwJ...4KAfJjZz`](https://solscan.io/tx/2DUNwwwJkkpeX5eGnEegwFEJ2UvUhjrpiNUkJHvFeQv47rUh54otmHoPkvbYcDXLanKMtK2dfhq2xPDG4KAfJjZz) |
| `wllama-compat.wasm` (`@wllama/wllama-compat@4.0.0`) | `17.64 MiB` | `sourceSig`: [`3fgwiACQ...Teh8MH9k`](https://solscan.io/tx/3fgwiACQzAGSYoKHY8B4qXWqiGAkUHVUYLGNPdz3PybinJjb4hD331xP3fWB78nitkFX8jh3JRrFgrUVTeh8MH9k) |
| `ort-wasm-simd-threaded.jspi.wasm` (`onnxruntime-web@1.31.1`) | `17.09 MiB` (`17,920,659 B`) | `sourceSig`: [`zs8mH3Dp...rtCtcyVG`](https://solscan.io/tx/zs8mH3DpvRqzFnShtBE8iEDES9drB4uuPPQutoXYLQXukbWD3fM2ygNtEFUuMusqv8ZmSuDm7FN7wyhrtCtcyVG)<br>`sha256`: `b89a3efceeb6df2ba29a66fef59f48fd7b7c22a62af54c3cfe05e63863a07fd5` |
| `ort-wasm-simd-threaded.wasm` (`onnxruntime-web@1.31.1`) | `14.16 MiB` (`14,848,852 B`) | `sourceSig`: [`3AU2t5zS...mR5cNM5vb`](https://solscan.io/tx/3AU2t5zSoMQKU7y63mb67rvF6L6CEYebJR3axNC84jtH6cV27AuZUiQ1peLqeZDHzhedGJgmefWsFL2mR5cNM5vb)<br>`sha256`: `4b884c203b0fa48d057be3332c65513ff85aa3c5bddd6946acc0fab7ecda001d` |
| `ort-wasm-simd-threaded.asyncify.wasm` (`onnxruntime-web@1.31.1`) | `27.42 MiB` (`28,747,738 B`) | `sourceSig`: [`531JRUxx...efD5sYnPz`](https://solscan.io/tx/531JRUxxcrDZgJGanK2WcjHGRG4VDf2UFYj8BNVrgHtUGzj1TfthUzpfDaJ2D6oSZMJoFMP14orWFCEefD5sYnPz)<br>`sha256`: `ca319e9539cd0f1e291cf56074760121eaf39650f5dbf84b6e52c07f4b2944ec` |

---

## Pull Any Model Directly Off Solana (`curl` + `shasum`)

You do not need the `weights.sol.site` UI. Any developer, agent, `llama.cpp`, or Ollama setup can stream raw weights directly from Solana mainnet and verify the exact SHA-256 digest offline:

```bash
# Uncensored Qwen3.5 0.8B (503.07 MiB GGUF -> llama.cpp / Ollama)
curl -fL "https://gateway.solanainternet.com/media/3XMJhJnk5r53e33f8is93KPQyFaHxMQU3MiYA6GVGc9GAcDDSw93sBUBvwPsBGj884oNnGYHAHGZWtHvRykHDTjM" \
  -o Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf
echo "411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0  Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf" | shasum -a 256 -c -

# LFM2 350M (218.69 MiB GGUF)
curl -fL "https://gateway.solanainternet.com/media/2BBysUe45Av3p3CgzpH59DQFz4BQ9hrL4G2Znk3Cc1VrsudcLq26u9mQcpFy8ABb2Wq8nPjctKxkc5VFcD42aFR6" \
  -o LFM2-350M-Q4_K_M.gguf
echo "a4d000c7064bd3b2e42c6845836286a899a4e79cf1791da1a6797b58d575957d  LFM2-350M-Q4_K_M.gguf" | shasum -a 256 -c -

# Uncensored Qwen3.5 2B (1,211.94 MiB GGUF)
curl -fL "https://gateway.solanainternet.com/media/5QB5JBdH5ydaYJZYFx453xgZ8nswq14xgEF1HqG4spyDaJtbusTPjk4HJNSkhEWEo87w6zWWfXFPJ9yXZDF8Ju9H" \
  -o Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf
echo "aa25eea787afe56a097268f7ed3460cb623e1901d2e89cd2b654cabb42f80636  Huihui-Qwen3.5-2B-abliterated.Q4_K_M.gguf" | shasum -a 256 -c -

# Run immediately in llama.cpp
llama-cli -m Huihui-Qwen3.5-0.8B-abliterated.Q4_K_M.gguf -cnv
```

Swap `https://gateway.solanainternet.com` with `https://gateway.iqlabs.dev` or your own self-hosted IQ gateway: identical bytes, identical SHA-256.

---

## ElizaOS Plugin (`@weights-sol/plugin-solana-weights`)

[`packages/plugin-solana-weights`](./packages/plugin-solana-weights) is a standalone TypeScript package that registers `TEXT_SMALL` and `TEXT_LARGE` model providers backed by Solana-inscribed GGUFs (HTTP 206 streaming, fail-closed SHA-256 verification, Forever Magnet `infoHash` resolution, and local `llama.cpp` / `node-llama-cpp` / Ollama adapters with zero Hugging Face dependency):

```ts
import { createSolanaWeightsPlugin } from "@weights-sol/plugin-solana-weights";

export const solanaWeights = createSolanaWeightsPlugin({
  modelSig: "3XMJhJnk5r53e33f8is93KPQyFaHxMQU3MiYA6GVGc9GAcDDSw93sBUBvwPsBGj884oNnGYHAHGZWtHvRykHDTjM",
  expectedSha256: "411e0f945a5d57c63f33bcb5bfa4d5c2711d1ce28cb7635201ac0c311a7dfdf0",
  backend: "llama-cpp", // or "node-llama-cpp" | "ollama"
});
```

---

## Inscribe to Profile (IQ Model B)

Any image or music track generated locally can be inscribed permanently to Solana mainnet and your public IQ Profile (`https://browser.iqlabs.dev/<wallet>`) via lazy-loaded [`src/iq-inscribe.ts`](./src/iq-inscribe.ts) and [`src/components/InscribeModal.tsx`](./src/components/InscribeModal.tsx):

- **Zero initial bundle cost:** `@solana/web3.js`, `@iqlabs-official/solana-sdk`, and `buffer` are dynamically imported only when opening the Inscribe modal.
- **Deterministic burner wallet (Model B):** Connect Phantom, Backpack, Solflare, or any Wallet Standard wallet, sign one off-chain message to derive your browser-local burner, fund with one approval, stream all chunks with zero extra popups, and automatically sweep 100% of unused SOL back to your main wallet.
- **Live Solana rent quoting:** Queries live `getMinimumBalanceForRentExemption` (SIMD-0437 aware) per RPC before signing.

---

## Project Layout

- `src/App.tsx` + `src/styles.css`: Unified multimodal chat composer (`+` tool menu, Vision photo/camera, Image, Music, Dictation, Voice Mode, local thread storage).
- `src/wllama-engine.ts`: `@wllama/wllama@4.0.0` GGUF loader with HTTP 206 streaming, Thinking mode support, and OPFS caching.
- `src/vision-engine.ts` + `src/vision-worker.ts`: `LFM2-VL 450M` WebGPU/WASM vision-language pipeline for uploaded photos and live camera frames.
- `src/sdxs-engine.ts` + `src/sdxs-stage-worker.ts` + `src/onnx-stream-split.ts`: 1-step `SDXS-512` diffusion engine with desktop resident mode and ephemeral per-stage mobile workers.
- `src/music-engine.ts` + `src/music-worker.ts`: `MusicGen-Small 300M` T5 + 4-codebook autoregressive decoder + 32 kHz EnCodec WAV generator.
- `src/voice-tts-engine.ts` + `src/voice-worker.ts` + `src/voice-phonemize.ts` + `src/components/DictationBar.tsx` + `src/components/VoiceDock.tsx`: Offline `Moonshine-Tiny` STT + `Kokoro-82M` / `KittenTTS Nano 0.8` neural voice pipeline.
- `src/forever-magnet.ts` + `src/gguf-verify.ts`: On-chain Forever Magnet board sync, fail-closed SHA-256 verification, and GGUF header checks.
- `packages/plugin-solana-weights/`: Standalone ElizaOS plugin (`@weights-sol/plugin-solana-weights`).

---

## Local Development & Build

```bash
# Install dependencies
npm install

# Run local dev server (copies local wllama and onnxruntime-web WASM into public/wasm/)
npm run dev

# Typecheck and run all 50 tests (44 web + 6 ElizaOS plugin)
npm run typecheck && npm test

# Build full static bundle (dist/)
npm run build

# Build lightweight IQ Pages export (pages-dist/, streams WASM from Solana mainnet)
npm run build:pages

# Serve dist/ locally with HTTP 206 range support (optional LOCAL_MODELS_DIR=./local-models)
npm run preview
```

All gateways, `BOARD_PDA`, `VERIFIED_MODELS`, `LFM2_VL_MODEL`, `SDXS_IMAGE_MODEL`, `MUSICGEN_SMALL_MODEL`, `VOICE_TTS_MODELS`, `MOONSHINE_STT_MODEL`, and WASM signatures live in [`src/config.ts`](./src/config.ts).

## License

MIT

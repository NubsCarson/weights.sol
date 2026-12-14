import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const outDir = path.join(rootDir, "public", "wasm");
fs.mkdirSync(outDir, { recursive: true });

const files = [
  {
    src: path.join(rootDir, "node_modules", "@wllama", "wllama", "esm", "wasm", "wllama.wasm"),
    dst: path.join(outDir, "wllama.wasm"),
  },
  {
    src: path.join(rootDir, "node_modules", "@wllama", "wllama-compat", "wasm", "wllama.wasm"),
    dst: path.join(outDir, "wllama-compat.wasm"),
  },
  {
    src: path.join(
      rootDir,
      "node_modules",
      "onnxruntime-web",
      "dist",
      "ort-wasm-simd-threaded.asyncify.mjs",
    ),
    dst: path.join(outDir, "ort", "ort-wasm-simd-threaded.asyncify.mjs"),
  },
  {
    src: path.join(
      rootDir,
      "node_modules",
      "onnxruntime-web",
      "dist",
      "ort-wasm-simd-threaded.asyncify.wasm",
    ),
    dst: path.join(outDir, "ort", "ort-wasm-simd-threaded.asyncify.wasm"),
  },
  {
    src: path.join(
      rootDir,
      "node_modules",
      "onnxruntime-web",
      "dist",
      "ort-wasm-simd-threaded.jspi.mjs",
    ),
    dst: path.join(outDir, "ort", "ort-wasm-simd-threaded.jspi.mjs"),
  },
  {
    src: path.join(
      rootDir,
      "node_modules",
      "onnxruntime-web",
      "dist",
      "ort-wasm-simd-threaded.jspi.wasm",
    ),
    dst: path.join(outDir, "ort", "ort-wasm-simd-threaded.jspi.wasm"),
  },
  {
    src: path.join(
      rootDir,
      "node_modules",
      "onnxruntime-web",
      "dist",
      "ort-wasm-simd-threaded.mjs",
    ),
    dst: path.join(outDir, "ort", "ort-wasm-simd-threaded.mjs"),
  },
  {
    src: path.join(
      rootDir,
      "node_modules",
      "onnxruntime-web",
      "dist",
      "ort-wasm-simd-threaded.wasm",
    ),
    dst: path.join(outDir, "ort", "ort-wasm-simd-threaded.wasm"),
  },
];

for (const { src, dst } of files) {
  if (!fs.existsSync(src)) {
    throw new Error(`Missing required wasm runtime asset: ${src}`);
  }
  fs.mkdirSync(path.dirname(dst), { recursive: true });
  const srcStat = fs.statSync(src);
  const dstExists = fs.existsSync(dst);
  const dstStat = dstExists ? fs.statSync(dst) : null;
  if (!dstStat || dstStat.size !== srcStat.size) {
    fs.copyFileSync(src, dst);
    const label =
      srcStat.size >= 1024 * 1024
        ? `${(srcStat.size / (1024 * 1024)).toFixed(2)} MiB`
        : `${(srcStat.size / 1024).toFixed(1)} KiB`;
    console.log(`[prepare:wasm] copied ${path.relative(outDir, dst)} (${label})`);
  }
}

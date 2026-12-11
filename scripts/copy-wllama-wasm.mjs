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
];

for (const { src, dst } of files) {
  if (!fs.existsSync(src)) {
    throw new Error(`Missing required wllama wasm binary: ${src}`);
  }
  const srcStat = fs.statSync(src);
  const dstExists = fs.existsSync(dst);
  const dstStat = dstExists ? fs.statSync(dst) : null;
  if (!dstStat || dstStat.size !== srcStat.size) {
    fs.copyFileSync(src, dst);
    console.log(`[prepare:wasm] copied ${path.basename(dst)} (${(srcStat.size / (1024 * 1024)).toFixed(2)} MiB)`);
  }
}

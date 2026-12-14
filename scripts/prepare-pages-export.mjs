import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const rootDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const configPath = path.join(rootDir, "src", "config.ts");
const distDir = path.join(rootDir, "dist");
const pagesDistDir = path.join(rootDir, "pages-dist");

function readConfigConstant(source, name) {
  const match = new RegExp(`export\\s+const\\s+${name}\\s*=\\s*["']([^"']*)["']`).exec(source);
  return match ? match[1].trim() : "";
}

function walkStats(dir) {
  let files = 0;
  let bytes = 0;
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) {
      const sub = walkStats(full);
      files += sub.files;
      bytes += sub.bytes;
    } else if (entry.isFile()) {
      files += 1;
      bytes += fs.statSync(full).size;
    }
  }
  return { files, bytes };
}

const configSource = fs.readFileSync(configPath, "utf8");
const wasmSig = (process.env.WLLAMA_WASM_SIG ?? readConfigConstant(configSource, "WLLAMA_WASM_SIG")).trim();
const compatWasmSig = (
  process.env.WLLAMA_COMPAT_WASM_SIG ?? readConfigConstant(configSource, "WLLAMA_COMPAT_WASM_SIG")
).trim();
const ortWasmSig = (process.env.ORT_WASM_SIG ?? readConfigConstant(configSource, "ORT_WASM_SIG")).trim();
const ortJspiWasmSig = (
  process.env.ORT_JSPI_WASM_SIG ?? readConfigConstant(configSource, "ORT_JSPI_WASM_SIG")
).trim();
const ortBasicWasmSig = (
  process.env.ORT_BASIC_WASM_SIG ?? readConfigConstant(configSource, "ORT_BASIC_WASM_SIG")
).trim();

console.log("[prepare-pages-export] Building dist/...");
execFileSync("npm", ["run", "build"], { cwd: rootDir, stdio: "inherit" });

fs.rmSync(pagesDistDir, { recursive: true, force: true });
fs.cpSync(distDir, pagesDistDir, { recursive: true });

const wasmDir = path.join(pagesDistDir, "wasm");
const omitted = [];

if (wasmSig) {
  const target = path.join(wasmDir, "wllama.wasm");
  if (fs.existsSync(target)) {
    fs.rmSync(target, { force: true });
    omitted.push("wasm/wllama.wasm");
  }
}

if (compatWasmSig) {
  const target = path.join(wasmDir, "wllama-compat.wasm");
  if (fs.existsSync(target)) {
    fs.rmSync(target, { force: true });
    omitted.push("wasm/wllama-compat.wasm");
  }
}

// Strip each ORT .wasm binary when its on-chain sig is configured; keep all tiny same-origin .mjs glue files for COOP/COEP workers.
const ortWasmBinaries = [
  { sig: ortWasmSig, filename: "ort-wasm-simd-threaded.asyncify.wasm" },
  { sig: ortJspiWasmSig, filename: "ort-wasm-simd-threaded.jspi.wasm" },
  { sig: ortBasicWasmSig, filename: "ort-wasm-simd-threaded.wasm" },
];
for (const { sig, filename } of ortWasmBinaries) {
  if (!sig) continue;
  const target = path.join(wasmDir, "ort", filename);
  if (fs.existsSync(target)) {
    fs.rmSync(target, { force: true });
    omitted.push(`wasm/ort/${filename}`);
  }
}

if (fs.existsSync(wasmDir) && fs.readdirSync(wasmDir).length === 0) {
  fs.rmdirSync(wasmDir);
}

const stats = walkStats(pagesDistDir);
const sizeLabel =
  stats.bytes >= 1024 * 1024
    ? `${(stats.bytes / (1024 * 1024)).toFixed(2)} MiB`
    : `${(stats.bytes / 1024).toFixed(1)} KiB`;

console.log(
  `[prepare-pages-export] Ready: pages-dist/ (${stats.files} files, ${sizeLabel})${
    omitted.length ? ` | omitted on-chain WASM: ${omitted.join(", ")}` : " | local WASM kept"
  }`,
);

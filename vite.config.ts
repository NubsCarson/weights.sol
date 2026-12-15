import { defaultClientConditions, defineConfig } from "vite";
import react from "@vitejs/plugin-react";

export default defineConfig({
  base: "./",
  plugins: [react()],
  define: {
    global: "globalThis",
    "process.env": {},
  },
  resolve: {
    conditions: ["onnxruntime-web-use-extern-wasm", ...defaultClientConditions],
  },
  optimizeDeps: {
    exclude: ["onnxruntime-web"],
  },
  worker: {
    format: "es",
  },
  build: {
    outDir: "dist",
    assetsDir: "assets",
    sourcemap: false,
    target: "es2022",
    rollupOptions: {
      output: {
        manualChunks(id) {
          if (
            id.includes("/node_modules/buffer/") ||
            id.includes("/node_modules/base64-js/") ||
            id.includes("/node_modules/ieee754/")
          ) {
            return "vendor-buffer";
          }
          if (id.includes("/node_modules/@solana/web3.js/")) {
            return "vendor-solana-web3";
          }
          if (
            id.includes("/node_modules/@iqlabs-official/solana-sdk/") ||
            id.includes("/node_modules/@coral-xyz/")
          ) {
            return "vendor-iq-sdk";
          }
          if (id.includes("/node_modules/phonemizer/")) {
            return "vendor-phonemizer";
          }
          return undefined;
        },
      },
    },
  },
});

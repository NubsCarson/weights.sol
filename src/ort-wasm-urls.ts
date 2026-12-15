import {
  DEFAULT_GATEWAY,
  ORT_ASYNCIFY_WASM_BYTES,
  ORT_ASYNCIFY_WASM_SHA256,
  ORT_BASIC_WASM_BYTES,
  ORT_BASIC_WASM_SHA256,
  ORT_BASIC_WASM_SIG,
  ORT_JSPI_WASM_BYTES,
  ORT_JSPI_WASM_SHA256,
  ORT_JSPI_WASM_SIG,
  ORT_WASM_SIG,
} from "./config.ts";
import { isLoopbackHost, isValidSignature, normalizeBaseUrl } from "./forever-magnet.ts";
import type { ImageBackend } from "./types.ts";

export type OrtWasmVariant = "jspi" | "basic" | "asyncify";

export interface ResolvedOrtWasmUrls {
  readonly variant: OrtWasmVariant;
  readonly mjsUrl: string;
  readonly wasmUrl: string;
  readonly isRemoteWasm: boolean;
  readonly expectedBytes: number;
  readonly expectedSha256: string;
  readonly sig: string;
}

export const ORT_VARIANT_FILES: Readonly<
  Record<
    OrtWasmVariant,
    {
      readonly mjsRelPath: string;
      readonly wasmRelPath: string;
      readonly bytes: number;
      readonly sha256: string;
    }
  >
> = {
  jspi: {
    mjsRelPath: "./wasm/ort/ort-wasm-simd-threaded.jspi.mjs",
    wasmRelPath: "./wasm/ort/ort-wasm-simd-threaded.jspi.wasm",
    bytes: ORT_JSPI_WASM_BYTES,
    sha256: ORT_JSPI_WASM_SHA256,
  },
  basic: {
    mjsRelPath: "./wasm/ort/ort-wasm-simd-threaded.mjs",
    wasmRelPath: "./wasm/ort/ort-wasm-simd-threaded.wasm",
    bytes: ORT_BASIC_WASM_BYTES,
    sha256: ORT_BASIC_WASM_SHA256,
  },
  asyncify: {
    mjsRelPath: "./wasm/ort/ort-wasm-simd-threaded.asyncify.mjs",
    wasmRelPath: "./wasm/ort/ort-wasm-simd-threaded.asyncify.wasm",
    bytes: ORT_ASYNCIFY_WASM_BYTES,
    sha256: ORT_ASYNCIFY_WASM_SHA256,
  },
};

function resolveRelativeUrl(relativePath: string, baseURI?: string): string {
  const base =
    baseURI ?? (typeof document !== "undefined" ? document.baseURI : "http://localhost/");
  return new URL(relativePath, base).href;
}

export function supportsWasmJspi(): boolean {
  return (
    typeof WebAssembly !== "undefined" &&
    typeof (WebAssembly as unknown as { readonly Suspending?: unknown }).Suspending === "function"
  );
}

export function resolveOrtWasmUrls(
  options: {
    readonly backend?: ImageBackend;
    readonly hasJspi?: boolean;
    readonly variant?: OrtWasmVariant;
    readonly gateway?: string;
    readonly hostname?: string;
    readonly baseURI?: string;
    readonly ortWasmSig?: string;
    readonly ortJspiWasmSig?: string;
    readonly ortBasicWasmSig?: string;
  } = {},
): ResolvedOrtWasmUrls {
  const hostname =
    options.hostname ?? (typeof window !== "undefined" ? window.location.hostname : "localhost");
  const loopback = isLoopbackHost(hostname);
  const cleanGateway = normalizeBaseUrl(options.gateway || DEFAULT_GATEWAY);
  const backend = options.backend ?? "webgpu";
  const hasJspi = options.hasJspi ?? supportsWasmJspi();

  const sigByVariant: Readonly<Record<OrtWasmVariant, string>> = {
    jspi: (options.ortJspiWasmSig ?? ORT_JSPI_WASM_SIG).trim(),
    basic: (options.ortBasicWasmSig ?? ORT_BASIC_WASM_SIG).trim(),
    asyncify: (options.ortWasmSig ?? ORT_WASM_SIG).trim(),
  };

  let candidates: readonly OrtWasmVariant[];
  if (options.variant) {
    candidates = [options.variant];
  } else if (backend === "wasm") {
    candidates = hasJspi ? ["basic", "jspi", "asyncify"] : ["basic", "asyncify"];
  } else {
    candidates = hasJspi ? ["jspi", "asyncify"] : ["asyncify"];
  }

  let chosenVariant: OrtWasmVariant = candidates[0];
  let isRemoteWasm = false;

  if (!loopback) {
    const remoteCandidate = candidates.find((candidate) => isValidSignature(sigByVariant[candidate]));
    if (remoteCandidate) {
      chosenVariant = remoteCandidate;
      isRemoteWasm = true;
    }
  }

  const meta = ORT_VARIANT_FILES[chosenVariant];
  const sig = sigByVariant[chosenVariant];

  return {
    variant: chosenVariant,
    mjsUrl: resolveRelativeUrl(meta.mjsRelPath, options.baseURI),
    wasmUrl: isRemoteWasm
      ? `${cleanGateway}/media/${encodeURIComponent(sig)}`
      : resolveRelativeUrl(meta.wasmRelPath, options.baseURI),
    isRemoteWasm,
    expectedBytes: meta.bytes,
    expectedSha256: meta.sha256,
    sig,
  };
}

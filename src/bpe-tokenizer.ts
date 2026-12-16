// Pure TypeScript HuggingFace ByteLevel BPE tokenizer + LFM2-VL image patchifier.
// Runs inside Web Workers with zero external runtime dependencies.

const UTF8_ENCODER = new TextEncoder();
const UTF8_DECODER = new TextDecoder("utf-8", { fatal: false });

const LFM2_SPLIT_RE =
  /'s|'t|'re|'ve|'m|'ll|'d|'S|'T|'RE|'VE|'M|'LL|'D|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+/gu;

interface HfTokenizerJson {
  readonly model: {
    readonly vocab: Record<string, number>;
    readonly merges: readonly (string | readonly [string, string])[];
  };
  readonly added_tokens?: readonly {
    readonly id: number;
    readonly content: string;
    readonly special?: boolean;
  }[];
}

function buildByteMaps(): {
  readonly byteToChar: Map<number, string>;
  readonly charToByte: Map<string, number>;
} {
  const bytes: number[] = [];
  for (let i = 33; i <= 126; i += 1) bytes.push(i);
  for (let i = 161; i <= 172; i += 1) bytes.push(i);
  for (let i = 174; i <= 255; i += 1) bytes.push(i);

  const chars = bytes.slice();
  let extra = 0;
  for (let b = 0; b < 256; b += 1) {
    if (!bytes.includes(b)) {
      bytes.push(b);
      chars.push(256 + extra);
      extra += 1;
    }
  }

  const byteToChar = new Map<number, string>();
  const charToByte = new Map<string, number>();
  for (let i = 0; i < bytes.length; i += 1) {
    const ch = String.fromCharCode(chars[i]);
    byteToChar.set(bytes[i], ch);
    charToByte.set(ch, bytes[i]);
  }
  return { byteToChar, charToByte };
}

function escapeRegex(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
}

export class ByteLevelBpeTokenizer {
  private readonly vocab: Record<string, number>;
  private readonly idToToken: Map<number, string>;
  private readonly specialTokenIds: Set<number>;
  private readonly addedTokenMap: Map<string, number>;
  private readonly addedTokenRegex: RegExp | null;
  private readonly bpeRanks: Map<string, number>;
  private readonly byteToChar: Map<number, string>;
  private readonly charToByte: Map<string, number>;
  private readonly bpeCache = new Map<string, readonly string[]>();

  constructor(json: HfTokenizerJson) {
    this.vocab = json.model.vocab;
    this.idToToken = new Map<number, string>();
    for (const [token, id] of Object.entries(this.vocab)) {
      this.idToToken.set(id, token);
    }

    this.specialTokenIds = new Set<number>();
    this.addedTokenMap = new Map<string, number>();
    const addedEntries = (json.added_tokens ?? [])
      .filter((t) => t.content.length > 0)
      .slice()
      .sort((a, b) => b.content.length - a.content.length);

    for (const entry of addedEntries) {
      this.idToToken.set(entry.id, entry.content);
      this.addedTokenMap.set(entry.content, entry.id);
      if (entry.special) {
        this.specialTokenIds.add(entry.id);
      }
    }

    this.addedTokenRegex =
      addedEntries.length > 0
        ? new RegExp(addedEntries.map((e) => escapeRegex(e.content)).join("|"), "g")
        : null;

    this.bpeRanks = new Map<string, number>();
    const merges = json.model.merges;
    for (let i = 0; i < merges.length; i += 1) {
      const m = merges[i];
      if (typeof m === "string") {
        const sp = m.indexOf(" ");
        if (sp > 0) {
          this.bpeRanks.set(`${m.slice(0, sp)}\u0000${m.slice(sp + 1)}`, i);
        }
      } else if (Array.isArray(m) && m.length === 2) {
        this.bpeRanks.set(`${m[0]}\u0000${m[1]}`, i);
      }
    }

    const maps = buildByteMaps();
    this.byteToChar = maps.byteToChar;
    this.charToByte = maps.charToByte;
  }

  public getTokenId(token: string, fallback = 0): number {
    return this.addedTokenMap.get(token) ?? this.vocab[token] ?? fallback;
  }

  private bpe(token: string): readonly string[] {
    const cached = this.bpeCache.get(token);
    if (cached) return cached;
    if (token.length <= 1) return [token];

    let word = Array.from(token);
    while (word.length > 1) {
      let minRank = Infinity;
      let bestIdx = -1;
      for (let i = 0; i < word.length - 1; i += 1) {
        const rank = this.bpeRanks.get(`${word[i]}\u0000${word[i + 1]}`);
        if (rank !== undefined && rank < minRank) {
          minRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;

      const first = word[bestIdx];
      const second = word[bestIdx + 1];
      const next: string[] = [];
      let i = 0;
      while (i < word.length) {
        if (i < word.length - 1 && word[i] === first && word[i + 1] === second) {
          next.push(first + second);
          i += 2;
        } else {
          next.push(word[i]);
          i += 1;
        }
      }
      word = next;
    }

    if (this.bpeCache.size < 12_000) {
      this.bpeCache.set(token, word);
    }
    return word;
  }

  private encodePlainSegment(segment: string, out: number[]): void {
    if (!segment) return;
    const pieces = segment.match(LFM2_SPLIT_RE) ?? [segment];
    for (const piece of pieces) {
      const bytes = UTF8_ENCODER.encode(piece);
      let encoded = "";
      for (let i = 0; i < bytes.length; i += 1) {
        encoded += this.byteToChar.get(bytes[i]) ?? "";
      }
      const subTokens = this.bpe(encoded);
      for (const sub of subTokens) {
        const id = this.vocab[sub];
        if (id !== undefined) {
          out.push(id);
        }
      }
    }
  }

  public encode(text: string): number[] {
    const out: number[] = [];
    if (!this.addedTokenRegex) {
      this.encodePlainSegment(text, out);
      return out;
    }

    this.addedTokenRegex.lastIndex = 0;
    let cursor = 0;
    let match: RegExpExecArray | null;
    while ((match = this.addedTokenRegex.exec(text)) !== null) {
      if (match.index > cursor) {
        this.encodePlainSegment(text.slice(cursor, match.index), out);
      }
      const id = this.addedTokenMap.get(match[0]);
      if (id !== undefined) {
        out.push(id);
      }
      cursor = match.index + match[0].length;
    }
    if (cursor < text.length) {
      this.encodePlainSegment(text.slice(cursor), out);
    }
    return out;
  }

  public decode(ids: readonly number[], skipSpecialTokens = true): string {
    const byteChunks: number[] = [];
    let textOut = "";

    const flushBytes = () => {
      if (byteChunks.length === 0) return;
      textOut += UTF8_DECODER.decode(new Uint8Array(byteChunks));
      byteChunks.length = 0;
    };

    for (const id of ids) {
      if (skipSpecialTokens && this.specialTokenIds.has(id)) continue;
      const tok = this.idToToken.get(id);
      if (tok === undefined) continue;
      if (this.specialTokenIds.has(id)) {
        flushBytes();
        textOut += tok;
        continue;
      }
      for (let i = 0; i < tok.length; i += 1) {
        const b = this.charToByte.get(tok[i]);
        if (b !== undefined) {
          byteChunks.push(b);
        } else {
          flushBytes();
          textOut += tok[i];
        }
      }
    }
    flushBytes();
    return textOut;
  }
}

export interface Lfm2ImageGrid {
  readonly width: number;
  readonly height: number;
  readonly patchRows: number;
  readonly patchCols: number;
  readonly numPatches: number;
  readonly numImageTokens: number;
}

/**
 * Pick aspect-preserving dimensions divisible by 32 (patch_size=16 * downsample_factor=2)
 * such that total 16x16 patches fit within maxPatches (default 576 for fast camera, up to 1024).
 */
export function computeLfm2ImageGrid(
  srcWidth: number,
  srcHeight: number,
  maxPatches = 576,
): Lfm2ImageGrid {
  const safeW = Math.max(32, srcWidth);
  const safeH = Math.max(32, srcHeight);
  const patchSize = 16;
  const step = 32; // patch_size * downsample_factor(2)
  const maxAreaPx = maxPatches * patchSize * patchSize;

  let scale = Math.min(1, Math.sqrt(maxAreaPx / (safeW * safeH)));
  // Also cap long edge at 512px (single thumbnail tile without multi-tile overhead).
  scale = Math.min(scale, 512 / Math.max(safeW, safeH));

  let width = Math.max(step, Math.round((safeW * scale) / step) * step);
  let height = Math.max(step, Math.round((safeH * scale) / step) * step);

  while ((width / patchSize) * (height / patchSize) > maxPatches) {
    if (width >= height && width > step) {
      width -= step;
    } else if (height > step) {
      height -= step;
    } else {
      break;
    }
  }

  const patchCols = width / patchSize;
  const patchRows = height / patchSize;
  const numPatches = patchRows * patchCols;
  const numImageTokens = (patchRows / 2) * (patchCols / 2);

  return { width, height, patchRows, patchCols, numPatches, numImageTokens };
}

/**
 * Convert an RGBA pixel buffer (width x height, both multiples of 32) into LFM2-VL's exact
 * flattened patch tensor: shape [1, patchRows * patchCols, 768] with values normalized to [-1, 1]
 * and interleaved [dy, dx, c] ordering inside each 16x16 patch.
 */
export function patchifyLfm2Rgba(
  rgba: Uint8ClampedArray | Uint8Array,
  width: number,
  height: number,
): {
  readonly pixelValues: Float32Array;
  readonly pixelAttentionMask: BigInt64Array;
  readonly spatialShapes: BigInt64Array;
  readonly numPatches: number;
  readonly numImageTokens: number;
} {
  const patchSize = 16;
  const patchCols = Math.floor(width / patchSize);
  const patchRows = Math.floor(height / patchSize);
  const numPatches = patchRows * patchCols;
  const patchDim = patchSize * patchSize * 3; // 768
  const pixelValues = new Float32Array(numPatches * patchDim);
  const scale = 2.0 / 255.0;

  let outIdx = 0;
  for (let py = 0; py < patchRows; py += 1) {
    const baseY = py * patchSize;
    for (let px = 0; px < patchCols; px += 1) {
      const baseX = px * patchSize;
      for (let dy = 0; dy < patchSize; dy += 1) {
        const rowStart = ((baseY + dy) * width + baseX) * 4;
        for (let dx = 0; dx < patchSize; dx += 1) {
          const p = rowStart + dx * 4;
          pixelValues[outIdx++] = rgba[p] * scale - 1.0;
          pixelValues[outIdx++] = rgba[p + 1] * scale - 1.0;
          pixelValues[outIdx++] = rgba[p + 2] * scale - 1.0;
        }
      }
    }
  }

  const pixelAttentionMask = new BigInt64Array(numPatches);
  pixelAttentionMask.fill(1n);
  const spatialShapes = new BigInt64Array([BigInt(patchRows), BigInt(patchCols)]);
  const numImageTokens = (patchRows / 2) * (patchCols / 2);

  return {
    pixelValues,
    pixelAttentionMask,
    spatialShapes,
    numPatches,
    numImageTokens,
  };
}

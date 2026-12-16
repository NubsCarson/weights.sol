// Pure TypeScript OpenAI CLIP BPE tokenizer matching HuggingFace CLIPTokenizer.
// Consumes vocab.json (49,408 tokens) and merges.txt (48,894 BPE merges).

const CLIP_PATTERN =
  /<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+/giu;
const UTF8_ENCODER = new TextEncoder();

export const CLIP_BOS_TOKEN_ID = 49406;
export const CLIP_EOS_TOKEN_ID = 49407;
export const CLIP_MAX_LENGTH = 77;

function buildBytesToUnicode(): Map<number, string> {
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

  const map = new Map<number, string>();
  for (let i = 0; i < bytes.length; i += 1) {
    map.set(bytes[i], String.fromCharCode(chars[i]));
  }
  return map;
}

function getSymbolPairs(word: readonly string[]): Set<string> {
  const pairs = new Set<string>();
  if (word.length < 2) return pairs;
  let prev = word[0];
  for (let i = 1; i < word.length; i += 1) {
    const ch = word[i];
    pairs.add(`${prev}\u0000${ch}`);
    prev = ch;
  }
  return pairs;
}

export class ClipTokenizer {
  private readonly vocab: Readonly<Record<string, number>>;
  private readonly bosTokenId: number;
  private readonly eosTokenId: number;
  private readonly padTokenId: number;
  private readonly byteEncoder: Map<number, string>;
  private readonly bpeRanks: Map<string, number>;
  private readonly cache: Map<string, string>;

  constructor(
    vocab: Readonly<Record<string, number>>,
    mergesText: string,
    options: { readonly padTokenId?: number } = {},
  ) {
    this.vocab = vocab;
    this.bosTokenId = vocab["<|startoftext|>"] ?? CLIP_BOS_TOKEN_ID;
    this.eosTokenId = vocab["<|endoftext|>"] ?? CLIP_EOS_TOKEN_ID;
    this.padTokenId = options.padTokenId ?? this.eosTokenId;
    this.byteEncoder = buildBytesToUnicode();
    this.bpeRanks = new Map<string, number>();

    const lines = mergesText.replace(/\r\n/g, "\n").split("\n");
    let rank = 0;
    // Line 0 is "#version: 0.2"; standard CLIP merges begin at line 1.
    for (let i = 1; i < lines.length; i += 1) {
      const line = lines[i].trim();
      if (!line) continue;
      const parts = line.split(" ");
      if (parts.length !== 2) continue;
      this.bpeRanks.set(`${parts[0]}\u0000${parts[1]}`, rank);
      rank += 1;
    }

    this.cache = new Map<string, string>([
      ["<|startoftext|>", "<|startoftext|>"],
      ["<|endoftext|>", "<|endoftext|>"],
    ]);
  }

  private bpe(token: string): string {
    const cached = this.cache.get(token);
    if (cached !== undefined) return cached;
    if (token.length === 0) return "";

    let word: string[] = [];
    for (let i = 0; i < token.length - 1; i += 1) {
      word.push(token[i]);
    }
    word.push(`${token[token.length - 1]}</w>`);

    let pairs = getSymbolPairs(word);
    if (pairs.size === 0) {
      const single = `${token}</w>`;
      this.cache.set(token, single);
      return single;
    }

    while (true) {
      let minRank = Infinity;
      let bestPair: string | null = null;
      for (const pair of pairs) {
        const rank = this.bpeRanks.get(pair);
        if (rank !== undefined && rank < minRank) {
          minRank = rank;
          bestPair = pair;
        }
      }
      if (bestPair === null) break;

      const [first, second] = bestPair.split("\u0000");
      const nextWord: string[] = [];
      let i = 0;
      while (i < word.length) {
        const j = word.indexOf(first, i);
        if (j === -1) {
          for (let k = i; k < word.length; k += 1) nextWord.push(word[k]);
          break;
        }
        for (let k = i; k < j; k += 1) nextWord.push(word[k]);
        i = j;
        if (word[i] === first && i < word.length - 1 && word[i + 1] === second) {
          nextWord.push(first + second);
          i += 2;
        } else {
          nextWord.push(word[i]);
          i += 1;
        }
      }

      word = nextWord;
      if (word.length === 1) break;
      pairs = getSymbolPairs(word);
    }

    const out = word.join(" ");
    this.cache.set(token, out);
    return out;
  }

  private encodeNumberArray(text: string): number[] {
    const cleaned = text.replace(/\s+/g, " ").trim().toLowerCase();
    const tokenIds: number[] = [];
    const matches = cleaned.match(CLIP_PATTERN) ?? [];

    for (const rawToken of matches) {
      const bytes = UTF8_ENCODER.encode(rawToken);
      let byteEncoded = "";
      for (let i = 0; i < bytes.length; i += 1) {
        byteEncoded += this.byteEncoder.get(bytes[i]) ?? "";
      }
      const pieces = this.bpe(byteEncoded).split(" ");
      for (const piece of pieces) {
        const id = this.vocab[piece];
        tokenIds.push(id !== undefined ? id : this.eosTokenId);
      }
    }

    const maxContent = CLIP_MAX_LENGTH - 2;
    const out = new Array<number>(CLIP_MAX_LENGTH);
    out[0] = this.bosTokenId;
    const count = Math.min(tokenIds.length, maxContent);
    for (let i = 0; i < count; i += 1) {
      out[i + 1] = tokenIds[i];
    }
    out[count + 1] = this.eosTokenId;
    for (let i = count + 2; i < CLIP_MAX_LENGTH; i += 1) {
      out[i] = this.padTokenId;
    }
    return out;
  }

  public encode(text: string): BigInt64Array {
    const arr = this.encodeNumberArray(text);
    const ids = new BigInt64Array(CLIP_MAX_LENGTH);
    for (let i = 0; i < CLIP_MAX_LENGTH; i += 1) {
      ids[i] = BigInt(arr[i]);
    }
    return ids;
  }

  public encodeInt32(text: string): Int32Array {
    const arr = this.encodeNumberArray(text);
    return Int32Array.from(arr);
  }
}

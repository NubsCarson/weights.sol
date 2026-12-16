// Pure TypeScript SentencePiece Unigram tokenizer (for T5 / MusicGen-Small) + 16-bit WAV encoder.

interface UnigramTokenizerJson {
  readonly model: {
    readonly vocab: readonly (readonly [string, number])[];
    readonly unk_id?: number;
  };
}

const METASPACE = "\u2581"; // ▁

export class UnigramTokenizer {
  private readonly pieceToId = new Map<string, number>();
  private readonly pieceToScore = new Map<string, number>();
  private readonly maxPieceLen: number;
  private readonly unkId: number;
  public readonly eosTokenId = 1;
  public readonly padTokenId = 0;

  constructor(json: UnigramTokenizerJson) {
    const vocab = json.model.vocab;
    let maxLen = 1;
    for (let i = 0; i < vocab.length; i += 1) {
      const [piece, score] = vocab[i];
      this.pieceToId.set(piece, i);
      this.pieceToScore.set(piece, score);
      if (piece.length > maxLen) {
        maxLen = piece.length;
      }
    }
    this.maxPieceLen = Math.min(maxLen, 32);
    this.unkId = json.model.unk_id ?? 2;
  }

  private encodeWord(word: string): number[] {
    const s = `${METASPACE}${word}`;
    const n = s.length;
    const bestScore = new Float64Array(n + 1).fill(-Infinity);
    const bestStart = new Int32Array(n + 1).fill(-1);
    const bestId = new Int32Array(n + 1).fill(this.unkId);
    bestScore[0] = 0;

    for (let i = 0; i < n; i += 1) {
      const base = bestScore[i];
      if (!Number.isFinite(base)) continue;
      let matchedAny = false;
      const limit = Math.min(n, i + this.maxPieceLen);
      for (let j = i + 1; j <= limit; j += 1) {
        const sub = s.slice(i, j);
        const score = this.pieceToScore.get(sub);
        if (score !== undefined) {
          matchedAny = true;
          const cand = base + score;
          if (cand > bestScore[j]) {
            bestScore[j] = cand;
            bestStart[j] = i;
            bestId[j] = this.pieceToId.get(sub) ?? this.unkId;
          }
        }
      }
      if (!matchedAny) {
        // Consume 1 UTF-16 code unit as unknown fallback.
        const cand = base - 100;
        if (cand > bestScore[i + 1]) {
          bestScore[i + 1] = cand;
          bestStart[i + 1] = i;
          bestId[i + 1] = this.unkId;
        }
      }
    }

    const ids: number[] = [];
    let pos = n;
    while (pos > 0 && bestStart[pos] >= 0) {
      ids.push(bestId[pos]);
      pos = bestStart[pos];
    }
    ids.reverse();
    return ids;
  }

  public encode(text: string): BigInt64Array {
    const cleaned = text.replace(/\s+/g, " ").trim();
    const out: number[] = [];
    if (cleaned.length > 0) {
      const words = cleaned.split(" ");
      for (const word of words) {
        if (!word) continue;
        const ids = this.encodeWord(word);
        for (const id of ids) out.push(id);
      }
    }
    out.push(this.eosTokenId);

    const result = new BigInt64Array(out.length);
    for (let i = 0; i < out.length; i += 1) {
      result[i] = BigInt(out[i]);
    }
    return result;
  }
}

export function encodeMonoPcmToWavBlob(pcm: Float32Array, sampleRate = 32_000): Blob {
  const numSamples = pcm.length;
  const dataBytes = numSamples * 2;
  const buffer = new ArrayBuffer(44 + dataBytes);
  const view = new DataView(buffer);

  const writeStr = (offset: number, s: string) => {
    for (let i = 0; i < s.length; i += 1) {
      view.setUint8(offset + i, s.charCodeAt(i));
    }
  };

  // Peak-normalize softly if quiet or clipping so every beat sounds punchy & clean.
  let peak = 0;
  for (let i = 0; i < numSamples; i += 1) {
    const a = Math.abs(pcm[i]);
    if (a > peak) peak = a;
  }
  const gain = peak > 1e-4 ? Math.min(2.0, 0.94 / peak) : 1.0;

  writeStr(0, "RIFF");
  view.setUint32(4, 36 + dataBytes, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // Mono
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, dataBytes, true);

  let offset = 44;
  for (let i = 0; i < numSamples; i += 1) {
    const s = Math.max(-1, Math.min(1, pcm[i] * gain));
    view.setInt16(offset, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
    offset += 2;
  }

  return new Blob([buffer], { type: "audio/wav" });
}

export function computeWaveformPeaks(pcm: Float32Array, barCount = 64): readonly number[] {
  if (pcm.length === 0 || barCount <= 0) return [];
  const step = Math.max(1, Math.floor(pcm.length / barCount));
  const raw: number[] = [];
  let maxPeak = 0.001;
  for (let i = 0; i < barCount; i += 1) {
    const start = i * step;
    const end = Math.min(pcm.length, start + step);
    let sumSq = 0;
    for (let j = start; j < end; j += 1) {
      const v = pcm[j];
      sumSq += v * v;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, end - start));
    raw.push(rms);
    if (rms > maxPeak) maxPeak = rms;
  }
  return raw.map((v) => Math.max(0.12, Math.min(1, v / maxPeak)));
}

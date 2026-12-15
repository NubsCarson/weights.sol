// Offline English text normalization, IPA phonemization (via lazy-loaded espeak-ng WASM),
// tokenizers for Kokoro-82M and KittenTTS Nano 0.8, and sentence chunking for low-latency streaming.

const KOKORO_VOCAB: Readonly<Record<string, number>> = {
  ";": 1,
  ":": 2,
  ",": 3,
  ".": 4,
  "!": 5,
  "?": 6,
  "\u2014": 9,
  "\u2026": 10,
  '"': 11,
  "(": 12,
  ")": 13,
  "\u201c": 14,
  "\u201d": 15,
  " ": 16,
  "\u0303": 17,
  "\u02a3": 18,
  "\u02a5": 19,
  "\u02a6": 20,
  "\u02a8": 21,
  "\u1d5d": 22,
  "\uab67": 23,
  A: 24,
  I: 25,
  O: 31,
  Q: 33,
  S: 35,
  T: 36,
  W: 39,
  Y: 41,
  "\u1d4a": 42,
  a: 43,
  b: 44,
  c: 45,
  d: 46,
  e: 47,
  f: 48,
  h: 50,
  i: 51,
  j: 52,
  k: 53,
  l: 54,
  m: 55,
  n: 56,
  o: 57,
  p: 58,
  q: 59,
  r: 60,
  s: 61,
  t: 62,
  u: 63,
  v: 64,
  w: 65,
  x: 66,
  y: 67,
  z: 68,
  "\u0251": 69,
  "\u0250": 70,
  "\u0252": 71,
  "\u00e6": 72,
  "\u03b2": 75,
  "\u0254": 76,
  "\u0255": 77,
  "\u00e7": 78,
  "\u0256": 80,
  "\u00f0": 81,
  "\u02a4": 82,
  "\u0259": 83,
  "\u025a": 85,
  "\u025b": 86,
  "\u025c": 87,
  "\u025f": 90,
  "\u0261": 92,
  "\u0265": 99,
  "\u0268": 101,
  "\u026a": 102,
  "\u029d": 103,
  "\u026f": 110,
  "\u0270": 111,
  "\u014b": 112,
  "\u0273": 113,
  "\u0272": 114,
  "\u0274": 115,
  "\u00f8": 116,
  "\u0278": 118,
  "\u03b8": 119,
  "\u0153": 120,
  "\u0279": 123,
  "\u027e": 125,
  "\u027b": 126,
  "\u0281": 128,
  "\u027d": 129,
  "\u0282": 130,
  "\u0283": 131,
  "\u0288": 132,
  "\u02a7": 133,
  "\u028a": 135,
  "\u028b": 136,
  "\u028c": 138,
  "\u0263": 139,
  "\u0264": 140,
  "\u03c7": 142,
  "\u028e": 143,
  "\u0292": 147,
  "\u0294": 148,
  "\u02c8": 156,
  "\u02cc": 157,
  "\u02d0": 158,
  "\u02b0": 162,
  "\u02b2": 164,
  "\u2193": 169,
  "\u2192": 171,
  "\u2197": 172,
  "\u2198": 173,
  "\u1d7b": 177,
};

// StyleTTS2 / KittenTTS 0.8 178-symbol TextCleaner vocabulary
const KITTEN_SYMBOLS: readonly string[] = [
  "$",
  ...';:,.!?¡¿\u2014\u2026"«»\u201c\u201d ',
  ..."ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz",
  ..."ɑɐɒæɓʙβɔɕçɗɖðʤəɘɚɛɜɝɞɟʄɡɠɢʛɦɧħɥʜɨɪʝɭɬɫɮʟɱɯɰŋɳɲɴøɵɸθœɶʘɹɺɾɻʀʁɽʂʃʈʧʉʊʋⱱʌɣɤʍχʎʏʑʐʒʔʡʕʢǀǁǂǃˈˌːˑʼʴʰʱʲʷˠˤ˞↓↑→↗↘\u0329'ᵻ",
];

const KITTEN_VOCAB: Readonly<Record<string, number>> = Object.fromEntries(
  KITTEN_SYMBOLS.map((ch, idx) => [ch, idx]),
);

const PUNCTUATION = ';:,.!?¡¿\u2014\u2026"«»\u201c\u201d(){}[]';
const PUNCTUATION_PATTERN = new RegExp(
  `(\\s*[${PUNCTUATION.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}]+\\s*)+`,
  "g",
);

type EspeakFn = (text: string, language?: string) => Promise<string[]>;
let espeakLoaderPromise: Promise<EspeakFn> | null = null;

export async function loadPhonemizer(): Promise<EspeakFn> {
  if (!espeakLoaderPromise) {
    espeakLoaderPromise = import("phonemizer").then((mod) => {
      const fn = mod.phonemize;
      if (typeof fn !== "function") {
        throw new Error("Offline phonemizer module did not export phonemize().");
      }
      return fn as EspeakFn;
    });
  }
  return espeakLoaderPromise;
}

function splitKeepingDelimiters(text: string, regex: RegExp): { match: boolean; text: string }[] {
  const result: { match: boolean; text: string }[] = [];
  let prev = 0;
  for (const m of text.matchAll(regex)) {
    const fullMatch = m[0];
    const index = m.index ?? 0;
    if (prev < index) {
      result.push({ match: false, text: text.slice(prev, index) });
    }
    if (fullMatch.length > 0) {
      result.push({ match: true, text: fullMatch });
    }
    prev = index + fullMatch.length;
  }
  if (prev < text.length) {
    result.push({ match: false, text: text.slice(prev) });
  }
  return result;
}

function splitNum(match: string): string {
  if (match.includes(".")) return match;
  if (match.includes(":")) {
    const [h, m] = match.split(":").map(Number);
    if (m === 0) return `${h} o'clock`;
    if (m < 10) return `${h} oh ${m}`;
    return `${h} ${m}`;
  }
  const year = parseInt(match.slice(0, 4), 10);
  if (year < 1100 || year % 1000 < 10) return match;
  const left = match.slice(0, 2);
  const right = parseInt(match.slice(2, 4), 10);
  const suffix = match.endsWith("s") ? "s" : "";
  if (year % 1000 >= 100 && year % 1000 <= 999) {
    if (right === 0) return `${left} hundred${suffix}`;
    if (right < 10) return `${left} oh ${right}${suffix}`;
  }
  return `${left} ${right}${suffix}`;
}

function flipMoney(match: string): string {
  const bill = match[0] === "$" ? "dollar" : "pound";
  const rest = match.slice(1);
  if (Number.isNaN(Number(rest))) {
    return `${rest} ${bill}s`;
  }
  if (!match.includes(".")) {
    const suffix = rest === "1" ? "" : "s";
    return `${rest} ${bill}${suffix}`;
  }
  const [b, c] = rest.split(".");
  const d = parseInt((c ?? "0").padEnd(2, "0").slice(0, 2), 10);
  const coins = match[0] === "$" ? (d === 1 ? "cent" : "cents") : d === 1 ? "penny" : "pence";
  return `${b} ${bill}${b === "1" ? "" : "s"} and ${d} ${coins}`;
}

function pointNum(match: string): string {
  const [a, b] = match.split(".");
  return `${a} point ${(b ?? "").split("").join(" ")}`;
}

export function normalizeTextForSpeech(text: string): string {
  return text
    .replace(/[\u2018\u2019]/g, "'")
    .replace(/«/g, "\u201c")
    .replace(/»/g, "\u201d")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/\(/g, "«")
    .replace(/\)/g, "»")
    .replace(/、/g, ", ")
    .replace(/。/g, ". ")
    .replace(/！/g, "! ")
    .replace(/，/g, ", ")
    .replace(/：/g, ": ")
    .replace(/；/g, "; ")
    .replace(/？/g, "? ")
    .replace(/[^\S \n]/g, " ")
    .replace(/  +/g, " ")
    .replace(/(?<=\n) +(?=\n)/g, "")
    .replace(/\bD[Rr]\.(?= [A-Z])/g, "Doctor")
    .replace(/\b(?:Mr\.|MR\.(?= [A-Z]))/g, "Mister")
    .replace(/\b(?:Ms\.|MS\.(?= [A-Z]))/g, "Miss")
    .replace(/\b(?:Mrs\.|MRS\.(?= [A-Z]))/g, "Mrs")
    .replace(/\betc\.(?! [A-Z])/gi, "etc")
    .replace(/\b(y)eah?\b/gi, "$1e'a")
    .replace(/\d*\.\d+|\b\d{4}s?\b|(?<!:)\b(?:[1-9]|1[0-2]):[0-5]\d\b(?!:)/g, splitNum)
    .replace(/(?<=\d),(?=\d)/g, "")
    .replace(
      /[$£]\d+(?:\.\d+)?(?: hundred| thousand| (?:[bm]|tr)illion)*\b|[$£]\d+\.\d\d?\b/gi,
      flipMoney,
    )
    .replace(/\d*\.\d+/g, pointNum)
    .replace(/(?<=\d)-(?=\d)/g, " to ")
    .replace(/(?<=\d)S/g, " S")
    .replace(/(?<=[BCDFGHJ-NP-TV-Z])'?s\b/g, "'S")
    .replace(/(?<=X')S\b/g, "s")
    .replace(/(?:[A-Za-z]\.){2,} [a-z]/g, (m) => m.replace(/\./g, "-"))
    .replace(/(?<=[A-Z])\.(?=[A-Z])/gi, "-")
    .trim();
}

// Split prose into crisp speakable sentence chunks (kept short for ultra-fast time-to-first-audio
// and safely below Kokoro's 510-phoneme & KittenTTS's 400-char style table limits).
export function splitTextIntoSpeechChunks(rawText: string, maxChars = 210): string[] {
  const cleaned = rawText.replace(/\r\n/g, "\n").replace(/\s+/g, " ").trim();
  if (!cleaned) return [];

  const sentences = cleaned
    .split(/(?<=[.!?])\s+(?=[A-Z0-9"'\u201c(a-z])/)
    .map((s) => s.trim())
    .filter(Boolean);

  const chunks: string[] = [];
  for (const sentence of sentences) {
    if (sentence.length <= maxChars) {
      chunks.push(sentence);
      continue;
    }
    // Split oversized sentences on clauses/commas, then words.
    const clauses = sentence.split(/(?<=[,;:])\s+/);
    let current = "";
    for (const clause of clauses) {
      if (!current) {
        if (clause.length <= maxChars) {
          current = clause;
        } else {
          const words = clause.split(/\s+/);
          let line = "";
          for (const w of words) {
            if (line && line.length + 1 + w.length > maxChars) {
              chunks.push(line);
              line = w;
            } else {
              line = line ? `${line} ${w}` : w;
            }
          }
          if (line) current = line;
        }
      } else if (current.length + 1 + clause.length <= maxChars) {
        current = `${current} ${clause}`;
      } else {
        chunks.push(current);
        current = clause;
      }
    }
    if (current) chunks.push(current);
  }
  return chunks;
}

export async function phonemizeForKokoro(
  text: string,
  accent: "us" | "uk" = "us",
): Promise<string> {
  const espeakng = await loadPhonemizer();
  const normalized = normalizeTextForSpeech(text);
  if (!normalized) return "";
  const sections = splitKeepingDelimiters(normalized, PUNCTUATION_PATTERN);
  const lang = accent === "uk" ? "en" : "en-us";
  const parts = await Promise.all(
    sections.map(async ({ match, text: seg }) =>
      match ? seg : (await espeakng(seg, lang)).join(" "),
    ),
  );
  let processed = parts
    .join("")
    .replace(/kəkˈoːɹoʊ/g, "kˈoʊkəɹoʊ")
    .replace(/kəkˈɔːɹəʊ/g, "kˈəʊkəɹəʊ")
    .replace(/ʲ/g, "j")
    .replace(/r/g, "ɹ")
    .replace(/x/g, "k")
    .replace(/ɬ/g, "l")
    .replace(/(?<=[a-zɹː])(?=hˈʌndɹɪd)/g, " ")
    .replace(/ z(?=[;:,.!?¡¿\u2014\u2026"«»\u201c\u201d ]|$)/g, "z");
  if (accent === "us") {
    processed = processed.replace(/(?<=nˈaɪn)ti(?!ː)/g, "di");
  }
  return processed.trim();
}

export function tokenizeKokoroPhonemes(phonemes: string): BigInt64Array {
  const ids: number[] = [0];
  for (const ch of phonemes) {
    const id = KOKORO_VOCAB[ch];
    if (id !== undefined) {
      ids.push(id);
      if (ids.length >= 510) break;
    }
  }
  ids.push(0);
  return BigInt64Array.from(ids.map((n) => BigInt(n)));
}

export async function phonemizeAndTokenizeKitten(text: string): Promise<{
  readonly phonemes: string;
  readonly tokenIds: BigInt64Array;
}> {
  const espeakng = await loadPhonemizer();
  const normalized = normalizeTextForSpeech(text);
  if (!normalized) {
    return { phonemes: "", tokenIds: BigInt64Array.from([0n, 10n, 0n]) };
  }
  const raw = (await espeakng(normalized, "en-us")).join(" ");
  // Match Python's Unicode \w+ (preserving IPA characters inside words instead of splitting them!)
  const spaced = (raw.match(/[\p{L}\p{M}\p{N}_]+|[^\s\p{L}\p{M}\p{N}_]/gu) ?? [raw]).join(" ");
  const ids: number[] = [0];
  for (const ch of spaced) {
    const id = KITTEN_VOCAB[ch];
    if (id !== undefined) {
      ids.push(id);
      if (ids.length >= 398) break;
    }
  }
  ids.push(10, 0);
  return {
    phonemes: spaced,
    tokenIds: BigInt64Array.from(ids.map((n) => BigInt(n))),
  };
}

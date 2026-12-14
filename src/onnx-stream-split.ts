// Zero-dependency incremental SHA-256 and streaming ONNX protobuf external-data splitter
// with JIT QCast/QMul node reordering for low-RAM mobile WebKit/Safari execution.

const SHA256_K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
  0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
  0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
  0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
  0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
  0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

const SHA256_IV = new Uint32Array([
  0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
  0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
]);

export class IncrementalSha256 {
  private readonly h = new Uint32Array(SHA256_IV);
  private readonly buf = new Uint8Array(64);
  private readonly w = new Uint32Array(64);
  private bufLen = 0;
  private totalBytes = 0;
  private cachedHex: string | null = null;

  public get byteLength(): number {
    return this.totalBytes;
  }

  private compress(block: Uint8Array, off: number): void {
    const w = this.w;
    for (let i = 0; i < 16; i += 1) {
      const j = off + i * 4;
      w[i] =
        ((block[j] << 24) | (block[j + 1] << 16) | (block[j + 2] << 8) | block[j + 3]) >>> 0;
    }
    for (let i = 16; i < 64; i += 1) {
      const w15 = w[i - 15];
      const w2 = w[i - 2];
      const s0 = ((w15 >>> 7) | (w15 << 25)) ^ ((w15 >>> 18) | (w15 << 14)) ^ (w15 >>> 3);
      const s1 = ((w2 >>> 17) | (w2 << 15)) ^ ((w2 >>> 19) | (w2 << 13)) ^ (w2 >>> 10);
      w[i] = (w[i - 16] + s0 + w[i - 7] + s1) >>> 0;
    }

    let a = this.h[0];
    let b = this.h[1];
    let c = this.h[2];
    let d = this.h[3];
    let e = this.h[4];
    let f = this.h[5];
    let g = this.h[6];
    let h = this.h[7];

    for (let i = 0; i < 64; i += 1) {
      const s1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (h + s1 + ch + SHA256_K[i] + w[i]) >>> 0;
      const s0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & b) ^ (a & c) ^ (b & c);
      const t2 = (s0 + maj) >>> 0;

      h = g;
      g = f;
      f = e;
      e = (d + t1) >>> 0;
      d = c;
      c = b;
      b = a;
      a = (t1 + t2) >>> 0;
    }

    this.h[0] = (this.h[0] + a) >>> 0;
    this.h[1] = (this.h[1] + b) >>> 0;
    this.h[2] = (this.h[2] + c) >>> 0;
    this.h[3] = (this.h[3] + d) >>> 0;
    this.h[4] = (this.h[4] + e) >>> 0;
    this.h[5] = (this.h[5] + f) >>> 0;
    this.h[6] = (this.h[6] + g) >>> 0;
    this.h[7] = (this.h[7] + h) >>> 0;
  }

  public update(chunk: Uint8Array): this {
    if (this.cachedHex !== null) {
      throw new Error("IncrementalSha256 cannot be updated after digestHex() is called.");
    }
    let off = 0;
    const len = chunk.byteLength;
    this.totalBytes += len;

    if (this.bufLen > 0) {
      const need = 64 - this.bufLen;
      if (len < need) {
        this.buf.set(chunk, this.bufLen);
        this.bufLen += len;
        return this;
      }
      this.buf.set(chunk.subarray(0, need), this.bufLen);
      this.compress(this.buf, 0);
      this.bufLen = 0;
      off = need;
    }

    while (off + 64 <= len) {
      this.compress(chunk, off);
      off += 64;
    }

    if (off < len) {
      this.buf.set(chunk.subarray(off), 0);
      this.bufLen = len - off;
    }

    return this;
  }

  public digestHex(): string {
    if (this.cachedHex !== null) {
      return this.cachedHex;
    }

    const bitLenHi = Math.floor(this.totalBytes / 0x20000000) >>> 0;
    const bitLenLo = (this.totalBytes * 8) >>> 0;

    this.buf[this.bufLen] = 0x80;
    this.bufLen += 1;
    if (this.bufLen > 56) {
      this.buf.fill(0, this.bufLen, 64);
      this.compress(this.buf, 0);
      this.bufLen = 0;
    }
    this.buf.fill(0, this.bufLen, 56);
    const dv = new DataView(this.buf.buffer, this.buf.byteOffset, this.buf.byteLength);
    dv.setUint32(56, bitLenHi, false);
    dv.setUint32(60, bitLenLo, false);
    this.compress(this.buf, 0);

    let out = "";
    for (let i = 0; i < 8; i += 1) {
      out += this.h[i].toString(16).padStart(8, "0");
    }
    this.cachedHex = out;
    return out;
  }
}

const utf8Encoder = new TextEncoder();
const utf8Decoder = new TextDecoder("utf-8");

export function encodeProtobufVarint(value: number): Uint8Array<ArrayBuffer> {
  if (!Number.isSafeInteger(value) || value < 0) {
    throw new RangeError(`Invalid protobuf unsigned varint: ${value}`);
  }
  const bytes: number[] = [];
  let v = value;
  while (v >= 0x80) {
    bytes.push((v & 0x7f) | 0x80);
    v = Math.floor(v / 128);
  }
  bytes.push(v & 0x7f);
  return new Uint8Array(bytes);
}

function concatUint8Arrays(parts: readonly Uint8Array[]): Uint8Array<ArrayBuffer> {
  let total = 0;
  for (const part of parts) {
    total += part.byteLength;
  }
  const out = new Uint8Array(new ArrayBuffer(total));
  let off = 0;
  for (const part of parts) {
    out.set(part, off);
    off += part.byteLength;
  }
  return out;
}

function encodeLengthDelimitedField(fieldNumber: number, payload: Uint8Array): Uint8Array<ArrayBuffer> {
  const tag = encodeProtobufVarint(fieldNumber * 8 + 2);
  const len = encodeProtobufVarint(payload.byteLength);
  return concatUint8Arrays([tag, len, payload]);
}

function encodeStringField(fieldNumber: number, text: string): Uint8Array<ArrayBuffer> {
  return encodeLengthDelimitedField(fieldNumber, utf8Encoder.encode(text));
}

function encodeExternalDataEntry(key: string, value: string): Uint8Array<ArrayBuffer> {
  const entryBody = concatUint8Arrays([encodeStringField(1, key), encodeStringField(2, value)]);
  // TensorProto.external_data is field 13 (wire type 2)
  return encodeLengthDelimitedField(13, entryBody);
}

interface ParsedNode {
  readonly opType: string;
  readonly name: string;
  readonly inputs: readonly string[];
  readonly outputs: readonly string[];
  readonly rawBytes: Uint8Array<ArrayBuffer>;
}

function parseNodeMetadata(rawBytes: Uint8Array<ArrayBuffer>): ParsedNode {
  const inputs: string[] = [];
  const outputs: string[] = [];
  let name = "";
  let opType = "";
  let pos = 0;
  const end = rawBytes.byteLength;

  const readVarint = (): number => {
    let val = 0;
    let mult = 1;
    let count = 0;
    while (pos < end) {
      const b = rawBytes[pos];
      pos += 1;
      count += 1;
      if (count > 10) {
        throw new Error("ONNX NodeProto varint exceeded 10 bytes.");
      }
      val += (b & 0x7f) * mult;
      if ((b & 0x80) === 0) {
        return val;
      }
      mult *= 128;
    }
    throw new Error("Unexpected EOF while reading ONNX NodeProto varint.");
  };

  while (pos < end) {
    const tag = readVarint();
    const fieldNumber = Math.floor(tag / 8);
    const wireType = tag & 7;

    if (wireType === 2) {
      const len = readVarint();
      if (pos + len > end) {
        throw new Error("ONNX NodeProto length-delimited field exceeds message bounds.");
      }
      if (fieldNumber === 1) {
        inputs.push(utf8Decoder.decode(rawBytes.subarray(pos, pos + len)));
      } else if (fieldNumber === 2) {
        outputs.push(utf8Decoder.decode(rawBytes.subarray(pos, pos + len)));
      } else if (fieldNumber === 3) {
        name = utf8Decoder.decode(rawBytes.subarray(pos, pos + len));
      } else if (fieldNumber === 4) {
        opType = utf8Decoder.decode(rawBytes.subarray(pos, pos + len));
      }
      pos += len;
    } else if (wireType === 0) {
      readVarint();
    } else if (wireType === 1) {
      pos += 8;
    } else if (wireType === 5) {
      pos += 4;
    } else {
      throw new Error(`Unsupported ONNX NodeProto wire type ${wireType}.`);
    }
  }

  return { opType, name, inputs, outputs, rawBytes };
}

function reorderCastMulJit(
  nodes: readonly ParsedNode[],
  initializerNames: ReadonlySet<string>,
): { readonly nodes: readonly ParsedNode[]; readonly movedPairs: number } {
  const castByOut = new Map<string, { readonly index: number; readonly node: ParsedNode }>();
  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i];
    if (
      node.opType === "Cast" &&
      node.inputs.length === 1 &&
      node.outputs.length >= 1 &&
      node.name.startsWith("QCast_") &&
      initializerNames.has(node.inputs[0])
    ) {
      castByOut.set(node.outputs[0], { index: i, node });
    }
  }

  const mulByOut = new Map<
    string,
    { readonly castNode: ParsedNode; readonly mulNode: ParsedNode }
  >();
  const deqIndices = new Set<number>();

  for (let i = 0; i < nodes.length; i += 1) {
    const node = nodes[i];
    if (
      node.opType === "Mul" &&
      node.inputs.length === 2 &&
      node.outputs.length >= 1 &&
      node.name.startsWith("QMul_")
    ) {
      const in0 = node.inputs[0];
      const in1 = node.inputs[1];
      const castEntry =
        castByOut.has(in0) && initializerNames.has(in1)
          ? castByOut.get(in0)
          : castByOut.has(in1) && initializerNames.has(in0)
            ? castByOut.get(in1)
            : undefined;
      if (castEntry && !deqIndices.has(castEntry.index)) {
        mulByOut.set(node.outputs[0], { castNode: castEntry.node, mulNode: node });
        deqIndices.add(castEntry.index);
        deqIndices.add(i);
      }
    }
  }

  if (mulByOut.size === 0) {
    return { nodes, movedPairs: 0 };
  }

  const reordered: ParsedNode[] = [];
  const emittedDeq = new Set<string>();
  let movedPairs = 0;

  for (let i = 0; i < nodes.length; i += 1) {
    if (deqIndices.has(i)) continue;
    const node = nodes[i];
    for (const inp of node.inputs) {
      const pair = mulByOut.get(inp);
      if (pair && !emittedDeq.has(inp)) {
        reordered.push(pair.castNode, pair.mulNode);
        emittedDeq.add(inp);
        movedPairs += 1;
      }
    }
    reordered.push(node);
  }

  // Emit any unreferenced pairs at the end so no node is ever dropped.
  for (const [outName, pair] of mulByOut.entries()) {
    if (!emittedDeq.has(outName)) {
      reordered.push(pair.castNode, pair.mulNode);
    }
  }

  return { nodes: reordered, movedPairs };
}

export interface OnnxStreamSplitOptions {
  /** Exact external_data `location` string embedded in TensorProto entries (matches externalData[0].path). */
  readonly externalDataLocation: string;
  /** Minimum TensorProto.raw_data byte length to move to external data (default 1024). */
  readonly externalSizeThreshold?: number;
  /** Whether to move QCast_* + QMul_* pairs immediately before their first consumer (default true). */
  readonly jitReorderCastMul?: boolean;
  /** Streaming sink called with raw_data slices as they arrive (never buffered in JS heap). */
  readonly onExternalDataChunk: (chunk: Uint8Array, offset: number) => void;
}

export interface OnnxStreamSplitResult {
  readonly jitOnnxBytes: Uint8Array<ArrayBuffer>;
  readonly externalDataBytes: number;
  readonly externalizedTensors: number;
  readonly totalInitializers: number;
  readonly totalNodes: number;
  readonly movedCastMulPairs: number;
}

const ParserState = {
  ReadTag: 0,
  ReadVarintValue: 1,
  ReadFixedBytes: 2,
  ReadLength: 3,
  ReadPayloadBuffer: 4,
  StreamExternalData: 5,
} as const;

type ParserStateValue = (typeof ParserState)[keyof typeof ParserState];

type BufferDestination =
  | "model-field"
  | "graph-other"
  | "graph-node"
  | "tensor-kept"
  | "tensor-name"
  | "tensor-existing-ext";

interface ActiveTensorState {
  name: string;
  readonly keptFields: Uint8Array[];
  readonly existingExternalFields: Uint8Array[];
  externalized: boolean;
  externalOffset: number;
  externalLength: number;
}

export class OnnxStreamSplitter {
  private readonly externalDataLocation: string;
  private readonly externalSizeThreshold: number;
  private readonly jitReorderCastMul: boolean;
  private readonly onExternalDataChunk: (chunk: Uint8Array, offset: number) => void;

  private readonly modelFieldsBeforeGraph: Uint8Array[] = [];
  private readonly modelFieldsAfterGraph: Uint8Array[] = [];
  private readonly graphOtherFields: Uint8Array[] = [];
  private readonly nodes: ParsedNode[] = [];
  private readonly initializers: Uint8Array[] = [];
  private readonly initializerNames = new Set<string>();

  private level: 0 | 1 | 2 = 0;
  private state: ParserStateValue = ParserState.ReadTag;
  private seenGraph = false;
  private finished = false;

  private graphRemaining = 0;
  private tensorRemaining = 0;
  private currentTensor: ActiveTensorState | null = null;

  // Varint scratch accumulator (up to 10 bytes across arbitrary chunk boundaries)
  private readonly varintBuf = new Uint8Array(10);
  private varintLen = 0;
  private varintVal = 0;
  private varintMult = 1;

  // Current field metadata
  private currentTagRaw: Uint8Array = new Uint8Array(0);
  private currentFieldNumber = 0;
  private currentWireType = 0;
  private currentDest: BufferDestination = "model-field";

  // Fixed / length-delimited payload buffer
  private payloadBuf: Uint8Array<ArrayBuffer> = new Uint8Array(0);
  private payloadPos = 0;
  private payloadPrefixLen = 0;

  // Streaming external data counters
  private streamRemaining = 0;
  private externalDataOffset = 0;
  private externalizedTensors = 0;

  public constructor(options: OnnxStreamSplitOptions) {
    this.externalDataLocation = options.externalDataLocation;
    this.externalSizeThreshold = options.externalSizeThreshold ?? 1024;
    this.jitReorderCastMul = options.jitReorderCastMul ?? true;
    this.onExternalDataChunk = options.onExternalDataChunk;
  }

  private resetVarint(): void {
    this.varintLen = 0;
    this.varintVal = 0;
    this.varintMult = 1;
  }

  private consumeScopedBytes(count: number): void {
    if (this.level >= 1) {
      this.graphRemaining -= count;
      if (this.graphRemaining < 0) {
        throw new Error("ONNX GraphProto framing underflow while streaming protobuf.");
      }
    }
    if (this.level === 2) {
      this.tensorRemaining -= count;
      if (this.tensorRemaining < 0) {
        throw new Error("ONNX TensorProto framing underflow while streaming protobuf.");
      }
    }
  }

  private maybeCloseFrames(): void {
    if (this.level === 2 && this.tensorRemaining === 0) {
      this.finalizeCurrentTensor();
      this.level = 1;
    }
    if (this.level === 1 && this.graphRemaining === 0) {
      this.level = 0;
    }
  }

  private finalizeCurrentTensor(): void {
    const tensor = this.currentTensor;
    this.currentTensor = null;
    if (!tensor) return;

    if (tensor.name) {
      this.initializerNames.add(tensor.name);
    }

    const parts: Uint8Array[] = [...tensor.keptFields];
    if (tensor.externalized) {
      parts.push(
        encodeExternalDataEntry("location", this.externalDataLocation),
        encodeExternalDataEntry("offset", String(tensor.externalOffset)),
        encodeExternalDataEntry("length", String(tensor.externalLength)),
        // TensorProto.data_location = field 14 (wire type 0, tag 0x70), EXTERNAL = 1
        new Uint8Array([0x70, 0x01]),
      );
      this.externalizedTensors += 1;
    } else if (tensor.existingExternalFields.length > 0) {
      parts.push(...tensor.existingExternalFields);
    }

    this.initializers.push(concatUint8Arrays(parts));
  }

  private appendToDestination(dest: BufferDestination, bytes: Uint8Array<ArrayBuffer>): void {
    if (dest === "model-field") {
      if (this.seenGraph) {
        this.modelFieldsAfterGraph.push(bytes);
      } else {
        this.modelFieldsBeforeGraph.push(bytes);
      }
    } else if (dest === "graph-other") {
      this.graphOtherFields.push(bytes);
    } else if (dest === "graph-node") {
      this.nodes.push(parseNodeMetadata(bytes));
    } else if (dest === "tensor-kept") {
      this.currentTensor?.keptFields.push(bytes);
    } else if (dest === "tensor-existing-ext") {
      this.currentTensor?.existingExternalFields.push(bytes);
    } else if (dest === "tensor-name") {
      if (this.currentTensor) {
        this.currentTensor.name = utf8Decoder.decode(bytes.subarray(this.payloadPrefixLen));
        this.currentTensor.keptFields.push(bytes);
      }
    }
  }

  private resolveScalarDestination(): BufferDestination {
    if (this.level === 0) return "model-field";
    if (this.level === 1) return "graph-other";
    // TensorProto.data_location (field 14) is replaced when externalized
    if (this.currentFieldNumber === 14) return "tensor-existing-ext";
    return "tensor-kept";
  }

  private beginBufferRead(
    dest: BufferDestination,
    prefixParts: readonly Uint8Array[],
    remainingBodyLen: number,
    nextState: ParserStateValue = ParserState.ReadPayloadBuffer,
  ): void {
    let prefixLen = 0;
    for (const part of prefixParts) {
      prefixLen += part.byteLength;
    }
    const buf = new Uint8Array(new ArrayBuffer(prefixLen + remainingBodyLen));
    let off = 0;
    for (const part of prefixParts) {
      buf.set(part, off);
      off += part.byteLength;
    }
    this.currentDest = dest;
    this.payloadBuf = buf;
    this.payloadPos = prefixLen;
    this.payloadPrefixLen = prefixLen;

    if (remainingBodyLen === 0) {
      this.appendToDestination(dest, buf);
      this.payloadBuf = new Uint8Array(0);
      this.state = ParserState.ReadTag;
      this.resetVarint();
      this.maybeCloseFrames();
    } else {
      this.state = nextState;
    }
  }

  public push(chunk: Uint8Array): void {
    if (this.finished) {
      throw new Error("OnnxStreamSplitter cannot accept chunks after finish().");
    }

    let pos = 0;
    const len = chunk.byteLength;

    while (pos < len) {
      if (this.state === ParserState.StreamExternalData) {
        const take = Math.min(len - pos, this.streamRemaining);
        const slice = chunk.subarray(pos, pos + take);
        this.onExternalDataChunk(slice, this.externalDataOffset);
        this.externalDataOffset += take;
        this.streamRemaining -= take;
        this.consumeScopedBytes(take);
        pos += take;

        if (this.streamRemaining === 0) {
          this.state = ParserState.ReadTag;
          this.resetVarint();
          this.maybeCloseFrames();
        }
        continue;
      }

      if (this.state === ParserState.ReadPayloadBuffer || this.state === ParserState.ReadFixedBytes) {
        const need = this.payloadBuf.byteLength - this.payloadPos;
        const take = Math.min(len - pos, need);
        this.payloadBuf.set(chunk.subarray(pos, pos + take), this.payloadPos);
        this.payloadPos += take;
        this.consumeScopedBytes(take);
        pos += take;

        if (this.payloadPos === this.payloadBuf.byteLength) {
          const completed = this.payloadBuf;
          this.payloadBuf = new Uint8Array(0);
          this.appendToDestination(this.currentDest, completed);
          this.state = ParserState.ReadTag;
          this.resetVarint();
          this.maybeCloseFrames();
        }
        continue;
      }

      // Single-byte varint states: ReadTag, ReadVarintValue, ReadLength
      const b = chunk[pos];
      pos += 1;
      this.consumeScopedBytes(1);

      if (this.varintLen >= 10) {
        throw new Error("ONNX protobuf varint exceeded 10 bytes.");
      }
      this.varintBuf[this.varintLen] = b;
      this.varintLen += 1;
      if (this.state !== ParserState.ReadVarintValue) {
        this.varintVal += (b & 0x7f) * this.varintMult;
        this.varintMult *= 128;
      }

      if ((b & 0x80) !== 0) {
        continue;
      }

      const rawVarint = this.varintBuf.slice(0, this.varintLen);

      if (this.state === ParserState.ReadTag) {
        const tag = this.varintVal;
        this.currentTagRaw = rawVarint;
        this.currentFieldNumber = Math.floor(tag / 8);
        this.currentWireType = tag & 7;
        this.resetVarint();

        if (this.currentWireType === 0) {
          this.currentDest = this.resolveScalarDestination();
          this.state = ParserState.ReadVarintValue;
        } else if (this.currentWireType === 1) {
          this.beginBufferRead(
            this.resolveScalarDestination(),
            [this.currentTagRaw],
            8,
            ParserState.ReadFixedBytes,
          );
        } else if (this.currentWireType === 5) {
          this.beginBufferRead(
            this.resolveScalarDestination(),
            [this.currentTagRaw],
            4,
            ParserState.ReadFixedBytes,
          );
        } else if (this.currentWireType === 2) {
          this.state = ParserState.ReadLength;
        } else {
          throw new Error(`Unsupported ONNX protobuf wire type ${this.currentWireType}.`);
        }
        continue;
      }

      if (this.state === ParserState.ReadVarintValue) {
        const combined = concatUint8Arrays([this.currentTagRaw, rawVarint]);
        this.appendToDestination(this.currentDest, combined);
        this.state = ParserState.ReadTag;
        this.resetVarint();
        this.maybeCloseFrames();
        continue;
      }

      // ParserState.ReadLength
      const fieldLen = this.varintVal;
      this.resetVarint();

      if (this.level === 0 && this.currentFieldNumber === 7) {
        // ModelProto.graph
        if (this.seenGraph) {
          throw new Error("ONNX ModelProto contains multiple graph fields.");
        }
        this.seenGraph = true;
        this.level = 1;
        this.graphRemaining = fieldLen;
        this.state = ParserState.ReadTag;
        this.maybeCloseFrames();
        continue;
      }

      if (this.level === 1 && this.currentFieldNumber === 1) {
        // GraphProto.node (store raw NodeProto payload without outer tag/len)
        this.beginBufferRead("graph-node", [], fieldLen);
        continue;
      }

      if (this.level === 1 && this.currentFieldNumber === 5) {
        // GraphProto.initializer (descend into TensorProto)
        this.currentTensor = {
          name: "",
          keptFields: [],
          existingExternalFields: [],
          externalized: false,
          externalOffset: 0,
          externalLength: 0,
        };
        this.level = 2;
        this.tensorRemaining = fieldLen;
        this.state = ParserState.ReadTag;
        this.maybeCloseFrames();
        continue;
      }

      if (this.level === 2 && this.currentFieldNumber === 9) {
        // TensorProto.raw_data
        if (fieldLen > 0 && fieldLen >= this.externalSizeThreshold && this.currentTensor) {
          this.currentTensor.externalized = true;
          this.currentTensor.externalOffset = this.externalDataOffset;
          this.currentTensor.externalLength = fieldLen;
          this.streamRemaining = fieldLen;
          this.state = ParserState.StreamExternalData;
        } else {
          this.beginBufferRead("tensor-kept", [this.currentTagRaw, rawVarint], fieldLen);
        }
        continue;
      }

      if (this.level === 2 && this.currentFieldNumber === 8) {
        // TensorProto.name
        this.beginBufferRead("tensor-name", [this.currentTagRaw, rawVarint], fieldLen);
        continue;
      }

      if (this.level === 2 && this.currentFieldNumber === 13) {
        // TensorProto.external_data (dropped if replaced by new external_data)
        this.beginBufferRead("tensor-existing-ext", [this.currentTagRaw, rawVarint], fieldLen);
        continue;
      }

      const dest: BufferDestination =
        this.level === 0 ? "model-field" : this.level === 1 ? "graph-other" : "tensor-kept";
      this.beginBufferRead(dest, [this.currentTagRaw, rawVarint], fieldLen);
    }
  }

  public finish(): OnnxStreamSplitResult {
    if (this.finished) {
      throw new Error("OnnxStreamSplitter.finish() has already been called.");
    }
    this.finished = true;

    if (this.state !== ParserState.ReadTag || this.varintLen !== 0 || this.level !== 0) {
      throw new Error(
        `Truncated ONNX protobuf stream (state=${this.state}, level=${this.level}, graphRem=${this.graphRemaining}, tensorRem=${this.tensorRemaining}).`,
      );
    }
    if (!this.seenGraph) {
      throw new Error("ONNX ModelProto stream did not contain a GraphProto (field 7).");
    }

    const { nodes: finalNodes, movedPairs } = this.jitReorderCastMul
      ? reorderCastMulJit(this.nodes, this.initializerNames)
      : { nodes: this.nodes, movedPairs: 0 };

    const graphParts: Uint8Array[] = [];
    for (const node of finalNodes) {
      graphParts.push(encodeLengthDelimitedField(1, node.rawBytes));
    }
    for (const initBytes of this.initializers) {
      graphParts.push(encodeLengthDelimitedField(5, initBytes));
    }
    for (const other of this.graphOtherFields) {
      graphParts.push(other);
    }
    const graphPayload = concatUint8Arrays(graphParts);
    const encodedGraphField = encodeLengthDelimitedField(7, graphPayload);

    const modelParts: Uint8Array[] = [
      ...this.modelFieldsBeforeGraph,
      encodedGraphField,
      ...this.modelFieldsAfterGraph,
    ];
    const jitOnnxBytes = concatUint8Arrays(modelParts);

    return {
      jitOnnxBytes,
      externalDataBytes: this.externalDataOffset,
      externalizedTensors: this.externalizedTensors,
      totalInitializers: this.initializers.length,
      totalNodes: finalNodes.length,
      movedCastMulPairs: movedPairs,
    };
  }
}

// png-squeeze — smallest lossless PNG for 1280x720 screenshots.
// Node 22, standard library only. Fully deterministic: the candidate lists are
// fixed, there is no clock, no randomness and no environment-dependent choice.
// Reads MAKEFUN_INPUT_DIR/<id>/image.png and writes
// MAKEFUN_OUTPUT_DIR/<id>/image.png for i001..i008.
//
// Method, in short:
//  1. Decode the input PNG to RGBA with a small decoder of our own.
//  2. Analyse the pixels: opaque? grey? how many distinct colours (cap 257)?
//  3. Try every colour form that can hold the pixels exactly:
//     palette (two entry orders), grey / grey+alpha, RGB / RGBA, and a single
//     transparent value written as a tRNS key instead of an alpha channel.
//  4. For each form, try the filter plans the kit's screen uses: one fixed
//     filter per row, the minimum-sum pick per row, the fewest-pairs pick per
//     row, and brute force (every filter weighed by a small deflate run over
//     the 32 KiB of filtered data written before the row).
//  5. Weigh every candidate with zlib level 6 plus its PLTE/tRNS overhead and
//     keep the two smallest.
//  6. Re-compress the two finalists at level 9, also with a filtered strategy
//     and with block splits (a sync flush mid-image, at the thirds and
//     quarters, and every 90 or 45 rows), and keep the smallest stream.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { constants, createDeflate, deflateSync, inflateSync } from 'node:zlib';

const IDS = ['i001', 'i002', 'i003', 'i004', 'i005', 'i006', 'i007', 'i008'];
const BRUTE_CONTEXT = 32768; // bytes of filtered data a brute trial looks back over
const BRUTE_LEVEL = 4; // zlib level a brute trial is weighed at

// ---------------------------------------------------------------- CRC-32
const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    table[n] = c;
  }
  return table;
})();

function crc32(bytes: Uint8Array, from: number, to: number): number {
  let c = -1;
  for (let i = from; i < to; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

// ---------------------------------------------------------------- PNG out
const PNG_SIG = Uint8Array.of(137, 80, 78, 71, 13, 10, 26, 10);
const ascii = (s: string) => Uint8Array.from(s, (ch) => ch.charCodeAt(0));

function ihdrBytes(width: number, height: number, colourType: number): Uint8Array {
  const d = new Uint8Array(13);
  const v = new DataView(d.buffer);
  v.setUint32(0, width);
  v.setUint32(4, height);
  d[8] = 8; // bit depth
  d[9] = colourType;
  return d;
}

// Assemble a PNG from [type, data] chunks: signature, length, type, data, CRC.
function assemblePng(chunks: Array<[string, Uint8Array]>): Buffer {
  let size = PNG_SIG.length;
  for (const [, data] of chunks) size += 12 + data.length;
  const out = new Uint8Array(size);
  const view = new DataView(out.buffer);
  out.set(PNG_SIG, 0);
  let at = PNG_SIG.length;
  for (const [type, data] of chunks) {
    view.setUint32(at, data.length);
    out.set(ascii(type), at + 4);
    out.set(data, at + 8);
    view.setUint32(at + 8 + data.length, crc32(out, at + 4, at + 8 + data.length));
    at += 12 + data.length;
  }
  return Buffer.from(out);
}

// ---------------------------------------------------------------- PNG in
const CHANNELS: Record<number, number> = { 0: 1, 2: 3, 3: 1, 4: 2, 6: 4 };

function paethPredictor(a: number, b: number, c: number): number {
  const p = a + b - c;
  const pa = Math.abs(p - a);
  const pb = Math.abs(p - b);
  const pc = Math.abs(p - c);
  if (pa <= pb && pa <= pc) return a;
  return pb <= pc ? b : c;
}

interface Decoded {
  width: number;
  height: number;
  rgba: Uint8Array;
}

// Decode a bit-depth-8, non-interlaced PNG of colour type 0/2/3/4/6 to RGBA.
function decodePng(file: Uint8Array): Decoded {
  if (file.length < 8 || PNG_SIG.some((b, i) => file[i] !== b)) {
    throw new Error('input is not a PNG');
  }
  const view = new DataView(file.buffer, file.byteOffset, file.byteLength);
  let at = 8;
  let header: { width: number; height: number; colourType: number } | null = null;
  let palette: Uint8Array | null = null;
  let trns: Uint8Array | null = null;
  const idatParts: Uint8Array[] = [];
  let ended = false;
  while (at < file.length) {
    if (ended) throw new Error('bytes after IEND');
    const len = view.getUint32(at);
    const type = String.fromCharCode(file[at + 4], file[at + 5], file[at + 6], file[at + 7]);
    if (crc32(file, at + 4, at + 8 + len) !== view.getUint32(at + 8 + len)) {
      throw new Error(`${type} chunk fails its CRC`);
    }
    const data = file.subarray(at + 8, at + 8 + len);
    at += 12 + len;
    if (type === 'IHDR') {
      const dv = new DataView(data.buffer, data.byteOffset, 13);
      header = { width: dv.getUint32(0), height: dv.getUint32(4), colourType: data[9] };
      if (data[8] !== 8 || data[12] !== 0) throw new Error('unsupported bit depth or interlace');
    } else if (type === 'PLTE') {
      palette = data;
    } else if (type === 'tRNS') {
      trns = data;
    } else if (type === 'IDAT') {
      idatParts.push(data);
    } else if (type === 'IEND') {
      ended = true;
    } else {
      throw new Error(`unexpected chunk ${type}`);
    }
  }
  if (!header || idatParts.length === 0) throw new Error('missing IHDR or IDAT');
  const { width, height, colourType } = header;
  const bpp = CHANNELS[colourType];
  const stride = width * bpp;
  const expected = height * (stride + 1);
  const raw = inflateSync(idatParts.length === 1 ? idatParts[0] : Buffer.concat(idatParts), {
    maxOutputLength: expected + 1,
  });
  if (raw.length !== expected) throw new Error('IDAT inflates to the wrong length');

  // Unfilter row by row, in place into samples.
  const samples = new Uint8Array(height * stride);
  for (let y = 0; y < height; y++) {
    const ft = raw[y * (stride + 1)];
    if (ft > 4) throw new Error(`row ${y} has filter type ${ft}`);
    const src = y * (stride + 1) + 1;
    const o = y * stride;
    const p = o - stride;
    if (ft === 0) {
      samples.set(raw.subarray(src, src + stride), o);
    } else if (ft === 1) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (i >= bpp ? samples[o + i - bpp] : 0);
    } else if (ft === 2) {
      for (let i = 0; i < stride; i++) samples[o + i] = raw[src + i] + (y > 0 ? samples[p + i] : 0);
    } else if (ft === 3) {
      for (let i = 0; i < stride; i++) {
        samples[o + i] =
          raw[src + i] + (((i >= bpp ? samples[o + i - bpp] : 0) + (y > 0 ? samples[p + i] : 0)) >> 1);
      }
    } else {
      for (let i = 0; i < stride; i++) {
        const a = i >= bpp ? samples[o + i - bpp] : 0;
        const b = y > 0 ? samples[p + i] : 0;
        const c = y > 0 && i >= bpp ? samples[p + i - bpp] : 0;
        samples[o + i] = raw[src + i] + paethPredictor(a, b, c);
      }
    }
  }

  // Expand the samples to RGBA.
  const n = width * height;
  const rgba = new Uint8Array(n * 4);
  if (colourType === 6) {
    rgba.set(samples);
  } else if (colourType === 2) {
    const key = trns === null ? -1 : (trns[1] << 16) | (trns[3] << 8) | trns[5];
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 3, d += 4) {
      rgba[d] = samples[s];
      rgba[d + 1] = samples[s + 1];
      rgba[d + 2] = samples[s + 2];
      rgba[d + 3] = ((samples[s] << 16) | (samples[s + 1] << 8) | samples[s + 2]) === key ? 0 : 255;
    }
  } else if (colourType === 0) {
    const key = trns === null ? -1 : trns[1];
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const g = samples[i];
      rgba[d] = rgba[d + 1] = rgba[d + 2] = g;
      rgba[d + 3] = g === key ? 0 : 255;
    }
  } else if (colourType === 4) {
    for (let i = 0, s = 0, d = 0; i < n; i++, s += 2, d += 4) {
      rgba[d] = rgba[d + 1] = rgba[d + 2] = samples[s];
      rgba[d + 3] = samples[s + 1];
    }
  } else {
    if (palette === null) throw new Error('palette image without PLTE');
    const entries = palette.length / 3;
    for (let i = 0, d = 0; i < n; i++, d += 4) {
      const e = samples[i];
      if (e >= entries) throw new Error('palette index out of range');
      rgba[d] = palette[e * 3];
      rgba[d + 1] = palette[e * 3 + 1];
      rgba[d + 2] = palette[e * 3 + 2];
      rgba[d + 3] = trns !== null && e < trns.length ? trns[e] : 255;
    }
  }
  return { width, height, rgba };
}

// ---------------------------------------------------------------- analysis
interface Colour {
  rgba: [number, number, number, number];
  word: number;
  count: number;
}

interface Analysis {
  opaque: boolean;
  grey: boolean;
  colours: Colour[] | null; // null when more than 256 distinct colours
}

// One pass: opaque? grey? distinct colours (stops counting past 256).
function analyse(rgba: Uint8Array): Analysis {
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  let opaque = true;
  let grey = true;
  const counts = new Map<number, number>();
  let many = false;
  for (let i = 0, d = 0; i < n; i++, d += 4) {
    if (rgba[d + 3] !== 255) opaque = false;
    if (rgba[d] !== rgba[d + 1] || rgba[d] !== rgba[d + 2]) grey = false;
    if (!many) {
      const c = words[i];
      const k = counts.get(c);
      if (k === undefined) {
        if (counts.size === 256) many = true;
        else counts.set(c, 1);
      } else counts.set(c, k + 1);
    }
  }
  // Read each colour back from its bytes, never from the word, so the result
  // does not depend on the platform's byte order.
  const colours = many
    ? null
    : [...counts.keys()].map((c) => {
        const b = new Uint8Array(Uint32Array.of(c).buffer);
        return { rgba: [b[0], b[1], b[2], b[3]] as [number, number, number, number], word: c, count: counts.get(c) ?? 0 };
      });
  return { opaque, grey, colours };
}

// The one fully transparent value (grey sample or RGB triple) the image may
// mark with a tRNS key instead of carrying an alpha channel: every pixel is
// opaque or exactly that value at alpha 0, and no opaque pixel uses it.
function transparentKey(rgba: Uint8Array, grey: boolean): number | null {
  let key = -1;
  for (let d = 0; d < rgba.length; d += 4) {
    const a = rgba[d + 3];
    if (a === 255) continue;
    if (a !== 0) return null;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (key === -1) key = v;
    else if (key !== v) return null;
  }
  if (key === -1) return null;
  for (let d = 0; d < rgba.length; d += 4) {
    if (rgba[d + 3] !== 255) continue;
    const v = grey ? rgba[d] : (rgba[d] << 16) | (rgba[d + 1] << 8) | rgba[d + 2];
    if (v === key) return null;
  }
  return key;
}

// ---------------------------------------------------------------- forms
interface Form {
  colourType: number;
  bpp: number;
  samples: Uint8Array;
  plte: Uint8Array | null;
  trns: Uint8Array | null;
  filters: Array<number | 'minsum' | 'pairs' | 'brute'>;
}

const luminanceOf = (c: Colour) => 299 * c.rgba[0] + 587 * c.rgba[1] + 114 * c.rgba[2];

// Palette entries in writing order: transparent entries first (by alpha, so
// the tRNS chunk stays short), then by the chosen order.
function orderPalette(colours: Colour[], order: 'count' | 'luminance'): Colour[] {
  return [...colours].sort((x, y) => {
    const tx = x.rgba[3] === 255 ? 1 : 0;
    const ty = y.rgba[3] === 255 ? 1 : 0;
    if (tx !== ty) return tx - ty;
    if (tx === 0 && x.rgba[3] !== y.rgba[3]) return x.rgba[3] - y.rgba[3];
    if (order === 'luminance') return luminanceOf(x) - luminanceOf(y) || x.word - y.word;
    return y.count - x.count || x.word - y.word;
  });
}

function paletteForm(rgba: Uint8Array, colours: Colour[], order: 'count' | 'luminance'): Form {
  const entries = orderPalette(colours, order);
  const index = new Map(entries.map((c, i) => [c.word, i]));
  const plte = new Uint8Array(entries.length * 3);
  let transparent = 0;
  entries.forEach((c, i) => {
    plte[i * 3] = c.rgba[0];
    plte[i * 3 + 1] = c.rgba[1];
    plte[i * 3 + 2] = c.rgba[2];
    if (c.rgba[3] !== 255) transparent = i + 1;
  });
  const trns = transparent === 0 ? null : Uint8Array.from(entries.slice(0, transparent), (c) => c.rgba[3]);
  const n = rgba.length >>> 2;
  const words = new Uint32Array(rgba.buffer, rgba.byteOffset, n);
  const indices = new Uint8Array(n);
  for (let i = 0; i < n; i++) indices[i] = index.get(words[i]) ?? 0;
  return {
    colourType: 3,
    bpp: 1,
    samples: indices,
    plte,
    trns,
    filters: order === 'count' ? [0] : [0, 'minsum', 'brute'],
  };
}

// The image's samples in a channel colour type (0, 2, 4 or 6) from its RGBA.
function channelSamples(rgba: Uint8Array, ct: number): Uint8Array {
  const n = rgba.length >>> 2;
  if (ct === 6) return rgba;
  const ch = ct === 0 ? 1 : ct === 4 ? 2 : 3;
  const out = new Uint8Array(n * ch);
  for (let i = 0, d = 0, s = 0; i < n; i++, d += 4, s += ch) {
    if (ct === 0) out[s] = rgba[d];
    else if (ct === 4) {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 3];
    } else {
      out[s] = rgba[d];
      out[s + 1] = rgba[d + 1];
      out[s + 2] = rgba[d + 2];
    }
  }
  return out;
}

// Every form that can hold this image exactly, in screening order.
function formsOf(rgba: Uint8Array): Form[] {
  const { opaque, grey, colours } = analyse(rgba);
  const forms: Form[] = [];
  if (colours !== null) {
    forms.push(paletteForm(rgba, colours, 'count'));
    forms.push(paletteForm(rgba, colours, 'luminance'));
    // A palette holds a non-grey image in a third of the bytes of RGB or
    // less, so its RGB/RGBA form is not tried.
    if (!grey) return forms;
  }
  const key = opaque ? null : transparentKey(rgba, grey);
  let ct: number;
  let trns: Uint8Array | null = null;
  if (grey) {
    ct = opaque || key !== null ? 0 : 4;
    if (key !== null) trns = Uint8Array.of(0, key);
  } else {
    ct = opaque || key !== null ? 2 : 6;
    if (key !== null) trns = Uint8Array.of(0, key >>> 16, 0, (key >>> 8) & 0xff, 0, key & 0xff);
  }
  const bpp = { 0: 1, 2: 3, 4: 2, 6: 4 }[ct] ?? 4;
  forms.push({
    colourType: ct,
    bpp,
    samples: channelSamples(rgba, ct),
    plte: null,
    trns,
    filters: [0, 1, 2, 4, 'minsum', 'pairs', 'brute'],
  });
  return forms;
}

// ---------------------------------------------------------------- filtering
function filterRowInto(type: number, cur: Uint8Array, prev: Uint8Array | null, bpp: number, out: Uint8Array): void {
  const n = cur.length;
  if (type === 0) {
    out.set(cur);
  } else if (type === 1) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (i >= bpp ? cur[i - bpp] : 0);
  } else if (type === 2) {
    for (let i = 0; i < n; i++) out[i] = cur[i] - (prev === null ? 0 : prev[i]);
  } else if (type === 3) {
    for (let i = 0; i < n; i++) {
      out[i] = cur[i] - (((i >= bpp ? cur[i - bpp] : 0) + (prev === null ? 0 : prev[i])) >> 1);
    }
  } else {
    for (let i = 0; i < n; i++) {
      const a = i >= bpp ? cur[i - bpp] : 0;
      const b = prev === null ? 0 : prev[i];
      const c = prev !== null && i >= bpp ? prev[i - bpp] : 0;
      out[i] = cur[i] - paethPredictor(a, b, c);
    }
  }
}

// Sum of a filtered row's bytes read as signed values (-128..127), absolute.
function signedAbsSum(row: Uint8Array): number {
  let s = 0;
  for (let i = 0; i < row.length; i++) {
    const v = row[i];
    s += v < 128 ? v : 256 - v;
  }
  return s;
}

// How many distinct pairs of neighbouring bytes a filtered row holds.
function distinctPairs(row: Uint8Array, seen: Uint32Array, stamp: number): number {
  let n = 0;
  for (let i = 1; i < row.length; i++) {
    const pair = (row[i - 1] << 8) | row[i];
    if (seen[pair] !== stamp) {
      seen[pair] = stamp;
      n++;
    }
  }
  return n;
}

type FilterChoice = number | 'minsum' | 'pairs' | 'brute';

// Filter every row of `samples` by `choice` into `raw` (each row behind its
// filter byte). For 'brute', each row tries all five filters and keeps the one
// whose trial compresses smallest at level 4 with the 32 KiB of filtered data
// written before it as the dictionary.
function filterSamples(
  samples: Uint8Array,
  width: number,
  height: number,
  bpp: number,
  choice: FilterChoice,
  raw: Uint8Array,
): Uint8Array {
  const stride = width * bpp;
  const trials: Uint8Array[] = [];
  for (let t = 0; t < 5; t++) {
    const row = new Uint8Array(stride + 1);
    row[0] = t;
    trials.push(row);
  }
  const seen = new Uint32Array(65536);
  let stamp = 0;
  for (let y = 0; y < height; y++) {
    const cur = samples.subarray(y * stride, (y + 1) * stride);
    const prev = y === 0 ? null : samples.subarray((y - 1) * stride, y * stride);
    const at = y * (stride + 1);
    if (typeof choice === 'number') {
      raw[at] = choice;
      filterRowInto(choice, cur, prev, bpp, raw.subarray(at + 1, at + 1 + stride));
      continue;
    }
    const before = raw.subarray(Math.max(0, at - BRUTE_CONTEXT), at);
    let type = 0;
    let best = Infinity;
    for (let t = 0; t < 5; t++) {
      filterRowInto(t, cur, prev, bpp, trials[t].subarray(1));
      let cost: number;
      if (choice === 'minsum') cost = signedAbsSum(trials[t].subarray(1));
      else if (choice === 'pairs') cost = distinctPairs(trials[t].subarray(1), seen, ++stamp);
      else {
        cost = deflateSync(trials[t], {
          level: BRUTE_LEVEL,
          memLevel: 9,
          ...(before.length === 0 ? {} : { dictionary: before }),
        }).length;
      }
      if (cost < best) {
        best = cost;
        type = t;
      }
    }
    raw.set(trials[type], at);
  }
  return raw;
}

// ---------------------------------------------------------------- screening
interface Candidate {
  form: Form;
  choice: FilterChoice;
  raw: Uint8Array;
  zlib: Buffer; // level-6 stream of the raw data
  bytes: number; // zlib bytes + PLTE/tRNS chunk overhead
}

const overheadOf = (form: Form) =>
  (form.plte === null ? 0 : 12 + form.plte.length) + (form.trns === null ? 0 : 12 + form.trns.length);

// Screen every form x filter choice at zlib level 6; return the candidates
// sorted smallest first.
function screenCandidates(rgba: Uint8Array, width: number, height: number): Candidate[] {
  const found: Candidate[] = [];
  let spare: Uint8Array | null = null;
  for (const form of formsOf(rgba)) {
    const size = height * (width * form.bpp + 1);
    const extra = overheadOf(form);
    for (const choice of form.filters) {
      const raw =
        spare !== null && spare.length === size ? spare : new Uint8Array(size);
      spare = null;
      filterSamples(form.samples, width, height, form.bpp, choice, raw);
      const zlib = deflateSync(raw, { level: 6, memLevel: 8 });
      const bytes = zlib.length + extra;
      if (found.length < 2 || bytes < found[found.length - 1].bytes) {
        found.push({ form, choice, raw, zlib, bytes });
        found.sort((a, b) => a.bytes - b.bytes);
        if (found.length > 2) {
          const dropped = found.pop();
          if (dropped) spare = dropped.raw;
        }
      } else {
        spare = raw;
      }
    }
  }
  return found;
}

// ---------------------------------------------------------------- final deflate
// Deflate `data` at level 9 with a sync flush at each split offset (byte
// offsets into the filtered data). A flush lets the match search restart,
// which sometimes beats one long stream.
function deflateSplit(data: Uint8Array, splits: number[]): Promise<Buffer> {
  return new Promise((resolve, reject) => {
    const dz = createDeflate({ level: 9, memLevel: 9 });
    const parts: Buffer[] = [];
    dz.on('data', (c: Buffer) => parts.push(c));
    dz.on('error', reject);
    dz.on('end', () => resolve(Buffer.concat(parts)));
    const points = [...splits, data.length];
    let pos = 0;
    (async () => {
      for (let i = 0; i < points.length; i++) {
        const end = points[i];
        if (end > pos) {
          const ok = dz.write(data.subarray(pos, end));
          if (!ok) await new Promise<void>((r) => dz.once('drain', r));
        }
        pos = end;
        if (i < points.length - 1) {
          await new Promise<void>((res, rej) =>
            dz.flush(constants.Z_SYNC_FLUSH, (err?: Error | null) => (err ? rej(err) : res())),
          );
        }
      }
      dz.end();
    })().catch(reject);
  });
}

// Re-compress a finalist every way we know and keep the smallest stream:
// the screen's own level-6 stream, level 9 plain, level 9 with the filtered
// strategy, and level 9 with a sync flush mid-image, at the quarters, and
// every 90 rows.
async function bestStream(candidate: Candidate, height: number, rowSize: number): Promise<Buffer> {
  let best = candidate.zlib;
  const plain9 = deflateSync(candidate.raw, { level: 9, memLevel: 9 });
  if (plain9.length < best.length) best = plain9;
  const filtered9 = deflateSync(candidate.raw, {
    level: 9,
    memLevel: 9,
    strategy: constants.Z_FILTERED,
  });
  if (filtered9.length < best.length) best = filtered9;
  const splitSets = [
    [Math.floor(height / 2) * rowSize],
    [Math.floor(height / 3) * rowSize, Math.floor((2 * height) / 3) * rowSize],
    [Math.floor(height / 4) * rowSize, Math.floor(height / 2) * rowSize, Math.floor((3 * height) / 4) * rowSize],
    Array.from({ length: Math.floor((height - 1) / 90) }, (_, k) => (k + 1) * 90 * rowSize),
    Array.from({ length: Math.floor((height - 1) / 45) }, (_, k) => (k + 1) * 45 * rowSize),
  ];
  for (const splits of splitSets) {
    const stream = await deflateSplit(candidate.raw, splits);
    if (stream.length < best.length) best = stream;
  }
  return best;
}

// ---------------------------------------------------------------- encode one
async function encodeImage(rgba: Uint8Array, width: number, height: number): Promise<Buffer> {
  const finalists = screenCandidates(rgba, width, height);
  let bestPng: Buffer | null = null;
  let bestBytes = Infinity;
  for (const candidate of finalists) {
    const rowSize = width * candidate.form.bpp + 1;
    const stream = await bestStream(candidate, height, rowSize);
    const chunks: Array<[string, Uint8Array]> = [['IHDR', ihdrBytes(width, height, candidate.form.colourType)]];
    if (candidate.form.plte !== null) chunks.push(['PLTE', candidate.form.plte]);
    if (candidate.form.trns !== null) chunks.push(['tRNS', candidate.form.trns]);
    chunks.push(['IDAT', stream]);
    chunks.push(['IEND', new Uint8Array(0)]);
    const png = assemblePng(chunks);
    if (png.length < bestBytes) {
      bestBytes = png.length;
      bestPng = png;
    }
  }
  if (bestPng === null) throw new Error('no candidate produced a PNG');
  return bestPng;
}

// ---------------------------------------------------------------- main
async function main(): Promise<void> {
  const inputDir = process.env.MAKEFUN_INPUT_DIR;
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR;
  if (!inputDir || !outputDir) throw new Error('MAKEFUN_INPUT_DIR and MAKEFUN_OUTPUT_DIR are required');
  for (const id of IDS) {
    const file = readFileSync(join(inputDir, id, 'image.png'));
    const { width, height, rgba } = decodePng(file);
    const png = await encodeImage(rgba, width, height);
    const outDir = join(outputDir, id);
    mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, 'image.png'), png);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

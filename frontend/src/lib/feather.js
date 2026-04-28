import { tableFromIPC } from "apache-arrow";

/** Decode an Arrow IPC buffer into `{column: TypedArray}`. */
export function parseIPC(buffer) {
  const table = tableFromIPC(new Uint8Array(buffer));
  const cols = {};
  for (const f of table.schema.fields) cols[f.name] = table.getChild(f.name).toArray();
  return cols;
}

export const loadFeather = async (url) =>
  parseIPC(await (await fetch(url)).arrayBuffer());

export const loadContextBin = async (url) =>
  new Uint16Array(await (await fetch(url)).arrayBuffer());

const Q = 1 / 32767;

/**
 * Dequantize a manifold composite. xyz is already centred + unit-ball scaled
 * by the renderer; we just float-cast it. Hover-context (uint16 codes into the
 * per-composite vocab) lives in a sister buffer `contextCodes`, with stride =
 * `meta.context_stride` tokens per sample (centre at `stride >> 1`).
 */
export function dequantize(feather, contextCodes, meta) {
  const n = feather.x.length;
  const xyz = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    xyz[3 * i]     = feather.x[i] * Q;
    xyz[3 * i + 1] = feather.y[i] * Q;
    xyz[3 * i + 2] = feather.z[i] * Q;
  }
  return {
    n,
    xyz,
    intensity: feather.intensity,
    contextCodes,
    contextStride: meta.context_stride,
    vocab: meta.vocab,
    origin: meta.origin,
  };
}

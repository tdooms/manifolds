import { tableFromIPC, Type } from "apache-arrow";

/**
 * Decode an Arrow IPC buffer into `{column: TypedArray}`. FixedSizeList columns
 * (e.g. per-row hover context) collapse to the underlying flat TypedArray —
 * Arrow stores them contiguously, so we get the whole buffer for free.
 */
export function parseIPC(buffer) {
  const table = tableFromIPC(new Uint8Array(buffer));
  const cols = {};
  for (const f of table.schema.fields) {
    const data = table.getChild(f.name).data[0];
    cols[f.name] = f.type.typeId === Type.FixedSizeList
      ? data.children[0].values
      : table.getChild(f.name).toArray();
  }
  return cols;
}

export const loadFeather = async (url) =>
  parseIPC(await (await fetch(url)).arrayBuffer());

const Q = 1 / 32767;

/**
 * Dequantize a manifold composite. xyz is already centred + unit-ball scaled
 * by the renderer; we just float-cast it. Hover context lives in `feather.context`
 * (flat Uint16 codes into `meta.vocab`) with `meta.context_stride` per sample.
 */
export function dequantize(feather, meta) {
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
    contextCodes: feather.context,
    contextStride: meta.context_stride,
    vocab: meta.vocab,
    origin: meta.origin,
  };
}

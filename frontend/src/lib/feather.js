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
 * Dequantize a manifold composite. Per-composite metadata (`origin`,
 * `intensity_min/max`) supplies the inverse transform; the global `vocab`
 * (token strings indexed by id) and the feather's `context` column drive
 * the hover tooltip.
 */
export function dequantize(feather, meta, vocab) {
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
    contextStride: feather.context.length / n,
    vocab,
    origin: meta.origin,
  };
}

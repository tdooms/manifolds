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

const INT16_SCALE = 1 / 32767;                                              // dequantize int16 [-32767, 32767] → [-1, 1]

/**
 * Dequantize a manifold composite. xyz coords come from the int16 `x/y/z`
 * columns, signed firing strength from int8 `h` ∈ [-127, 127] which we
 * normalize to [-1, 1] for the diverging colormap. Real signed h is
 * `signed[i] * meta.h_scale` if needed.
 */
export function dequantize(feather, meta, vocab) {
  const n = feather.x.length;
  const xyz = new Float32Array(n * 3);
  for (let i = 0; i < n; i++) {
    xyz[3 * i]     = feather.x[i] * INT16_SCALE;
    xyz[3 * i + 1] = feather.y[i] * INT16_SCALE;
    xyz[3 * i + 2] = feather.z[i] * INT16_SCALE;
  }
  // h is Int8Array; signed normalized [-1, 1].
  const signed = new Float32Array(n);
  for (let i = 0; i < n; i++) signed[i] = feather.h[i] / 127;
  return {
    n,
    xyz,
    signed,
    contextCodes: feather.context,
    contextStride: feather.context.length / n,
    vocab,
    origin: meta.origin,
    hScale: meta.h_scale,
  };
}

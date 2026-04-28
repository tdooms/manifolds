import { tableFromIPC } from "apache-arrow";

/** Decode an Arrow IPC buffer into `{column: TypedArray}`. */
export function parseIPC(buffer) {
  const table = tableFromIPC(new Uint8Array(buffer));
  const cols = {};
  for (const f of table.schema.fields) cols[f.name] = table.getChild(f.name).toArray();
  return cols;
}

export async function loadFeather(url) {
  return parseIPC(await (await fetch(url)).arrayBuffer());
}

const Q = 1 / 32767;

/**
 * Dequantize a manifold composite. Coords arrive already centred + unit-ball
 * scaled from the renderer; we just float-cast them. Tokens stay as codes +
 * vocab — the dashboard only needs them on hover, not in bulk.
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
    codes: feather.token,
    vocab: meta.vocab,
    origin: meta.origin,
  };
}

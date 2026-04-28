// End-to-end data-contract test: validates that rendered manifold artifacts
// load via the same JS apache-arrow runtime the dashboard uses, and that every
// field the components read is present and of the expected type.
//
//     node frontend/test/test_feather.mjs
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { strict as assert } from "node:assert";
import { parseIPC, dequantize } from "../src/lib/feather.js";

const BASE = "qwen3.5-0.8b";
const NAME = "mixed-v2-l18-x16-b8-h3e-1";
const ROOT = `/home/thomas/bae/artifacts/manifolds/${BASE}/${NAME}`;

const loadFeather = (path) => {
  const buf = readFileSync(path);
  return parseIPC(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};
const loadJson = (path) => JSON.parse(readFileSync(path, "utf8"));

const index = loadJson(join(ROOT, "index.json"));
for (const k of ["ids", "density", "eff_rank", "nnz", "umap_xy", "pca_xy"]) {
  assert.ok(index[k] != null, `index.${k} missing`);
}
console.log(`index.json OK: ${index.ids.length} composites`);

const vocab = loadJson(join(ROOT, "vocab.json"));
assert.ok(typeof vocab === "object" && Object.keys(vocab).length > 0, "vocab.json empty");
console.log(`vocab.json OK: ${Object.keys(vocab).length} tokens`);

let checked = 0;
let maxCodeSeen = 0;
for (const id of index.ids) {
  const padded = String(id).padStart(5, "0");
  const feather = loadFeather(join(ROOT, `composite_${padded}.feather`));
  const meta = loadJson(join(ROOT, `composite_${padded}.json`));

  for (const k of ["x", "y", "z", "intensity", "context"]) {
    assert.ok(feather[k]?.length > 0, `${padded}: missing column ${k}`);
  }
  assert.ok(feather.x instanceof Int16Array, `${padded}: x is not Int16Array`);
  assert.ok(feather.intensity instanceof Uint8Array, `${padded}: intensity is not Uint8Array`);
  assert.ok(feather.context instanceof Uint32Array, `${padded}: context is not Uint32Array`);

  for (const k of ["composite_id", "eigvals_top", "histogram", "origin",
                   "intensity_min", "intensity_max", "neighbours_top20"]) {
    assert.ok(meta[k] != null, `${padded}: missing meta.${k}`);
  }
  assert.equal(meta.composite_id, id, `${padded}: id mismatch`);
  assert.equal(meta.origin.length, 3, `${padded}: origin shape`);
  assert.equal(feather.context.length % feather.x.length, 0,
    `${padded}: context length not multiple of n`);
  assert.ok(meta.neighbours_top20.length === 20, `${padded}: neighbours length`);

  const points = dequantize(feather, meta, vocab);
  assert.equal(points.xyz.length, feather.x.length * 3);
  assert.equal(points.contextCodes.length, feather.x.length * points.contextStride);

  // Every sampled context token id must be in the global vocab.
  for (let i = 0; i < points.contextCodes.length; i++) {
    const code = points.contextCodes[i];
    if (code > maxCodeSeen) maxCodeSeen = code;
    assert.ok(vocab[code] !== undefined, `${padded}: token id ${code} missing from vocab`);
  }

  checked++;
}
console.log(`all ${checked} composites OK — global-vocab data contract holds (max id ${maxCodeSeen})`);

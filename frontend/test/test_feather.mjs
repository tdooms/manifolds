// End-to-end data-contract test: validates that rendered manifold artifacts
// load via the same JS apache-arrow runtime the dashboard uses, and that every
// field the components read is present and of the expected type.
//
//     node frontend/test/test_feather.mjs
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { strict as assert } from "node:assert";
import { parseIPC, dequantize } from "../src/lib/feather.js";
import { BASE, NAME } from "../src/lib/data.js";

const ROOT = `/home/thomas/bae/artifacts/manifolds/${BASE}/${NAME}`;

const loadFeather = (path) => {
  const buf = readFileSync(path);                                       // node Buffer slice over a possibly-larger ArrayBuffer
  return parseIPC(buf.buffer.slice(buf.byteOffset, buf.byteOffset + buf.byteLength));
};
const loadJson = (path) => JSON.parse(readFileSync(path, "utf8"));

const index = loadJson(join(ROOT, "index.json"));
for (const k of ["ranked", "random", "scores", "top_eigvals", "nnz"]) {
  assert.ok(index[k] != null, `index.${k} missing`);
}
console.log(`index.json OK: ${index.ranked.length} ranked + ${index.random.length} random`);

const sim = loadJson(join(ROOT, "similarity.json"));
assert.ok(Array.isArray(sim.ids) && Array.isArray(sim.matrix), "similarity.json shape");
assert.equal(sim.matrix.length, sim.ids.length);
console.log(`similarity.json OK: ${sim.ids.length}×${sim.ids.length} matrix`);

let checked = 0;
for (const id of [...new Set([...index.ranked, ...index.random])]) {
  const padded = String(id).padStart(5, "0");
  const feather = loadFeather(join(ROOT, `composite_${padded}.feather`));
  const meta = loadJson(join(ROOT, `composite_${padded}.json`));

  for (const k of ["x", "y", "z", "intensity", "context"]) {
    assert.ok(feather[k]?.length > 0, `${padded}: missing column ${k}`);
  }
  assert.ok(feather.x instanceof Int16Array, `${padded}: x is not Int16Array`);
  assert.ok(feather.intensity instanceof Uint8Array, `${padded}: intensity is not Uint8Array`);
  assert.ok(feather.context instanceof Uint16Array, `${padded}: context is not Uint16Array`);

  for (const k of ["composite_id", "eigvals", "histogram", "vocab", "context_stride",
                   "origin", "intensity_min", "intensity_max", "top"]) {
    assert.ok(meta[k] != null, `${padded}: missing meta.${k}`);
  }
  assert.equal(meta.composite_id, id, `${padded}: id mismatch`);
  assert.equal(meta.origin.length, 3, `${padded}: origin shape`);
  assert.equal(feather.context.length, feather.x.length * meta.context_stride,
    `${padded}: context buffer length mismatch`);

  // Round-trip via dequantize (the same path the dashboard takes).
  const points = dequantize(feather, meta);
  assert.equal(points.xyz.length, feather.x.length * 3);
  assert.equal(points.contextCodes.length, feather.x.length * points.contextStride);
  const maxCode = points.contextCodes.reduce((m, v) => (v > m ? v : m), 0);
  assert.ok(maxCode < points.vocab.length, `${padded}: code ${maxCode} oob vs vocab ${points.vocab.length}`);

  checked++;
}
console.log(`all ${checked} composites OK — single-feather data contract holds`);

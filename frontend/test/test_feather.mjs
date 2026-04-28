// End-to-end data-contract test: validates that the rendered manifold artifacts
// load via the same JS apache-arrow runtime the dashboard uses, and that every
// field App.svelte / Plot3D.svelte read is present and of the expected type.
//
//     node frontend/test/test_feather.mjs
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { strict as assert } from "node:assert";
import { parseIPC } from "../src/lib/feather.js";

const ROOT = "/home/thomas/bae/artifacts/manifolds/qwen3.5-0.8b/mixed-v2-l18-x16-b8-h30-nocenter";

const loadFeather = (path) => parseIPC(readFileSync(path).buffer);
const loadJson = (path) => JSON.parse(readFileSync(path, "utf8"));

const index = loadJson(join(ROOT, "index.json"));
assert.ok(Array.isArray(index.ranked) && index.ranked.length > 0, "index.ranked");
assert.ok(Array.isArray(index.random) && index.random.length > 0, "index.random");
assert.ok(typeof index.scores === "object", "index.scores");
console.log(`index.json OK: ${index.ranked.length} ranked, ${index.random.length} random`);

let checked = 0;
for (const id of [...index.ranked, ...index.random]) {
  const padded = String(id).padStart(5, "0");
  const points = loadFeather(join(ROOT, `composite_${padded}.feather`));
  const meta = loadJson(join(ROOT, `composite_${padded}.json`));

  for (const k of ["x", "y", "z", "intensity", "token"]) {
    assert.ok(points[k]?.length > 0, `${padded}: missing column ${k}`);
  }
  assert.equal(typeof points.x[0], "number", `${padded}: x not numeric`);
  assert.equal(typeof points.token[0], "string", `${padded}: token not string`);

  for (const k of ["composite_id", "eigvals"]) {
    assert.ok(meta[k] != null, `${padded}: missing meta.${k}`);
  }
  assert.equal(meta.composite_id, id, `${padded}: id mismatch`);
  checked++;
}
console.log(`all ${checked} composites OK — data contract holds`);

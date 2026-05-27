import { describe, it } from "vitest";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import * as S from "../src/lib/schemas/atlas";

/**
 * Contract test for the dashboard's static dataset (the "atlas"). Validates
 * every JSON sidecar of the active atlas against its frontend-owned Zod
 * schema. A Python writer drifting on a JSON shape fails red here.
 *
 * Arrow tabular files are NOT validated here: they self-describe via Arrow's
 * own schema, and the route loaders' typed field accesses are the implicit
 * column contract — drift surfaces as a ``TypeError`` exercised by Playwright.
 *
 * Self-skips if no active atlas exists locally (fresh clone).
 */
const __dirname = dirname(fileURLToPath(import.meta.url));
const REPO = join(__dirname, "..", "..");
const manifest = JSON.parse(readFileSync(join(__dirname, "..", "src", "lib", "manifest.json"), "utf-8"));
const ATLAS = join(REPO, "artifacts", "manifolds", manifest.base, manifest.name);

const readJSON = (name: string) => JSON.parse(readFileSync(join(ATLAS, name), "utf-8"));
const haveAtlas = existsSync(join(ATLAS, "index.feather"));

describe.skipIf(!haveAtlas)("active atlas matches frontend schemas", () => {
  it("index.json validates",     () => { S.IndexMeta.parse(readJSON("index.json")); });
  it("vocab.json validates",     () => { S.Vocab.parse(readJSON("vocab.json")); });
  it("curated.json validates",   () => { S.CuratedLabels.parse(readJSON("curated.json")); });
  it("clusters.json validates",  () => { S.ClusteredIds.parse(readJSON("clusters.json")); });

  // Per-latent files: sample 10 across the alive id space (full walk would be
  // ~5k feather reads). Producer is uniform; a sample is enough to catch drift.
  const latentFiles = readdirSync(ATLAS).filter((f) => /^latent_\d{5}\.feather$/.test(f));
  const sample = latentFiles
    .map((_, i) => latentFiles[Math.floor(i * latentFiles.length / 10)])
    .filter((_, i) => i < 10);

  it("per-latent JSONs validate", () => {
    for (const f of sample) S.LatentMeta.parse(readJSON(f.replace(".feather", ".json")));
  });

  it("per-latent cluster JSONs validate", () => {
    const clustered: number[] = readJSON("clusters.json");
    for (const id of clustered.slice(0, 5)) {
      S.LatentClusters.parse(readJSON(`latent_${String(id).padStart(5, "0")}.cluster.json`));
    }
  });
});

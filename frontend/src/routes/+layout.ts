import { dataUrl } from "$lib/data.js";
import { parseIPC } from "$lib/feather.js";

// SPA mode: data fetched in the browser. Index + global vocab loaded once on
// boot; per-composite data is fetched in `composite/[id]/+page.ts`.
export const ssr = false;
export const prerender = true;

export const load = async ({ fetch }) => {
  const [meta, idxBuf, vocab, curated] = await Promise.all([
    fetch(dataUrl("index.json")).then((r) => r.json()),
    fetch(dataUrl("index.feather")).then((r) => r.arrayBuffer()),
    fetch(dataUrl("vocab.json")).then((r) => r.json()),
    fetch(dataUrl("curated.json")).then((r) => r.ok ? r.json() : null),
  ]);

  // Reshape the columnar feather into the dict-of-dicts shape the rest of the
  // app consumes (`index.density[id]` etc.). The wire is small (~116 KB at 8K
  // composites); the dicts live only in memory. Field names mirror the producer
  // (`src/cli/dashboard.py:index.feather` schema).
  const cols = parseIPC(idxBuf);
  // Arrow JS surfaces Int64 as BigInt; coerce to Number so downstream
  // arithmetic (e.g. `Math.min(...support)`) doesn't throw on bigint values.
  const num = (v) => typeof v === "bigint" ? Number(v) : v;
  const ids = Array.from(cols.id, num);
  const dict = (col) => Object.fromEntries(ids.map((id, i) => [id, num(col[i])]));
  const index = {
    model_name: meta.model_name,
    autoencoder: meta.autoencoder,
    ids,
    density:      dict(cols.density),
    eff_rank:   dict(cols.eff_rank),
    importance: dict(cols.importance),
    support:        dict(cols.support),
    umap_xy:    Object.fromEntries(ids.map((id, i) => [id, [cols.umap_x[i], cols.umap_y[i]]])),
  };
  return { index, vocab, curated };
};

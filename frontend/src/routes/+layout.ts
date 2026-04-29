import { dataUrl } from "$lib/data.js";

// SPA mode: data fetched in the browser. Index + global vocab loaded once on
// boot; per-composite data is fetched in `composite/[id]/+page.ts`.
export const ssr = false;
export const prerender = true;

export const load = async ({ fetch }) => {
  const [index, vocab, curated] = await Promise.all([
    fetch(dataUrl("index.json")).then((r) => r.json()),
    fetch(dataUrl("vocab.json")).then((r) => r.json()),
    fetch(dataUrl("curated.json")).then((r) => r.ok ? r.json() : null),
  ]);
  return { index, vocab, curated };
};

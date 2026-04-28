import { dataUrl } from "$lib/data.js";

// SPA mode: data fetched in the browser. Index + global vocab loaded once on
// boot; per-composite data is fetched in `composite/[id]/+page.ts`.
export const ssr = false;
export const prerender = true;

export const load = async ({ fetch }) => {
  const [index, vocab] = await Promise.all([
    fetch(dataUrl("index.json")).then((r) => r.json()),
    fetch(dataUrl("vocab.json")).then((r) => r.json()),
  ]);
  return { index, vocab };
};

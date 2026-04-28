import { dataUrl, padId } from "$lib/data.js";

// Dynamic route — served via the SPA fallback shell, no prerender.
export const prerender = false;

export const load = async ({ params, fetch }) => {
  const id = padId(parseInt(params.id, 10));
  const meta = await fetch(dataUrl(`composite_${id}.json`)).then((r) => r.json());
  return { id, meta };
};

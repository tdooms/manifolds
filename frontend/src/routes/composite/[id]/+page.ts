import { dataUrl, padId } from "$lib/data.js";
import { parseIPC, dequantize } from "$lib/feather.js";

// Dynamic route — served via the SPA fallback shell, no prerender.
export const prerender = false;

export const load = async ({ params, fetch, parent }) => {
  const id = padId(parseInt(params.id, 10));
  const { vocab } = await parent();
  const [meta, feather] = await Promise.all([
    fetch(dataUrl(`composite_${id}.json`)).then((r) => r.json()),
    fetch(dataUrl(`composite_${id}.feather`))
      .then((r) => r.arrayBuffer())
      .then((b) => parseIPC(b)),
  ]);
  return { id, meta, points: dequantize(feather, meta, vocab) };
};

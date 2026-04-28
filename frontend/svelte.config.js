import adapter from "@sveltejs/adapter-static";
import { vitePreprocess } from "@sveltejs/vite-plugin-svelte";

// Set BASE_PATH=/repo-name when deploying under a GitHub Pages project page;
// default '' works for `vite dev` and user/org pages. SvelteKit requires
// `base` to start with '/' and not end with one — strip a trailing '/'.
const raw = process.env.BASE_PATH ?? "";
const base = raw.endsWith("/") ? raw.slice(0, -1) : raw;

export default {
  preprocess: vitePreprocess(),
  kit: {
    // SPA mode: a single fallback HTML serves any unprerendered route. The
    // overview prerenders; /composite/[id] hydrates client-side.
    adapter: adapter({ pages: "dist", assets: "dist", fallback: "index.html", strict: false }),
    paths: { base },
  },
};

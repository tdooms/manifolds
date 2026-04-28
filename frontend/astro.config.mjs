import { defineConfig } from "astro/config";
import svelte from "@astrojs/svelte";
import tailwindcss from "@tailwindcss/vite";

// Set BASE_PATH=/repo-name when deploying under a GitHub Pages project page.
// Default ('/') works for user/org pages and for `astro dev`.
const base = process.env.BASE_PATH ?? "/";

export default defineConfig({
  output: "static",
  base,
  trailingSlash: "ignore",
  integrations: [svelte()],
  vite: {
    plugins: [tailwindcss()],
    server: { fs: { allow: [".."] } },
  },
});

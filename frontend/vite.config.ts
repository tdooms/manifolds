import { sveltekit } from "@sveltejs/kit/vite";
import tailwindcss from "@tailwindcss/vite";
import { defineConfig } from "vite";

export default defineConfig({
  plugins: [sveltekit(), tailwindcss()],
  // ``static/data`` symlinks to ~16K composite feathers — chokidar tries to inotify-watch
  // every one and crashes WSL2. The dump is a frozen artifact, never changes mid-dev, so
  // exclude it from the watcher.
  server: {
    host: "0.0.0.0", port: 5173,
    fs: { allow: [".."] },
    watch: { ignored: ["**/static/data/**", "**/artifacts/**"] },
  },
});

# bae frontend

Static dashboard for browsing trained bilinear autoencoders. SvelteKit + Vite, exported via `@sveltejs/adapter-static`. Reads composite metadata from feather/JSON artifacts produced by `uv run dashboard` (see top-level README).

## Develop

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
```

## Build

```bash
npm run build        # static site to frontend/dist/
npm run preview      # serve the build locally
```

## Layout

- `src/routes/` — pages: overview (`/`), per-composite (`/composite/[id]`).
- `src/lib/components/` — Svelte components for the manifold scene, sidebar, info bar, and token views.
- `src/lib/data.ts`, `src/lib/arrow.ts`, `src/lib/manifold.ts` — artifact loaders + dequantization.
- `src/lib/manifest.json` — chosen production AE id; rebuild via `uv run dashboard <weights> --repoint`.

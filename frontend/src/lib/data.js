import { base } from "$app/paths";

/**
 * Active model + autoencoder. The data lives at `${VITE_DATA_URL}` if set
 * (e.g. R2/S3 bucket URL for prod), otherwise at `${base}/data/<BASE>/<NAME>/`
 * (the dev-time symlink under `static/`).
 */
export const BASE = "qwen3.5-0.8b";
export const NAME = "mixed-decorr-v2-l18-x16-h3e-1-final";

const root = import.meta.env.VITE_DATA_URL ?? `${base}/data/${BASE}/${NAME}`;

export const dataUrl = (path) => `${root}/${path}`;

export const padId = (id) => String(id).padStart(5, "0");

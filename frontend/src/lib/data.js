import { base } from "$app/paths";

/**
 * Active model + autoencoder. Data lives under `${VITE_DATA_URL}/<BASE>/<NAME>/`
 * for prod (e.g. R2 bucket root) or `${base}/data/<BASE>/<NAME>/` for dev
 * (the symlink in `static/`). BASE/NAME are always appended.
 */
export const BASE = "qwen3.5-0.8b";
export const NAME = "production/mixed-v2-l18-x16-b8-h3e-1";

// On-disk paths nest production checkpoints under `production/`; the chrome label drops it.
export const NAME_DISPLAY = NAME.replace(/^production\//, "");

const root = `${import.meta.env.VITE_DATA_URL ?? `${base}/data`}/${BASE}/${NAME}`;

export const dataUrl = (path) => `${root}/${path}`;

export const padId = (id) => String(id).padStart(5, "0");

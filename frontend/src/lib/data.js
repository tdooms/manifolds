/**
 * Active model + autoencoder. The frontend reads `${BASE_URL}data/<BASE>/<NAME>/...`;
 * `dataUrl` is the only call site that knows about Astro's base path.
 */
export const BASE = "qwen3.5-0.8b";
export const NAME = "mixed-v2-l18-x16-b8-h0p3-nocenter-sharp";

export const dataUrl = (path) => `${import.meta.env.BASE_URL}data/${BASE}/${NAME}/${path}`;

export const padId = (id) => String(id).padStart(5, "0");

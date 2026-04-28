/**
 * Build-time JSON loaders. Pages call these from their frontmatter (server-side),
 * so node:fs is fine. Don't import this from a Svelte component.
 */
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { BASE, NAME } from "./data.js";

export const FS_ROOT = fileURLToPath(new URL(`../../public/data/${BASE}/${NAME}`, import.meta.url));

export const readJson = (path) => JSON.parse(readFileSync(`${FS_ROOT}/${path}`, "utf8"));

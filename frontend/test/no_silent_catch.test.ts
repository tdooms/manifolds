import { describe, expect, it } from "vitest";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join } from "node:path";

/**
 * Regression: silent ``.catch()`` on fetches in route loaders is forbidden.
 *
 * The atlas's filesystem contract is the truth (see ``src/bae/analysis/atlas.py``);
 * if a file is optional, the caller gates the fetch on the index that says it
 * exists, never on a try/catch that swallows 404s. UI-level absence handling
 * (``label ?? \`latent NNNNN\``) is a different concern and is allowed.
 *
 * If you genuinely need to add a ``.catch`` here, the right move is almost
 * always to make the data shape honest instead. If you really must, add a
 * narrow allow-list entry below explaining why.
 */
const ROUTES_DIR = join(__dirname, "..", "src", "routes");
const EXTS = new Set([".ts", ".svelte"]);
const ALLOW: Array<{ file: string; reason: string }> = [];                  // intentionally empty

const walk = (dir: string): string[] => {
  const out: string[] = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) out.push(...walk(full));
    else if ([...EXTS].some((e) => entry.endsWith(e))) out.push(full);
  }
  return out;
};

describe("no silent .catch() in route loaders", () => {
  it("matches no .catch( in src/routes/**/*.{ts,svelte}", () => {
    const offenders: string[] = [];
    for (const file of walk(ROUTES_DIR)) {
      const allowed = ALLOW.find((a) => file.endsWith(a.file));
      if (allowed) continue;
      const lines = readFileSync(file, "utf-8").split("\n");
      lines.forEach((line, i) => {
        if (/\.catch\s*\(/.test(line) && !line.trim().startsWith("//")) {
          offenders.push(`${file}:${i + 1}  ${line.trim()}`);
        }
      });
    }
    expect(offenders, `\n${offenders.join("\n")}\n`).toEqual([]);
  });
});

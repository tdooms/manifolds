import { tableFromIPC } from "apache-arrow";

export function parseIPC(buffer) {
  const table = tableFromIPC(new Uint8Array(buffer));
  const cols = {};
  for (const f of table.schema.fields) cols[f.name] = table.getChild(f.name).toArray();
  return cols;
}

export async function loadFeather(url) {
  return parseIPC(await (await fetch(url)).arrayBuffer());
}

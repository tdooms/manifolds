import { describe, expect, it } from "vitest";
import { tableFromArrays, tableToIPC } from "apache-arrow";
import { parseIPC } from "../src/lib/arrow";

describe("parseIPC", () => {
  it("round-trips scalar columns to typed arrays", () => {
    const table = tableFromArrays({
      density: Float32Array.from([0.1, 0.2, 0.3]),
      support: Int32Array.from([5, 10, 15]),
    });
    const ipc = tableToIPC(table, "stream");
    const buffer = ipc.buffer.slice(ipc.byteOffset, ipc.byteOffset + ipc.byteLength) as ArrayBuffer;
    const cols = parseIPC<{ density: Float32Array; support: Int32Array }>(buffer);
    expect(Array.from(cols.density)).toEqual([
      expect.closeTo(0.1, 5), expect.closeTo(0.2, 5), expect.closeTo(0.3, 5),
    ]);
    expect(Array.from(cols.support)).toEqual([5, 10, 15]);
  });
});

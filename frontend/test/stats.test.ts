import { describe, expect, it } from "vitest";
import { compositeStats, captured, topSpectrum } from "../src/lib/stats";
import type { Composite } from "../src/lib/types";

const composite: Composite = {
  id: 711,
  density: 0.0734,
  rank: 1.4523,
  importance: 0.001,                                                         // sum=1 across population
  support: 23,
  umap: [0.5, -0.5],
};

describe("compositeStats", () => {
  it("formats density to three decimals, rank to two, support raw", () => {
    const s = compositeStats(composite, 1000);
    expect(s.density).toBe("0.073");
    expect(s.rank).toBe("1.45");
    expect(s.support).toBe(23);
  });

  it("normalises importance so the population mean is 1×", () => {
    // 0.001 * 1000 composites = 1.0 → "1.0×"
    expect(compositeStats(composite, 1000).importance).toBe("1.0×");
    // 0.005 * 1000 = 5.0 → "5.0×"
    expect(compositeStats({ ...composite, importance: 0.005 }, 1000).importance).toBe("5.0×");
  });
});

describe("captured", () => {
  it("returns the top-3 |λ| share as an integer percent", () => {
    expect(captured([1, 0.5, 0.3, 0.2])).toBe("90%");                        // (1 + 0.5 + 0.3) / 2.0
  });
  it("ignores eigenvalue sign", () => {
    expect(captured([1, -0.5, 0.3, -0.2])).toBe("90%");
  });
  it("returns 100% when only three eigenvalues are non-zero", () => {
    expect(captured([1, 0.5, 0.3])).toBe("100%");
  });
});

describe("topSpectrum", () => {
  it("returns top-n by |λ|, normalised (max |bar| = 1), signed-ascending", () => {
    const r = topSpectrum([0.05, -2, 0.1, 1.5, -0.3], 4, 3);
    expect(r.values).toEqual([-1, -0.15, 0.05, 0.75]);                       // /2, top-4 signed-asc
  });
  it("labels the top-k bars X/Y/Z in original-spectrum order", () => {
    // |λ| order:  -2 (idx 1), 1.5 (idx 3), -0.3 (idx 4), 0.1 (idx 2), 0.05 (idx 0)
    // top-3 axes = indices [1, 3, 4] → X, Y, Z
    const r = topSpectrum([0.05, -2, 0.1, 1.5, -0.3], 4, 3);
    // Bars in signed-asc order: [-2 (idx 1), -0.3 (idx 4), 0.1 (idx 2), 1.5 (idx 3)]
    expect(r.labels).toEqual(["X", "Z", null, "Y"]);
  });
  it("emits null labels when n exceeds the spectrum length", () => {
    const r = topSpectrum([1, 2, 3], 32, 3);
    expect(r.values).toEqual([1 / 3, 2 / 3, 1]);                             // normalised by max=3
    expect(r.labels).toEqual(["Z", "Y", "X"]);                               // top-3: 3,2,1 → idx 2,1,0
  });
});

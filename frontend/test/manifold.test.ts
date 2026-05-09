import { describe, expect, it } from "vitest";
import { dequantize } from "../src/lib/manifold";
import type { Meta } from "../src/lib/types";

// One synthetic point at unit-ball corner + one at origin. Wire format is
// int16 for xyz (rescale 1/32767), int8 for h (rescale 1/127).
const feather = {
  x:       new Int16Array([32767, 0]),
  y:       new Int16Array([0, 0]),
  z:       new Int16Array([-32767, 0]),
  h:       new Int8Array([127, -64]),
  context: new Int32Array([1, 2, 3, 4, 5, 6]),                               // 2 points × 3 tokens
};

const meta: Meta = {
  latent_id: 0,
  eigvals: [-2.0, -0.1, 0.05, 0.3, 1.5],                                     // top-3 by |λ|: 2.0, 1.5, 0.3
  origin: [0, 0, 0],
  histogram: { counts: [], edges: [] },
  neighbours: [],
};

const vocab = { 1: "the", 2: "quick", 3: "brown", 4: "fox", 5: "jumps", 6: "over" };

describe("dequantize", () => {
  it("rescales xyz to unit ball", () => {
    const p = dequantize(feather, meta, vocab);
    expect(p.xyz[0]).toBeCloseTo(1.0, 4);                                    // 32767 / 32767
    expect(p.xyz[1]).toBe(0);
    expect(p.xyz[2]).toBeCloseTo(-1.0, 4);
    expect(p.xyz[3]).toBe(0);                                                // origin point
  });

  it("rescales activation to [-1, 1]", () => {
    const p = dequantize(feather, meta, vocab);
    expect(p.activation[0]).toBeCloseTo(1.0, 4);                             // 127 / 127
    expect(p.activation[1]).toBeCloseTo(-64 / 127, 4);
  });

  it("derives top-3 eigenvalues by |λ| (preserving sign)", () => {
    const p = dequantize(feather, meta, vocab);
    expect(p.eigvals).toEqual([-2.0, 1.5, 0.3]);
  });

  it("computes contextLength from the flat context buffer", () => {
    const p = dequantize(feather, meta, vocab);
    expect(p.contextLength).toBe(3);
    expect(p.context).toBe(feather.context);                                 // pass-through
  });

  it("returns null clusters when no map is provided", () => {
    expect(dequantize(feather, meta, vocab).clusters).toBeNull();
  });

  it("dequantizes cluster centroids to unit ball", () => {
    const map = {
      cluster_per_point: new Int32Array([0, 1]),
      clusters: [
        { id: 0, label: "negation", centroid: [32767, 0, 0] as [number, number, number] },
        { id: 1, label: "questions", centroid: [-16384, 16384, 0] as [number, number, number] },
      ],
    };
    const p = dequantize(feather, meta, vocab, map);
    expect(p.clusters!.assignment).toBe(map.cluster_per_point);
    expect(p.clusters!.centroids[0].xyz[0]).toBeCloseTo(1.0, 4);
    expect(p.clusters!.centroids[1].xyz[0]).toBeCloseTo(-0.5, 3);
    expect(p.clusters!.centroids[1].xyz[1]).toBeCloseTo(0.5, 3);
    expect(p.clusters!.centroids[0].label).toBe("negation");
  });
});

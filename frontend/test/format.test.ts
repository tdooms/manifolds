import { describe, expect, it } from "vitest";
import { adaptive, percent } from "../src/lib/format";

describe("adaptive", () => {
  it("rounds large values to integers", () => {
    expect(adaptive(15)).toBe("15");
    expect(adaptive(1234)).toBe("1234");
  });
  it("uses one decimal in [1, 10)", () => {
    expect(adaptive(1.234)).toBe("1.2");
    expect(adaptive(9.99)).toBe("10.0");
  });
  it("uses two decimals in [0.01, 1)", () => {
    expect(adaptive(0.5)).toBe("0.50");
    expect(adaptive(0.099)).toBe("0.10");
  });
  it("falls through to exponential below 0.01", () => {
    expect(adaptive(0.005)).toBe("5.0e-3");
    expect(adaptive(0.000123)).toBe("1.2e-4");
  });
  it("preserves sign", () => {
    expect(adaptive(-15)).toBe("-15");
    expect(adaptive(-0.5)).toBe("-0.50");
  });
});

describe("percent", () => {
  it("two decimals below 1%", () => {
    expect(percent(0.0042)).toBe("0.42%");
  });
  it("one decimal in [1%, 100%)", () => {
    expect(percent(0.05)).toBe("5.0%");
    expect(percent(0.999)).toBe("99.9%");
  });
  it("integer at or above 100%", () => {
    expect(percent(2)).toBe("200%");
    expect(percent(1)).toBe("100%");
  });
});

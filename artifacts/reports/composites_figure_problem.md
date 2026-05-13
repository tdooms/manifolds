# Figure 1 problem statement — compositional decomposition of 2D AE-composite features

I'm writing a paper on bilinear autoencoders (BAEs) and I'm stuck on Figure 1.
Below is what I want, what's hard about it, and what's been tried.

## What a single BAE composite is, mathematically

A single bilinear-AE composite is a polynomial of degree ≤ 2 in the input `x`:

```
h_k(x) = xᵀ B_k x        (+ optional bias / linear term)
```

with `B_k` symmetric. So *one composite* is one quadratic form (with possibly a
linear and a constant term — still degree ≤ 2). When the AE combines features,
the natural operator is addition: the reconstruction sums weighted composite
contributions. Sum of quadratics is a quadratic.

## What the figure should show

A 3-row, 5-column figure. Each row is laid out as

```
[ result ]   =   [ component₁ ]   +   [ component₂ ]
```

with explicit `=` and `+` symbols between heatmap panels, the **result on the
left**, components on the right. Every panel (both the result and each
component) is a polynomial of degree ≤ 2 in (x, y) — so each is itself a single
AE-composite-representable feature.

Visualisation: 2D energy heatmap per panel, smooth HSLuv diverging palette
(cool hue 250, warm hue 15, saturation 75, endpoint lightness 40, light
centre — softer than RdBu), thin dark contour at `f = 0` marking the zero level
set in each panel. Per-row symmetric colour clipping so the three panels in a
row read on the same scale.

The figure is meant to make compositionality explicit: complex 2D features arise
from sums of simple quadratic ingredients.

## Hard constraints

1. **Every panel ≤ degree 2.** No `(quadratic)²`, no `quadratic × quadratic`,
   no cubics, no quartics. Each panel must itself be one AE composite. The
   constructor `(linear) × (linear) = quadratic` is fine because linears aren't
   themselves AE features — that just produces one composite. But once you
   have a quadratic feature, you cannot multiply it or square it without
   leaving the AE-representable space.

2. **Composition operator is `+`.** Plain addition of quadratics, no other
   operations between *features*.

3. **Honest naming.** A result that's a translated ellipse should be labelled
   "shifted circle", not "moon". A *moon* (crescent shape with non-convex
   boundary) is degree ≥ 4 and isn't achievable here — the figure shouldn't
   pretend otherwise.

## The mathematical wall I keep hitting

Sum of two degree-2 polynomials in 2D is itself degree 2. Degree-2 polynomials
in 2D classify completely: their level sets are ellipses, hyperbolas (saddles),
parabolas, or degenerate (pairs of lines, points, empty). So no matter how I
sum two quadratics, the result is one of those.

Concretely, `circle + α·cone` with `circle = x²+y²` and `cone = x² − y²`:

* `α < 1`: anisotropic ellipse (positive-definite).
* `α = 1`: parallel lines (degenerate).
* `α > 1`: saddle (indefinite).

It is never a moon, ever. I asked an AI to figure this out 200 times before I
got that answer; it kept giving me figures with quartic results dressed up as
"moons", or with two quadratics multiplied (which gives degree 4 and is
forbidden by the contract).

## Current best attempt that satisfies the contract

| Row | Result on the LEFT | = | Component₁ | + | Component₂ |
| --- | --- | --- | --- | --- | --- |
| 1 | circle = `x² + y²` | = | `x²` | + | `y²` |
| 2 | shifted circle = `(x²+y²) + 2x` | = | `x² + y²` | + | `2·x` |
| 3 | saddle = `3x² − y²`  *(zero set: 60° cross `y = ±√3·x`)* | = | `x² + y²` | + | `2·(x² − y²)` |

This satisfies the contract but row 2's result is visually unimpressive (just
a slightly translated paraboloid) and the figure as a whole feels static —
every result is an obvious basic quadratic shape.

## What I want help with

**Within** the strict contract (every panel ≤ degree 2; operator is `+`), is
there a *visually compelling* 3-row trio of quadratic features whose
sum-decompositions are interesting and pedagogically clear? I'd love something
where the "result" panels are noticeably non-trivial without violating the
degree constraint.

Alternative I'm willing to consider: maybe the figure should step *outside*
the "every panel is one composite" constraint in a principled way — e.g., make
the result column be a *sum of many* composites (a layer's output) so the
result panel can be higher degree, while keeping each component panel
≤ degree 2. That would honestly capture what the AE actually does with
multiple composites and would let the result be a moon / heart / annulus /
etc.

Or: am I just stuck with the basic quadric vocabulary and should accept that
the figure's job is to teach that vocabulary, not to be visually wow?

## Files in the repo

* `src/figures/composites.py` — current 3×5 implementation.
* `src/figures/_constants.py` — palette, including the `SMOOTH_DIVERGING`
  HSLuv-based diverging colorscale generator.
* `artifacts/figures/{pdf,png}/composites.{pdf,png}` — current rendered output.

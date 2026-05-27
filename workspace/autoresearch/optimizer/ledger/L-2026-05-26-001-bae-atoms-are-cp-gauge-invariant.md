## L-2026-05-26-001: BAE atoms are CP-gauge invariant

**Observed**: The bilinear atom `B_j = (L_j ⊗ R_j + R_j ⊗ L_j) / 2` is
invariant under `L_j → s·L_j, R_j → R_j/s` for any `s ∈ ℝ \ {0}`. The
composition matrix `C_jk` absorbs no residual; the represented form is
unchanged. The forward pass `f = (Lx) ⊙ (Rx)` is *not* gauge-invariant
(it scales as `s · s^{-1} = 1` only after the Hadamard), but `B_j` and
the recon target are.

**Context**: `vision-tensor-algorithms`; the `canonicalize()` routine in
[../../src/bae/analysis/forms.py](../../../src/bae/analysis/forms.py) is the
explicit gauge fix.

**Why it might matter**: any update that doesn't sit in the gauge
quotient is doing wasted motion along the gauge fibre. A geometry-level-3
proposal that projects out the `L_j, R_j` co-scaling direction before
applying its norm-bound is a natural axis-1 move.

**Status**: partial (`cp_gauge_init=true` exploits at init; no
optimiser exploits it per-step)

**Linked attempts**: —

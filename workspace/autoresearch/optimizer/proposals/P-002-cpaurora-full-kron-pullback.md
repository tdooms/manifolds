### P-002: cpaurora — full Kron pullback

```yaml
proposal_id: P-002
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora
ledger_refs: [L-2026-05-26-002, L-2026-05-26-003, L-2026-05-26-004]
framework_position:
  axis_1_level: 2 (per-factor)
  axis_2_norm: spectral
framework_justification: |
  The full Kron sandwich `polar(g · M^{−½}) · M^{−½}` with
  Chebyshev applied to M = (LᵀL) ⊙ (CᵀC). Tests whether the off-
  diagonal coupling buys anything vs P-001. Per L-003, M may go
  singular under the sparsifier — observable as κ(M) → 10⁷ during
  the anneal phase. Predict mse slightly lower than P-001 in the
  pre-anneal phase, then bouncing as κ blows up.
  Density: the M-metric preconditioner shouldn't change the Hoyer
  trajectory directly; the sparsifier anneal is unchanged.
predicted_direction: |
  mse: similar to P-001 early, possibly worse late (κ explosion)
  density: ≈ baseline
  Pareto vs baseline: probably dominated by P-001 if the diag
  ablation is faithful
skeptic_precheck: APPROVE (cites three ledger entries; addresses both signals)
implementation_effort: zero
```

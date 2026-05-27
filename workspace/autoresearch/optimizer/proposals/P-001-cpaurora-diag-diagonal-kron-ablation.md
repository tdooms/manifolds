### P-001: cpaurora_diag — diagonal Kron ablation

```yaml
proposal_id: P-001
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora_diag
ledger_refs: [L-2026-05-26-002, L-2026-05-26-004]
framework_position:
  axis_1_level: 2 (per-factor)
  axis_2_norm: spectral
framework_justification: |
  L-002 caps any Kron preconditioner at ~0.91 cosine vs the true
  Hessian. cpaurora_diag is the cheapest Kron (per-atom scalar
  s_a = ‖C_·a‖·‖R_a‖), no R×R Grams, runs at Aurora speed. Tests
  whether the off-diagonal Khatri-Rao coupling is load-bearing
  vs the diagonal-only approximation. If diag matches full
  cpaurora on mse, the off-diagonal terms aren't doing work.
  Density: per-atom scaling shouldn't disturb Hoyer (no
  per-element state), but the diagonal preconditioner may
  slightly slow the sparsifier mask anneal — predict density
  flat to slightly higher (less sparse) than baseline.
predicted_direction: |
  mse: ≈ baseline (the diagonal captures most of the win if the
       Kron approximation is dominantly diagonal)
  density: slightly higher (less sparse) than baseline
  Pareto vs baseline: non-comparable likely; lex-fallback picks
  whichever has lower mse
skeptic_precheck: APPROVE (cites L-002, L-004; addresses both signals)
implementation_effort: zero
```

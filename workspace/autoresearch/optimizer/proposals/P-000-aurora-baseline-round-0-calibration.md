### P-000: Aurora baseline (round-0 calibration)

```yaml
proposal_id: P-000
ideator_anchor: baseline-anchor (not axis-1 or axis-2)
hydra_overrides:
  optimizer: aurora
ledger_refs: []
framework_position:
  axis_1_level: 1 (per-matrix)
  axis_2_norm: spectral
framework_justification: |
  Not a research proposal — establishes the (mse, density) anchor
  every later proposal is judged against. Run this BEFORE any K=2
  ideator round so Pareto-dominance has a baseline pair to compare
  to. Result feeds into context.md § "Multi-objective metric".
predicted_direction: |
  Anchor. Magnitude prediction: mse ≈ 0.35–0.40 at 512 steps
  (extrapolation from the 1024-step canonical 0.352).
skeptic_precheck: BYPASS (calibration, not subject to the 9 checks)
implementation_effort: zero
```

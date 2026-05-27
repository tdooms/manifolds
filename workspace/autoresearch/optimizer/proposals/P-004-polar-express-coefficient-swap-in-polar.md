### P-004: Polar Express coefficient swap in `polar()`

```yaml
proposal_id: P-004
ideator_anchor: axis-2 (norm)
hydra_overrides:
ledger_refs: []
framework_position:
  axis_1_level: 1 (per-matrix)
  axis_2_norm: polar-express (still spectral LMO; faster polynomial)
framework_justification: |
  Same spectral-norm LMO as Muon; swap the Newton-Schulz
  coefficients in `bae.aurora.polar` for the Polar Express
  schedule (arxiv:2505.16932). Empirically faster convergence per
  iter — fewer iterations to reach the same singular-value spread,
  meaning each step uses less compute or each step is more
  spectrally accurate at fixed compute. No ledger exploit; this
  is a baseline axis-2 probe to calibrate "norm choice" cost in
  the BAE regime independent of the geometry axis.
  Density: same LMO, same expected density trajectory.
predicted_direction: |
  mse: ≈ baseline or marginal improvement; the win is wall-clock,
       not loss
  density: ≈ baseline
implementation_effort: ~15 LOC swap in `bae.aurora.polar`. Vendored
  Polar Express coefficient tables are in the arxiv paper appendix.
skeptic_precheck: REJECT (optimizer-internals probe with no BAE
  symmetry or ledger entry; no coefficient table specified; no code
  path exists)
```

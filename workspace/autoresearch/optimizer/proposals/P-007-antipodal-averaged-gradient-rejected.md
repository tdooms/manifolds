### P-007: Antipodal-averaged gradient (rejected)

```yaml
proposal_id: P-007
ideator_anchor: axis-1 (symmetry diagnostic only)
hydra_overrides:
  optimizer: aurora
ledger_refs: [L-2026-05-27-006]
framework_position:
  axis_1_level: 1 (per-matrix, unchanged; no optimizer change)
  axis_2_norm: spectral (unchanged)
  symmetry_exploit: antipodal input sign
framework_justification: |
  L-006 was corrected: the implemented Composite encoder already
  satisfies encode(x) = encode(-x). Antipodal averaging should
  therefore duplicate the same gradient up to numerical noise.
  This is a diagnostic, not a proposal.
predicted_direction: |
  mse: no change expected
  density: no change expected
implementation_effort: no training run. Optional tiny check:
  compare gradients from x and -x on one batch and assert relative
  difference is numerical noise.
skeptic_precheck: REJECT (false premise; doubled-compute no-op)
```

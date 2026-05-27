### P-005: Per-step soft gauge projection

```yaml
proposal_id: P-005
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: aurora
  gauge_period: 32
ledger_refs: [L-2026-05-26-001, L-2026-05-26-005]
framework_position:
  axis_1_level: 3 (gauge-aware, SOFT)
  axis_2_norm: spectral
framework_justification: |
  L-001 says the BAE atoms are CP-gauge invariant; L-005 says HARD
  gauge fixing fights the sparsifier mask. The exploit is SOFT
  gauge-awareness: call `bae.analysis.forms.canonicalize(ae)`
  every `gauge_period` steps as a projection (not inside the
  update rule). The intermediate steps drift along the gauge
  fibre; the periodic projection re-anchors without forcing the
  representation. Tests whether the soft form captures the
  geometric benefit without the L-005 anti-pattern.
  Density: gauge projection redistributes mass between L, R, C
  but the represented form (and density) is invariant by L-001.
predicted_direction: |
  mse: slight improvement (less wasted optimiser motion on gauge
       fibre) if L-005 anti-pattern doesn't bite at gauge_period=32
  density: ≈ baseline (invariant by L-001)
implementation_effort: ~10 LOC in train.py loop:
  `if step % cfg.gauge_period == 0: canonicalize(autoencoder)`.
  Optional: gradient buffers (Aurora's momentum) need to be
  transformed under the gauge change per the L-005 historical
  note; failing to do so is the source of the historical bug.
skeptic_precheck: REJECT (periodic canonicalize is hard gauge fixing in
  disguise and re-enters the L-005 failure mode; optimizer state and the
  sparse mask would need covector transport before this is even a fair
  ablation)
```

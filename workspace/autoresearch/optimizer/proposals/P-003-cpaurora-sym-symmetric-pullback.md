### P-003: cpaurora_sym — symmetric pullback

```yaml
proposal_id: P-003
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora_sym
ledger_refs: [L-2026-05-26-001, L-2026-05-26-002]
framework_position:
  axis_1_level: 2 (per-factor; symmetric pullback, not gauge quotient)
  axis_2_norm: spectral (under the symmetric quadratic-form metric)
framework_justification: |
  The full (R·d_m) symmetric pullback metric, matvec-based
  Chebyshev. Per the docstring, ~2–3× the cost of cpaurora; tests
  whether the *symmetric* projection of the M-metric captures the
  Hessian's structure better than the storage-form M of P-002.
  This is not a CP gauge quotient move; it removes antisymmetric
  storage energy from the quadratic form. Density: the symmetric
  form respects the sign-blind quadratic target; predict similar
  density to baseline.
predicted_direction: |
  mse: marginal improvement over P-002 in well-conditioned regime;
       same failure mode under the sparsifier
  density: ≈ baseline
skeptic_precheck: REVISE (runnable, but the previous text overclaimed
  quotient/gauge awareness; rerun the skeptic after this narrower
  framing)
implementation_effort: zero
```

## Tier 2 — small focused code change (one session each)

Each exploits a specific ledger entry with a targeted intervention.
Implementation effort listed; runner should land the change as a
focused commit before invoking the harness so the experiment log
cites a clean git ref.

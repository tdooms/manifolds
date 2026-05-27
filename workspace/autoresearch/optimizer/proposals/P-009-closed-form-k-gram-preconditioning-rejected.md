### P-009: Closed-form K-Gram preconditioning (rejected)

```yaml
proposal_id: P-009
ideator_anchor: axis-1 (geometry, latent-magnitude metric)
hydra_overrides:
  optimizer: aurora_k_gram
  k_gram_alpha: 0.5
ledger_refs: [L-2026-05-27-008]
framework_position:
  axis_1_level: 2 (per-factor or per-latent scale, unresolved)
  axis_2_norm: spectral
  symmetry_exploit: analytic latent magnitude (closed-form Gram diagonal)
framework_justification: |
  L-008: the model's own latent kernel
  `K = C(LLᵀ ⊙ RRᵀ)Cᵀ` has diagonal `K_kk = ‖B_k‖²_F`, the
  analytic per-latent magnitude. No empirical statistic; no per-
  element state. A per-latent scale might equalise represented-form
  step sizes.
  α=0 recovers plain Aurora. α=1/2 was proposed as a natural scale,
  but the proposal has not specified which parameter axis receives it.
  MSE: unknown until the axis and blocked contraction are specified.
  Density: unknown for the same reason.
predicted_direction: |
  mse: no run
  density: no run
implementation_effort: not specified enough. A runnable proposal must
  give a blocked diagonal contraction that never forms full K or the
  full rank Gram at production scale, and it must name whether the
  scale acts on latent rows of C, hidden-rank columns of C, or L/R rows.
skeptic_precheck: REJECT (dimensionally and computationally
  under-specified; keep L-008 as a ledger identity, not a run)
```

### P-006: Alive-subspace projection in cpaurora

```yaml
proposal_id: P-006
ideator_anchor: axis-1 (geometry)
hydra_overrides:
  optimizer: cpaurora_alive
ledger_refs: [L-2026-05-26-003, L-2026-05-26-004]
framework_position:
  axis_1_level: 2 (per-factor) with structural projection
  axis_2_norm: spectral
framework_justification: |
  L-003: M = (BᵀB) ⊙ (CᵀC) is exactly singular under the
  sparsifier at support=0.001 because hundreds of C-columns are
  fully masked. The §5 fix from muon-cpd-stability: project onto
  the alive subspace before Chebyshev. M_alive = P · M · P with
  P = diag(column-alive indicator from the Sparsifier). Updates
  only land on alive rows of L/R; the rest are frozen this step.
  This is what ALS effectively does (deflate dead columns before
  solving normal equations).
  Density: alive-only updates don't touch the dead atoms, so the
  sparsifier's discrete decisions are preserved. Expect density
  to track the sparsifier's anneal schedule cleanly.
predicted_direction: |
  mse: should fix the cpaurora bouncing in the post-anneal regime
       (L-003 failure mode). Strong predicted improvement vs P-002
       in the sparsified regime.
  density: cleaner anneal trajectory (no preconditioner-induced
       leak into dead columns)
implementation_effort: ~10 LOC in `workspace.research.cp_aurora.CPAurora.step`:
  build P from the Sparsifier's mask (passed in or accessed via the
  parametrize-aware accessor), apply P · M · P, project the update
  through P before applying.
skeptic_precheck: REVISE (plausible structural projection from L-003,
  but `cpaurora_alive` is not implemented/registered and the
  dead-column subspace is not a gauge)
```

## Tier 3 — research implementations (multi-session)

Originally this tier carried two off-the-shelf-norm proposals (nuclear,
modular) which on a second pass were optimizer-soup: they swap an LMO
without engaging the BAE's structure. The framework's "math-first" rule
asks *what symmetry is the current optimiser fighting against?* — the
proposals below are derived from that question, anchored on the
post-critique ledger entries L-006..L-010. Some are now pre-run
rejections; keeping them here prevents the same idea from being
rediscovered as a fresh proposal.

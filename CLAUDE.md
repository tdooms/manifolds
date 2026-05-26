# bae

Bilinear autoencoders for unsupervised dictionary learning of quadratic
latents. Three nested hypotheses (atomic, composite, quadratic) and the
receptive-field geometries (slab, ellipsoid, hyperboloid) they unlock.

## Where to look in the mind palace

- **Project-specific facts + recipe**:
  `~/.claude/skills/room-bilinear-autoencoders/` (folds in Hydra multirun,
  wandb project=bae, README-as-source-of-truth, the
  `extract_steps_buffer`, `pad_token_fallback`, Arrow IPC in-place-write
  hazard, Muon defaults)
- **The framework**: `~/.claude/skills/vision-compositional-interpretability/`
- **The architectures**: `~/.claude/skills/vision-tensor-models/`
- **The math machinery**: `~/.claude/skills/vision-tensor-algorithms/`

Universal principles + coding conventions live in `~/.claude/CLAUDE.md`.

## Project-local hard rules

- **README is the durable source of truth** — paper experiments are
  documented there with the canonical recipe. Use it verbatim. If you
  diverge, update the README in the same PR.
- **Use existing infrastructure**: bash outer (per-layer activations) +
  Hydra `--multirun` inner (per-kind / per-α) + `project=bae`. Don't
  write parallel ad-hoc scripts.
- **"Let's chat" means chat**, not implement. Don't start editing files
  when the user opens a discussion marker.

## Experiment logs

After concluded experiments: `/log-experiment`. To audit recurring
patterns: `/audit-experiments`. Logs at `artifacts/experiments/`.

## Where artifacts live

`artifacts/` — figures, reports, checkpoints, experiment logs.

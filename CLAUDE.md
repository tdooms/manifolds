# bae

Bilinear autoencoders for unsupervised dictionary learning of quadratic
latents. Three nested hypotheses (atomic, composite, quadratic) and the
receptive-field geometries (slab, ellipsoid, hyperboloid) they unlock.

## Where to look in the mind palace

- **Project-specific facts + recipe**:
  `~/mind-palace/skills/study-bilinear-autoencoders/` (folds in Hydra
  multirun, wandb project=bae, README-as-source-of-truth, the
  `extract_steps_buffer`, `pad_token_fallback`, Arrow IPC in-place-write
  hazard, Muon defaults)
- **The framework**: `~/mind-palace/skills/hall-compositional-interpretability/`
- **The architectures**: `~/mind-palace/skills/hall-tensor-models/`
- **The math machinery**: `~/mind-palace/skills/hall-tensor-algorithms/`

Universal principles and coding conventions live in `~/mind-palace/AGENTS.md`.

## Project-local hard rules

- **README is the durable source of truth**: paper experiments are
  documented there with the canonical recipe. Use it verbatim. If you
  diverge, update the README in the same PR.
- **Use existing infrastructure**: bash outer (per-layer activations) +
  Hydra `--multirun` inner (per-kind / per-alpha) + `project=bae`. Don't
  write parallel ad-hoc scripts.
- **"Let's chat" means chat**: don't start editing files when the user
  opens a discussion marker.

## Experiment logs

After concluded experiments: `/log-experiment`. To audit recurring
patterns: `/audit-experiments`. Logs at `artifacts/experiments/`.

## Where things live (canonical)

Two tiers per `garden-project-organization`: transient is gitignored,
production is tracked.

- **Hydra runs**: `data/logs/<date>/<time>/` (auto, includes `train.log`)
- **wandb**: `data/logs/wandb/` (default)
- **Activation cache**: `data/activations/<base>-l<NN>-<hook>/`
- **Trained AE weights**: `artifacts/weights/<base>/<name>/`
- **Atlas data**: `artifacts/manifolds/<base>/<name>/`
- **Paper figures**: `artifacts/paper/figures/{pdf,png}/<name>.<ext>`
- **Tracked reports**: `artifacts/reports/<name>.md`
- **Tracked experiments**: `artifacts/experiments/<topic>/<date>-<slug>.md`
- **Transient code**: `workspace/transient/` (gitignored)
- **Transient outputs**: `artifacts/scratch/` (gitignored)

Never `&> some.log` inside `workspace/transient/`. Either let Hydra
capture stdout (it already writes `train.log` into the run dir), or
redirect to `artifacts/scratch/`. Hand-managed logs in code dirs
become orphans no one cleans up.

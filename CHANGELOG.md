# Changelog

All notable changes to `bae` are documented in this file. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- `bae` as a publishable PyPI package (renamed from `autoencoders`).
- `cli`, `analysis`, `figures` consolidated under the `bae` namespace.
- `py.typed` marker — downstream type-checkers now see the jaxtyping annotations.
- `Autoencoder.from_path` accepts HuggingFace Hub repo IDs in addition to local paths.
- `Baseline` (kind=`"baseline"`) — linear top-k SAE baseline (renamed from `TopK`/`"topk"` to avoid confusion with PyTorch's `tensor.topk()` method and the `topk` sparsity primitive used inside Composite).
- `data/` (raw activations + logs) and `artifacts/` (curated weights, manifolds, paper) folder split.

### Removed
- `MonarchComposite` (kind=`"monarch"`) — the monarch-factorised variant; the parameter-compression result didn't justify the dependency footprint (`quimb`, `cotengra`, `kahypar`, `jax`).
- `Autoencoder._live()` activation-streaming mode in `train.py`; `cfg.activations=<path>` is now required, extracted ahead of time via `uv run extract`.
- Aurora / MuonCPD / AuroraCPD optimizers, spectral-init, LSUV, ZCA whitening — moved out of the library to `workspace/research/` for paper reproduction.
- `extract_vision` CLI script — vision extraction lives in [`tutorials/dinov3.ipynb`](tutorials/dinov3.ipynb) until vision becomes a mainline path.
- `refine` CLI (code-taste loop) — moved to `workspace/transient/`.

### Changed
- Single `bae` import namespace (was: 4 top-level packages `autoencoders` / `cli` / `analysis` / `figures`).
- Output directories: `_activations/` → `data/activations/`, `_logs/` → `data/logs/`, `_weights/` → `artifacts/weights/`.
- Hydra `activations:` field is now `???` (MISSING) — missing-required error replaces a Python-level assert.
- `Config.tiles` default `4 → 1` (tile-pair count is a memory-budget knob, not a model hyperparameter).
- `Sparsifier(min_nnz_per_row=)` → `Sparsifier(row_floor=)` — meaning over technique.
- Public API surface trimmed: `Hooked` and `write_shards` are no longer re-exported from `bae.utils`; path constants (`ACTIVATIONS` / `WEIGHTS` / `MANIFOLDS` / etc.) no longer in `bae.__all__`.

### Fixed
- `Autoencoder.push` now uploads to repo root (was: nested under `folder.name`) so `push(folder, repo)` + `from_path(repo)` round-trip.
- `bae` no longer mutates `torch.backends.opt_einsum.strategy` globally on import; the setter moved into the methods that need the "auto-hq" path.

## [0.1.0] — pre-release
Initial paper-companion shape, not yet on PyPI.

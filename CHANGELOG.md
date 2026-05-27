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
- `artifacts/experiments/` drawer with H/M/R/L/Surprises template + three backfilled logs (gauge-fix line, MuonCPD stability, composite-AE Hessian).
- `artifacts/paper/README.md` figures table + post-migration recipe paths.
- `analysis.similarity.off_diagonal_mean` — math helper hoisted out of `figures/similarity.py`.
- Property tests (`hypothesis @given`) on `aurora.polar()` orthogonality and `SymmetricComposite` form-identity round-trips. `hypothesis` added under `dev` extra.
- `pytest` testpaths pinned to `tests/`.

### Removed
- `MonarchComposite` (kind=`"monarch"`) — the monarch-factorised variant; the parameter-compression result didn't justify the dependency footprint (`quimb`, `cotengra`, `kahypar`, `jax`).
- `Autoencoder._live()` activation-streaming mode in `train.py`; `cfg.activations=<path>` is now required, extracted ahead of time via `uv run extract`.
- `CPAurora` / `CPAuroraDiagonal` / `CPAuroraSym` — moved out of the library to [`workspace/research/cp_aurora.py`](workspace/research/cp_aurora.py); canonical `train.py` now supports `optimizer: aurora` only. The research CP-factor optimizers are wired in by the autoresearch harness, not by canonical training. `MuonCPD` / spectral-init / LSUV / ZCA whitening were always research-only and already live in `workspace/research/`. Canonical `bae.aurora` stays — Aurora is the canonical Muon-style optimizer for BAE.
- `extract_vision` CLI script — vision extraction lives in [`tutorials/dinov3.ipynb`](tutorials/dinov3.ipynb) until vision becomes a mainline path.
- `refine` CLI (code-taste loop) — moved to `workspace/transient/`.

### Changed
- Single `bae` import namespace (was: 4 top-level packages `autoencoders` / `cli` / `analysis` / `figures`).
- Output directories: `_activations/` → `data/activations/`, `_logs/` → `data/logs/`, `_weights/` → `artifacts/weights/`.
- Hydra `activations:` field is now `???` (MISSING) — missing-required error replaces a Python-level assert.
- `Config.tiles` default `4 → 1` (tile-pair count is a memory-budget knob, not a model hyperparameter).
- `Sparsifier(min_nnz_per_row=)` → `Sparsifier(row_floor=)` — meaning over technique.
- `hasattr(autoencoder, "left"|"right"|"solve_composition_scale_")` dispatch in `cli/{train,evaluate}.py` and `analysis/metrics.py` replaced by explicit `isinstance(ae, Composite | Primitive | Baseline)` checks.
- Public API surface trimmed: `Hooked` and `write_shards` are no longer re-exported from `bae.utils`; path constants (`ACTIVATIONS` / `WEIGHTS` / `MANIFOLDS` / etc.) no longer in `bae.__all__`.

### Fixed
- `Autoencoder.push` now uploads to repo root (was: nested under `folder.name`) so `push(folder, repo)` + `from_path(repo)` round-trip.
- `bae` no longer mutates `torch.backends.opt_einsum.strategy` globally on import; the setter moved into the methods that need the "auto-hq" path.
- Pre-bae checkpoints with `"kind": "topk"` no longer KeyError on `from_path`: `_kind_aliases = {"topk": "baseline"}` rewrites at load time. Legacy `Config` fields `layer` / `hook` / `model_name` get captured on the in-memory AE as `_legacy_provenance` and written out as a sibling `source.json` only when `save()` is next called (idempotent — if `source.json` already exists at the target, the on-disk file wins). `from_path` stays read-only, so `from_hub` doesn't mutate HuggingFace's snapshot cache and parallel loaders don't race on a shared folder. The TopK→Baseline weight-schema change (old `offset` parameter retired) is not bridged — old TopK checkpoints surface a specific `RuntimeError` on state-dict load and need re-training.

## [0.1.0] — pre-release
Initial paper-companion shape, not yet on PyPI.

"""Canonical project paths — anchored to the repo root so every CLI works the same regardless
of where ``uv run`` is invoked from. Use the helpers below at every call site; never re-derive
the formats inline. A single rename here propagates everywhere.

Pipeline & data boundaries
==========================

Three on-disk stages, each a strict producer/consumer interface. Each stage's *fields* are
listed below — these are the only contract; rename a field and you must rename it across
every consumer in the same stage.

Stage 1 — **activation cache**:
    Producer: ``cli/extract.py`` (or ``cli/train.py`` in live mode via :class:`LiveCache`).
    Consumer: ``cli/train.py``, ``analysis/manifold.py``, ``cli/dashboard.py``,
    ``figures/_eval.py``.

    Path:                 :func:`cache_path` (``_activations/<base>-l<NN>-<hook>/``)
    ``manifest.json``     {model_name, layer, hook, dataset_name, dataset_subset,
                          sequence_length, batch_size, seed, total_steps, total_tokens, mu}
    ``sequences.safetensors``  {sequences: int32[n_seqs, seq_len]}
    ``shard_NNNN.safetensors`` {acts: bf16[n, d_model], seq_idx: int32[n], pos: int32[n]}

Stage 2 — **autoencoder weights**:
    Producer: ``cli/train.py``.
    Consumer: ``cli/dashboard.py``, ``figures/_eval.py``, downstream analysis.

    Path:                 ``WEIGHTS / <base> / <ae.name>/`` (inline at the call site)
    ``config.json``       :attr:`Config` fields (kind, layer, d_model, d_hidden, d_latent, ...)
    ``model.safetensors`` torch state dict (left, right, down, offset, ...)

Stage 3 — **dashboard / manifold artifacts**: ready-to-serve scientific output.
    Producer: ``cli/dashboard.py``.
    Consumer: ``frontend/`` (R2 / static), ``figures/{feature,manifolds}.py``.

    Path:                          ``MANIFOLDS / <base> / <ae.name>/``
    ``index.json``                 {model_name, autoencoder, n_composites}
    ``index.feather``              one row per composite (in dump order). Columns:
                                   ``id`` (UInt32), ``hoyer`` (Float32), ``eff_rank`` (Float32),
                                   ``importance`` (Float32), ``nnz`` (UInt16),
                                   ``umap_x`` / ``umap_y`` (Float32). Explicit dtypes — Arrow JS
                                   surfaces Polars' Int64 default as BigInt and crashes
                                   ``Math.min(...)`` on number columns.
    ``vocab.json``                 {token_id_str: token_string} for every token referenced in
                                   any composite's hover-context window.
    ``curated.json``               {labels: {id_str: label}, picks: [{id, label}]}. Always
                                   present (random picks fallback when no Claude run).
    ``composite_NNNNN.feather``    per-token point cloud. Columns:
                                   ``x, y, z`` (Int16, dequant ``v / 32767``),
                                   ``h`` (Int8, dequant ``v / 127``),
                                   ``context`` (UInt32 fixed-array, width ``2*hover_context+1``).
    ``composite_NNNNN.json``       {composite_id, eigvals, histogram: {counts, edges},
                                   origin, h_scale, neighbours: [[id, cosine], ...]}

The :func:`composite_feather` / :func:`composite_json` helpers keep the ``NNNNN`` zero-pad
width consistent across writer and every reader.
"""
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[2]                          # src/autoencoders/paths.py → repo root
WEIGHTS = ROOT / "_weights"
ACTIVATIONS = ROOT / "_activations"
MANIFOLDS = ROOT / "artifacts" / "manifolds"


def base_name(model_name: str) -> str:
    """``"Qwen/Qwen3.5-0.8B" → "qwen3.5-0.8b"``. Single source of truth for the
    HF model id → folder-stem mapping that prefixes every cache / weights path."""
    return model_name.lower().split("/")[-1]


def cache_path(base: str, layer: int, hook: str) -> pathlib.Path:
    """``_activations/<base>-l<NN>-<hook>``. The ``:02d`` zero-pad is part of the contract:
    extract writes it, train/dashboard/figures read it. Single source of truth."""
    return ACTIVATIONS / f"{base}-l{layer:02d}-{hook}"


def composite_feather(directory: pathlib.Path, composite_id: int) -> pathlib.Path:
    """``<dir>/composite_NNNNN.feather``. The ``:05d`` zero-pad is part of the contract
    (writer in :class:`Manifold.dump`, readers in dashboard / figures / frontend)."""
    return directory / f"composite_{composite_id:05d}.feather"


def composite_json(directory: pathlib.Path, composite_id: int) -> pathlib.Path:
    """``<dir>/composite_NNNNN.json``. Same zero-pad contract as :func:`composite_feather`."""
    return directory / f"composite_{composite_id:05d}.json"

import json

import polars as pl
import pytest
import torch

from bae import Autoencoder
from bae.analysis import metrics
from bae.cli import evaluate
from bae.cli.train import _scale_solve_mode


def _checkpoint(path, *, kind="composite", tag="x"):
    path.mkdir(parents=True)
    (path / "model.safetensors").write_bytes(b"weights")
    (path / "config.json").write_text(json.dumps({
        "kind": kind,
        "d_model": 4,
        "d_latent": 8,
        "d_hidden": 8,
        "alpha": 0.3,
        "tags": [tag],
        "tiles": 1,
        "k": None,
    }))


def test_expand_weight_paths_discovers_filters_and_deduplicates(tmp_path):
    root = tmp_path / "weights"
    keep = root / "model-a" / "keep-aurora"
    drop = root / "model-a" / "drop-test"
    _checkpoint(keep)
    _checkpoint(drop)

    found = evaluate._expand_weight_paths(
        [root, keep],
        include=["*aurora*"],
        exclude=[],
        limit=None,
    )

    assert found == [keep.resolve()]


def test_upsert_db_replaces_existing_eval_id_and_keeps_new_columns(tmp_path):
    db = tmp_path / "comparison.parquet"
    first = {"eval/id": "same", "checkpoint/name": "old", "acts/nmse/mean": 1.0}
    second = {"eval/id": "same", "checkpoint/name": "new", "new/metric": 2.0}

    evaluate._upsert_db([first], db)
    table = evaluate._upsert_db([second], db)

    assert table.height == 1
    row = pl.read_parquet(db).row(0, named=True)
    assert row["checkpoint/name"] == "new"
    assert row["new/metric"] == pytest.approx(2.0)


def test_weight_summary_handles_bilinear_without_composition_and_linear_baseline():
    atomic = Autoencoder.from_config(kind="atomic", d_model=4, d_latent=8, alpha=0.0, tiles=1).float()
    baseline = Autoencoder.from_config(kind="baseline", d_model=4, d_latent=8, alpha=0.0, k=2).float()

    atomic_summary = metrics.weight_summary(atomic)
    baseline_summary = metrics.weight_summary(baseline)

    assert "weight/left/effective_rank" in atomic_summary
    assert "weight/khatri_rao_kappa/worst" not in atomic_summary
    assert "weight/decoder/effective_rank" in baseline_summary
    assert "weight/pair_cos_max/mean" in baseline_summary


def test_activation_summary_reports_symmetric_antisym_term():
    torch.manual_seed(0)
    ae = Autoencoder.from_config(
        kind="symcomposite", d_model=4, d_hidden=8, d_latent=4, alpha=0.0, tiles=1,
    ).float()
    acts = torch.randn(16, 4)

    summary = metrics.activation_summary(ae, acts)

    assert "acts/antisym_nmse/mean" in summary
    assert "acts/dual_frame_probe/sub_frame_gap_nmse/mean" in summary
    assert summary["acts/dual_frame_probe/sub_dual_nmse/mean"] <= summary[
        "acts/dual_frame_probe/sub_tied_nmse/mean"
    ] + 1e-5
    assert summary["acts/storage_nmse/mean"] >= summary["acts/nmse/mean"]


def test_activation_summary_reports_traceless_trace_term():
    torch.manual_seed(1)
    ae = Autoencoder.from_config(
        kind="symtr0composite", d_model=4, d_hidden=8, d_latent=4, alpha=0.0, tiles=1,
    ).float()
    acts = torch.randn(16, 4)

    summary = metrics.activation_summary(ae, acts)

    assert "acts/trace_nmse/mean" in summary
    assert "acts/antisym_nmse/mean" in summary
    assert summary["acts/storage_nmse/mean"] >= summary["acts/nmse/mean"]


def test_scale_solve_mode_prefers_final_calibration_but_keeps_bool_compatibility():
    assert _scale_solve_mode("final") == "final"
    assert _scale_solve_mode("none") == "none"
    assert _scale_solve_mode("per_step") == "step"
    assert _scale_solve_mode(True) == "both"
    assert _scale_solve_mode(False) == "none"

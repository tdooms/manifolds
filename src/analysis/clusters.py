"""KMeans clustering of a latent's 3D points + per-cluster aggregates.

Pure compute: takes the per-latent feather schema (``x, y, z, h, …``) and a target
cluster count, returns cluster-level structure. No I/O, no Claude, no prompt
formatting — those live in ``cli/cluster.py``.
"""
import polars as pl
import torch
from polars import DataFrame
from sklearn.cluster import KMeans
from torch import Tensor


def cluster_points(xyz: Tensor, k: int) -> Tensor:
    """KMeans on standard-scaled ``(n, 3)`` coords. Returns ``(n,)`` int32 cluster ids."""
    scaled = (xyz - xyz.mean(0)) / xyz.std(0).clamp_min(1e-12)
    return torch.from_numpy(
        KMeans(n_clusters=k, random_state=0, n_init=10).fit_predict(scaled.cpu().numpy())
    ).to(torch.int32)


def cluster_stats(samples: DataFrame, cluster_id: Tensor, *, top_n: int) -> DataFrame:
    """Per-cluster aggregates. One row per cluster, sorted by cluster id.

    Columns:
      * ``cluster``    — Int32
      * ``size``       — UInt32, count of points in the cluster
      * ``centroid``   — List[Float64] of length 3, mean of (x, y, z)
      * ``members``    — List[UInt32], indices into ``samples`` of every point in this cluster
      * ``sample_idx`` — List[UInt32] of length ≤ ``top_n``, indices of the highest-|h| points

    ``samples`` must have ``x, y, z, h`` columns; ``cluster_id`` length must equal
    ``samples.height``."""
    return (samples.lazy()
            .with_row_index("idx")
            .with_columns(
                pl.Series("cluster", cluster_id.cpu(), dtype=pl.Int32),
                abs_h=pl.col.h.abs(),
            )
            .group_by("cluster", maintain_order=True)
            .agg(
                size=pl.len(),
                centroid=pl.concat_list(pl.col.x.mean(), pl.col.y.mean(), pl.col.z.mean()),
                members=pl.col.idx,
                sample_idx=pl.col.idx.top_k_by("abs_h", top_n),
            )
            .sort("cluster")
            .collect())

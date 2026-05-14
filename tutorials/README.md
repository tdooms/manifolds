# Tutorials

Two notebooks that build the bilinear-autoencoder idea from scratch — once on a familiar dataset, once on real biology.

- [`images.ipynb`](images.ipynb) — MNIST. PCA as the baseline; then a composite bilinear AE, with per-latent receptive fields, manifold geometry, and sparsity.
- [`scrna.ipynb`](scrna.ipynb) — PBMC3k single-cell RNA-seq, auto-downloaded by scanpy. Same arc; cell types are the ground-truth labels.

The argument both run, after [the paper](../artifacts/paper/) §3: linear atoms compose into another half-space — same expressivity, just rotated. Quadratic atoms compose into ellipsoids and hyperboloids and capture manifolds a linear sparse autoencoder can only tile with fragments. PCA returns one global subspace; the bilinear AE returns `d_latent` per-latent subspaces, one per concept.

## Install

```bash
uv sync --extra examples            # adds scanpy + anndata; sklearn / plotly / umap already in core
```

Both notebooks auto-download their data on first run: `images.ipynb` pulls MNIST via `sklearn.datasets.fetch_openml`; `scrna.ipynb` pulls PBMC3k (~24 MB) via `scanpy.datasets.pbmc3k_processed()`.

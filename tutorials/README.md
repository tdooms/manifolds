# Tutorials

Two notebooks that walk through the bilinear-autoencoder idea from scratch on a familiar dataset and a real one.

- [`images.ipynb`](images.ipynb) — MNIST. Start with PCA to set the baseline, then train a composite bilinear AE and read off per-latent receptive fields, manifold geometry, and sparsity.
- [`scrna.ipynb`](scrna.ipynb) — PBMC3k single-cell RNA-seq (auto-downloaded by scanpy). Same arc — PCA first, then bilinear — with cell types as the ground-truth labels.

The story both notebooks tell, taken from [the paper](../artifacts/paper/) §3: linear atoms compose into another half-space and gain no expressivity; quadratic atoms compose into ellipsoids and hyperboloids, capturing manifolds a linear sparse autoencoder has to tile with many fragmented features. PCA gives a single global subspace; the bilinear AE gives 256 per-latent subspaces, each specialised to its own concept.

## Install

```bash
uv sync --extra examples            # adds scanpy + anndata; sklearn / plotly / umap already in core
```

Both notebooks auto-download their data on first run: `images.ipynb` pulls MNIST via `sklearn.datasets.fetch_openml`; `scrna.ipynb` pulls PBMC3k (~24 MB) via `scanpy.datasets.pbmc3k_processed()`.

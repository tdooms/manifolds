# Tutorials

> 🚧 **Work in progress — incomplete, not ready for use.** These notebooks are unfinished
> drafts (and `dinov3.ipynb` is not yet documented below); they may be broken or out of date.
> Tracked here for development, but not part of the published tutorials yet.

Two notebooks that build the bilinear-autoencoder idea from scratch, once on a familiar dataset and once on real biology.

- [`images.ipynb`](images.ipynb): MNIST. PCA as the baseline, then a composite bilinear AE, with per-latent receptive fields, manifold geometry, and sparsity.
- [`scrna.ipynb`](scrna.ipynb): Tabula Sapiens v1 bone marrow (~40k cells, 19 cell types). Same arc, cell types as the ground-truth labels.

The argument both run, after [the paper](../artifacts/paper/) §3: linear atoms compose into another half-space, no expressivity gained, just rotated. Quadratic atoms compose into ellipsoids and hyperboloids and capture manifolds a linear sparse autoencoder can only tile with fragments. PCA returns one global subspace; the bilinear AE returns `d_latent` per-latent subspaces, one per concept.

## Install

```bash
uv sync --extra examples
```

`images.ipynb` fetches MNIST (~15 MB) on first run via sklearn. `scrna.ipynb` fetches the Tabula Sapiens bone marrow h5ad (403 MB zipped) via pooch from figshare; cached under `~/.cache/pooch/` after first run.

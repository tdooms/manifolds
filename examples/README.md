# Examples

Two notebooks. Both load a flat `(n, d)` tensor onto GPU and run a small inline training loop — no helpers, no wrappers.

- [`mnist.ipynb`](mnist.ipynb) — composite AE on flattened MNIST; per-latent receptive fields via the top eigenvector of `B_k`.
- [`tabula_sapiens.ipynb`](tabula_sapiens.ipynb) — scanpy preprocess single-cell RNA-seq → composite AE → UMAP by cell type + gene loadings.

## Install

```bash
uv sync --extra examples            # adds scanpy + anndata
```

MNIST comes from `sklearn.datasets.fetch_openml` (already in core). Tabula Sapiens expects `tabula_sapiens.h5ad` in the working directory — download from the [Tabula Sapiens portal](https://tabula-sapiens-portal.ds.czbiohub.org/).

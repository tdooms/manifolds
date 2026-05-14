# Examples

Two notebooks. Both load a flat `(n, d)` tensor onto GPU and run a small inline training loop — no helpers, no wrappers.

- [`images.ipynb`](images.ipynb) — composite AE on flattened MNIST; per-latent receptive fields via the top eigenvectors of `B_k` + 3D top-3 eigenspace scatter.
- [`scrna.ipynb`](scrna.ipynb) — scanpy preprocess single-cell RNA-seq (Tabula Sapiens) → composite AE → 3D top-3 eigenspace scatter + gene loadings.

## Install

```bash
uv sync --extra examples            # adds scanpy + anndata
```

`images.ipynb` pulls MNIST via `sklearn.datasets.fetch_openml` (already in core). `scrna.ipynb` expects `tabula_sapiens.h5ad` in the working directory — download from the [Tabula Sapiens portal](https://tabula-sapiens-portal.ds.czbiohub.org/).

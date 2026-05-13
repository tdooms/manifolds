# Examples

Tutorials demonstrating bilinear autoencoders on standard datasets. Both notebooks operate on flat `(n_samples, d)` tensors and call the same `train_loop` the LM CLI uses — the only difference is where the data comes from.

| Notebook | Dataset | What it shows |
| --- | --- | --- |
| [`mnist.ipynb`](mnist.ipynb) | MNIST handwritten digits (`(60000, 784)`) | Train a composite AE on flattened images; visualise per-latent receptive fields via the bilinear forms `B_k`; check sparsity. |
| [`tabula_sapiens.ipynb`](tabula_sapiens.ipynb) | Tabula Sapiens single-cell RNA-seq (`(n_cells, 3000)`) after scanpy preprocessing | Train on log-normalised highly-variable genes; project latents to UMAP coloured by cell type; read gene loadings from top eigenvectors. |

## Install

```bash
uv sync --extra examples            # adds scanpy + anndata
```

MNIST uses `sklearn.datasets.fetch_openml` (already in core). Tabula Sapiens expects `tabula_sapiens.h5ad` in the working directory — download from the [Tabula Sapiens portal](https://tabula-sapiens-portal.ds.czbiohub.org/).

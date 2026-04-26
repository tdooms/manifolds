# Bilinear Autoencoders

This is the official repository for the paper [finding manifolds with bilinear autoencoders](https://openreview.net/pdf?id=ybJXIh4vcF).

## Quickstart

This repo uses [uv](https://docs.astral.sh/uv/). The setup should be as easy as installing it and running:

```bash
uv sync
```

Once set up, an autoencoder can be loaded as follows:

```python
# Load a v2 mixed autoencoder
autoencoder = Autoencoder.load("Qwen/Qwen3-0.6B-Base", "mixed", layer=18, expansion=12, bottleneck=4, hoyer=0.3)
```

## Documentation

Work in progress, the idea is to have a precise walkthrough of some more critical implementation details.

## Organisation

### Autoencoders

``v2`` is the canonical version: bias-free, RMS-normalised input, MSE-as-SSE/d_model² loss in [0,1]. Earlier ``v0``/``v1`` paper versions have been retired — see git history if you need them.

There is also a subfolder ``experimental`` which contains alternative architectures (biased, lifted, baseline, spade, manifold-AE) for quick iterations.

### Workspace

I usually use two repos: one scientific and one cleaned up version.
I'm experimenting with just having the one, where I also openly keep my working files, which is this folder.
These are extremely messy and probably won't contain any valuable insights.

### Tutorials

Upon request (or whim), I'll add tutorials here. Please [reach out](https://tdooms.github.io/) if you have any ideas or suggestions (have a low threshold to do this).

### Figures

Reproduce any figure from the paper quickly.

### Utils

Additional functions and classes that I often needed.

### Public

Contains the frontend code for the manifold visualisation.

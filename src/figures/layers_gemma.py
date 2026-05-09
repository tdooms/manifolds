"""Reconstruction error per layer — Gemma-3-1B-PT lsweep. Shim re-exporting the gemma
binding from :mod:`figures.layers`."""
from figures.layers import plot_gemma as plot
from figures.layers import prepare_gemma as prepare

__all__ = ["plot", "prepare"]

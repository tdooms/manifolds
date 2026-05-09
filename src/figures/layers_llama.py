"""Reconstruction error per layer — Llama-3.2-1B lsweep. Shim re-exporting the llama
binding from :mod:`figures.layers`."""
from figures.layers import plot_llama as plot
from figures.layers import prepare_llama as prepare

__all__ = ["plot", "prepare"]

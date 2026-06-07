"""Per-composite analysis — what the dashboard and figures consume.

Four modules:
* :mod:`bae.analysis.metrics` — all numerical primitives + scalar summaries
  (forms, eigvals, similarity, weight + activation roll-ups).
* :mod:`bae.analysis.atlas` — per-latent atlas data + I/O (``sample`` /
  ``describe`` / ``pack`` / ``write``).
* :mod:`bae.analysis.clusters` — KMeans + per-cluster summary stats.
* :mod:`bae.analysis.curation` — Claude labelling helpers.
"""

EPSILON = 1e-12                                                             # numerical floor for divisions / clamps
ZERO_THRESHOLD = 1e-10                                                      # encoder-weight cutoff for support counting

__all__ = ["EPSILON", "ZERO_THRESHOLD"]

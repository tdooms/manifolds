"""Per-composite spectral / manifold analysis — what the dashboard and figures consume.

``analysis.manifold`` exposes ``sample`` / ``describe`` / ``pack`` / ``write_per_latent``;
sibling modules ``analysis.similarity`` (cross-AE Frobenius / Hungarian),
``analysis.spectrum`` (eigvalsh / trace-norm share / encoder support),
``analysis.metrics`` (weight + activation summaries), and ``analysis.curation``
(Claude labelling) are imported on-demand by their callers.
"""

EPSILON = 1e-12                                                             # numerical floor for divisions / clamps
ZERO_THRESHOLD = 1e-10                                                      # encoder-weight cutoff for support counting

__all__ = ["EPSILON", "ZERO_THRESHOLD"]

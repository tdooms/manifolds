"""Per-composite spectral / manifold analysis — what the dashboard and figures consume.

``analysis.manifold`` exposes module-level functions (``spectrum``, ``sample``,
``describe``, ``view``, ``write_dump``); sibling modules ``analysis.similarity``
(cross-AE Frobenius / Hungarian) and ``analysis.curation`` (label generation)
are imported on-demand by their callers.
"""

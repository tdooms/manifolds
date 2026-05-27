"""Paper-research bells: custom optimizers (MuonCPD, AuroraCPD), inits (spectral,
LSUV), and input whitening (ZCA). Not part of the library — kept here so the
public surface stays minimal. Import directly to reproduce the paper recipe:

    from workspace.research.muon_cpd import MuonCPD, AuroraCPD
    from workspace.research.spectral_init import spectral_init
    from workspace.research.lsuv import lsuv_init
    from workspace.research.whiten import build_whitener

Aurora itself was promoted to :mod:`bae.aurora` — it's the canonical optimizer now."""

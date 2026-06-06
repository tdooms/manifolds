"""Paper-research bells: inits (spectral, LSUV) and input whitening (ZCA). Not
part of the library — kept here so the public surface stays minimal. Import
directly to reproduce the paper recipe:

    from workspace.research.spectral_init import spectral_init
    from workspace.research.lsuv import lsuv_init
    from workspace.research.whiten import build_whitener

Aurora is the canonical optimizer (:mod:`bae.aurora`); the CP-factor optimizers
(MuonCPD, AuroraCPD, CPAurora) were extracted to the standalone tensor-optimizers
repo."""

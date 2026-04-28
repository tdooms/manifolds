"""End-to-end tests for ``Manifold`` on the token-flat cache.

Build a real cache, instantiate the class, check invariants of ``self.intensity``
(``= xᵀ|B|x``, the no-cancellation colour signal) and ``self.feats`` (the eigvec
projections). Internal storage is always ``(n, m, …)``; single-form callers index ``[:, 0]``.
"""
import torch
from einops import einsum

from analysis.manifold import Manifold
from autoencoders.utils.cache import Cache, CacheWriter


class _ConstSource:
    """Each step yields ``batch`` tokens all equal to ``float(i)`` plus seq_idx/pos provenance."""
    def __init__(self, n_steps, batch=4, dim=8):
        self.n_steps, self.batch, self.dim = n_steps, batch, dim

    def __iter__(self):
        for i in range(self.n_steps):
            yield (torch.full((self.batch, self.dim), float(i)),
                   torch.full((self.batch,), i, dtype=torch.int64),
                   torch.arange(self.batch, dtype=torch.int64))


class _RandomSource:
    """Random-activation stream with seq_idx/pos provenance."""
    def __init__(self, n_steps, batch=4, dim=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.batches = [(torch.randn(batch, dim, generator=g),
                         torch.full((batch,), i, dtype=torch.int64),
                         torch.arange(batch, dtype=torch.int64))
                        for i in range(n_steps)]

    def __iter__(self):
        yield from self.batches


class _IdAE(torch.nn.Module):
    """Bare nn.Module to satisfy ``next(autoencoder.parameters()).device`` in Manifold."""
    def __init__(self):
        super().__init__()
        self._anchor = torch.nn.Parameter(torch.zeros(1))


def _build_cache(tmp_path, steps, batch=4, dim=8, source_cls=_ConstSource):
    meta = {"model_name": "fake", "hook_layer": 0, "hook_target": "mlp", "batch_size": batch}
    src = source_cls(steps, batch, dim)
    # Buffer larger than total → no shuffling; tokens land in arrival order in one final shard.
    CacheWriter(tmp_path, meta=meta, buffer_size=1000, flush_size=8).write(src, steps=steps)
    return Cache(tmp_path, batch_size=batch)


def _abs_form(form):
    eigvals, eigvecs = torch.linalg.eigh(form.double())
    return (eigvecs * eigvals.abs() @ eigvecs.T).float()


def _random_form(dim, seed):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(dim, dim, generator=g)
    return 0.5 * (f + f.T)


def _read_acts(path, batch, steps):
    return torch.cat([a for _, (a, *_) in zip(range(steps), Cache(path, batch_size=batch))])


def test_manifold_intensity_matches_xt_abs_b_x(tmp_path):
    """For every token, ``intensity[i, 0] == x_iᵀ |B| x_i``. Per-token ordering is whatever the
    cache's read order yields (shuffle buffer reorders tokens)."""
    steps, batch, dim = 4, 4, 8
    cache = _build_cache(tmp_path, steps, batch=batch, dim=dim)
    form = _random_form(dim, seed=0)

    m = Manifold(_IdAE(), cache, form[None], steps=steps)
    acts = _read_acts(tmp_path, batch, steps)
    expected = einsum(acts, _abs_form(form), acts, "n a, a c, n c -> n")
    assert torch.allclose(m.intensity[:, 0], expected, atol=1e-4)


def test_manifold_feats_are_top3_eigvec_projections(tmp_path):
    """``feats[i, 0]`` must equal x_i projected onto the 3 eigvecs of B with largest |λ|."""
    steps, batch, dim = 4, 4, 8
    cache = _build_cache(tmp_path, steps, batch=batch, dim=dim)
    form = _random_form(dim, seed=1)
    eigvals, eigvecs = torch.linalg.eigh(form.double())
    inds = eigvals.abs().topk(3).indices

    m = Manifold(_IdAE(), cache, form[None], steps=steps)
    acts = _read_acts(tmp_path, batch, steps)
    expected = (acts.double() @ eigvecs[:, inds]).float()
    assert torch.allclose(m.feats[:, 0], expected, atol=1e-5)


def test_manifold_intensity_is_non_negative(tmp_path):
    """xᵀ|B|x ≥ 0 always (since |B| is PSD) — guards against the cancellation regression."""
    cache = _build_cache(tmp_path, steps=4, batch=4, dim=32, source_cls=_RandomSource)
    form = _random_form(32, seed=3)
    m = Manifold(_IdAE(), cache, form[None], steps=4)
    assert (m.intensity[:, 0] >= 0).all()


def test_manifold_intensity_scales_with_abs_alpha(tmp_path):
    """B → αB ⇒ |αB| = |α|·|B| ⇒ intensity → |α|·intensity."""
    cache = _build_cache(tmp_path, steps=4, batch=4, dim=16, source_cls=_RandomSource)
    form = _random_form(16, seed=4)
    m_pos = Manifold(_IdAE(), cache, form[None], steps=4)
    m_neg = Manifold(_IdAE(), cache, (-2.5 * form)[None], steps=4)
    assert torch.allclose(m_neg.intensity[:, 0], 2.5 * m_pos.intensity[:, 0], atol=1e-4)


def test_manifold_intensity_is_zero_for_zero_form(tmp_path):
    """B = 0 ⇒ |B| = 0 ⇒ intensity = 0 for every token."""
    cache = _build_cache(tmp_path, steps=2, batch=4, dim=16, source_cls=_RandomSource)
    m = Manifold(_IdAE(), cache, torch.zeros(1, 16, 16), steps=2)
    assert torch.allclose(m.intensity[:, 0], torch.zeros_like(m.intensity[:, 0]), atol=1e-6)


def test_manifold_intensity_norm_squared_for_identity_form(tmp_path):
    """B = I ⇒ |B| = I ⇒ intensity = ‖x‖² per token."""
    cache = _build_cache(tmp_path, steps=2, batch=4, dim=16, source_cls=_RandomSource)
    m = Manifold(_IdAE(), cache, torch.eye(16)[None], steps=2)
    acts = _read_acts(tmp_path, 4, 2)
    assert torch.allclose(m.intensity[:, 0], acts.square().sum(-1), atol=1e-4)


def test_manifold_batched_matches_per_composite(tmp_path):
    """Batched ``(m, d, d)`` produces ``intensity[:, i]`` identical to a per-composite call."""
    cache = _build_cache(tmp_path, steps=4, batch=4, dim=12, source_cls=_RandomSource)
    forms = torch.stack([_random_form(12, seed=s) for s in (10, 11, 12)])

    m_batched = Manifold(_IdAE(), cache, forms, steps=4)
    for i in range(forms.size(0)):
        m_one = Manifold(_IdAE(), cache, forms[i:i + 1], steps=4)
        assert torch.allclose(m_batched.intensity[:, i], m_one.intensity[:, 0], atol=1e-5)


def test_manifold_renders_pancake_form(tmp_path):
    """Rank-1 form: only one nonzero eigvalue. Top-3 eigvec basis still selectable; the
    third axis carries near-zero variance ('pancake' cloud) but the render must not crash.
    """
    cache = _build_cache(tmp_path, steps=2, batch=4, dim=16, source_cls=_RandomSource)
    v = torch.randn(16)
    form = (torch.outer(v, v))                                              # rank-1, symmetric
    m = Manifold(_IdAE(), cache, form[None], steps=2)
    assert m.feats.shape == (2 * 4, 1, 3)
    assert torch.isfinite(m.feats).all()
    assert torch.isfinite(m.intensity).all()

"""End-to-end tests for ``Manifold``: build a real cache, instantiate the class, check invariants.

These exercise ``Manifold.__init__`` against known activations — not standalone formulas — so a
regression in the class itself (wrong exponent, wrong preprocessing, etc.) fails a test.
Internal storage is always ``[n, m, ...]``; single-form callers index ``[:, 0]``.
"""
import torch
from einops import einsum

from analysis.manifold import Manifold
from autoencoders.utils.cache import CachedSampler


class _FakeBase:
    """Deterministic ``(acts, batch)`` stream — same shape contract as ``test_cache.FakeBase``."""
    def __init__(self, n_steps, batch=2, seq=4, dim=8):
        self.n_steps, self.batch, self.seq, self.dim = n_steps, batch, seq, dim

    def __iter__(self):
        for i in range(self.n_steps):
            yield (
                torch.full((self.batch, self.seq, self.dim), float(i)),
                {"input_ids":      torch.full((self.batch, self.seq), 1000 + i, dtype=torch.int64),
                 "attention_mask": torch.full((self.batch, self.seq), i % 2,    dtype=torch.int64)},
            )


class _RandomBase:
    """Random-activation stream — needed when tokens must span ℝ^d (sign / rotation tests)."""
    def __init__(self, n_steps, batch=2, seq=4, dim=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.batches = [
            (torch.randn(batch, seq, dim, generator=g),
             {"input_ids":      torch.arange(1000 + i * batch * seq,
                                             1000 + (i + 1) * batch * seq, dtype=torch.int64).view(batch, seq),
              "attention_mask": torch.ones(batch, seq, dtype=torch.int64)})
            for i in range(n_steps)
        ]

    def __iter__(self):
        yield from self.batches


class _IdAE:
    """Identity-preprocess duck-type for ``Manifold`` (mu = 0)."""
    def preprocess(self, x):
        return x


def _build_cache(tmp_path, steps, batch=2, seq=4, dim=8, base_cls=_FakeBase):
    CachedSampler(
        base=base_cls(steps, batch, seq, dim), path=tmp_path,
        meta={"model_name": "fake", "hook_layer": 0, "hook_target": "mlp"},
        steps=steps, shard_size=4, device="cpu",
    ).build()
    return CachedSampler(path=tmp_path, device="cpu")


def _empty_features(m, d):
    """Placeholder feature dicts (no constituents) — for tests that build forms directly."""
    return [{"weights": torch.empty(0),
             "left":    torch.empty(0, d),
             "right":   torch.empty(0, d),
             "indices": torch.empty(0, dtype=torch.long)} for _ in range(m)]


def _random_form(dim, seed):
    g = torch.Generator().manual_seed(seed)
    f = torch.randn(dim, dim, generator=g)
    return 0.5 * (f + f.T)


def test_manifold_vals_match_xt_b_x(tmp_path):
    """For every non-masked token, ``vals[i, 0] == x_iᵀ B x_i`` — the identity the renderer relies on."""
    steps, batch, seq, dim = 4, 2, 4, 8
    sampler = _build_cache(tmp_path, steps, batch=batch, seq=seq, dim=dim)
    form = _random_form(dim, seed=0)

    m = Manifold(_IdAE(), sampler, form[None], _empty_features(1, dim), steps=steps)

    expected = []
    for i in range(steps):
        if i % 2 == 0:
            continue
        x = torch.full((batch, seq, dim), float(i))
        expected.append(einsum(x[:, 1:], form, x[:, 1:], "b s a, a c, b s c -> b s").flatten())
    expected = torch.cat(expected)

    assert m.vals[:, 0].shape == expected.shape
    assert torch.allclose(m.vals[:, 0], expected, atol=1e-5), \
        f"max err = {(m.vals[:, 0] - expected).abs().max().item():.3e}"


def test_manifold_feats_are_top3_eigvec_projections(tmp_path):
    """``feats[i, 0]`` must equal x_i projected onto the 3 eigvecs of B with largest |λ|."""
    steps, batch, seq, dim = 4, 2, 4, 8
    sampler = _build_cache(tmp_path, steps, batch=batch, seq=seq, dim=dim)
    form = _random_form(dim, seed=1)
    eigvals, eigvecs = torch.linalg.eigh(form.double())
    inds = eigvals.abs().topk(3).indices

    m = Manifold(_IdAE(), sampler, form[None], _empty_features(1, dim), steps=steps)

    expected = []
    for i in range(steps):
        if i % 2 == 0:
            continue
        x = torch.full((batch, seq, dim), float(i)).double()
        expected.append((x[:, 1:] @ eigvecs[:, inds]).reshape(-1, 3).float())
    expected = torch.cat(expected, dim=0)
    assert torch.allclose(m.feats[:, 0], expected, atol=1e-5)


def test_manifold_respects_attention_mask(tmp_path):
    """Padded positions and BOS-sink (zeroed by ``CachedSampler.__iter__``) must not appear."""
    steps, batch, seq, dim = 4, 2, 4, 8
    sampler = _build_cache(tmp_path, steps, batch=batch, seq=seq, dim=dim)
    form = _random_form(dim, seed=2)

    m = Manifold(_IdAE(), sampler, form[None], _empty_features(1, dim), steps=steps)
    n = (steps // 2) * batch * (seq - 1)
    assert m.vals.shape  == (n, 1)
    assert m.feats.shape == (n, 1, 3)
    assert m.ids.shape   == (n,)


def test_manifold_vals_span_both_signs(tmp_path):
    """xᵀBx with an indefinite B must produce both signs — guards against the old quartic-colour bug."""
    steps, batch, seq, dim = 4, 2, 4, 32
    sampler = _build_cache(tmp_path, steps, batch=batch, seq=seq, dim=dim, base_cls=_RandomBase)
    form = _random_form(dim, seed=3)

    m = Manifold(_IdAE(), sampler, form[None], _empty_features(1, dim), steps=steps)
    v = m.vals[:, 0]
    assert (v > 0).any() and (v < 0).any()


def test_manifold_vals_are_linear_in_form(tmp_path):
    """B → αB ⇒ vals → α·vals."""
    steps, batch, seq, dim = 4, 2, 4, 16
    sampler = _build_cache(tmp_path, steps, batch=batch, seq=seq, dim=dim, base_cls=_RandomBase)
    form = _random_form(dim, seed=4)

    m_1 = Manifold(_IdAE(), sampler, form[None],         _empty_features(1, dim), steps=steps)
    m_a = Manifold(_IdAE(), sampler, (2.5 * form)[None], _empty_features(1, dim), steps=steps)
    assert torch.allclose(m_a.vals[:, 0], 2.5 * m_1.vals[:, 0], atol=1e-4)


def test_manifold_vals_are_zero_for_zero_form(tmp_path):
    """B = 0 ⇒ xᵀBx = 0 for every token."""
    steps, batch, seq, dim = 2, 2, 4, 16
    sampler = _build_cache(tmp_path, steps, batch=batch, seq=seq, dim=dim, base_cls=_RandomBase)

    m = Manifold(_IdAE(), sampler, torch.zeros(1, dim, dim), _empty_features(1, dim), steps=steps)
    assert torch.allclose(m.vals[:, 0], torch.zeros_like(m.vals[:, 0]), atol=1e-6)


def test_manifold_vals_norm_squared_for_identity_form(tmp_path):
    """B = I ⇒ xᵀBx = ‖x‖² per token."""
    steps, batch, seq, dim = 2, 2, 4, 16
    sampler = _build_cache(tmp_path, steps, batch=batch, seq=seq, dim=dim, base_cls=_RandomBase)

    m = Manifold(_IdAE(), sampler, torch.eye(dim)[None], _empty_features(1, dim), steps=steps)

    base = _RandomBase(steps, batch, seq, dim, seed=0)
    expected = torch.cat([acts[:, 1:].square().sum(-1).flatten() for acts, _ in base.batches])
    assert torch.allclose(m.vals[:, 0], expected, atol=1e-4)


def test_manifold_vals_rotation_invariant(tmp_path):
    """(Qx)ᵀ(QBQᵀ)(Qx) == xᵀBx for orthogonal Q. Catches subtle basis-handling bugs."""
    steps, batch, seq, dim = 2, 2, 4, 16
    form = _random_form(dim, seed=5)

    base = _RandomBase(steps, batch, seq, dim, seed=6)
    g = torch.Generator().manual_seed(7)
    q, _ = torch.linalg.qr(torch.randn(dim, dim, generator=g))

    rotated = _RandomBase(steps, batch, seq, dim, seed=6)
    rotated.batches = [(a @ q.T, b) for a, b in base.batches]

    meta = {"model_name": "fake", "hook_layer": 0, "hook_target": "mlp"}
    CachedSampler(base=base,    path=tmp_path / "a", meta=meta, steps=steps, shard_size=4, device="cpu").build()
    CachedSampler(base=rotated, path=tmp_path / "b", meta=meta, steps=steps, shard_size=4, device="cpu").build()

    m_a = Manifold(_IdAE(), CachedSampler(path=tmp_path / "a", device="cpu"),
                   form[None],          _empty_features(1, dim), steps=steps)
    m_b = Manifold(_IdAE(), CachedSampler(path=tmp_path / "b", device="cpu"),
                   (q @ form @ q.T)[None], _empty_features(1, dim), steps=steps)
    assert torch.allclose(m_a.vals[:, 0], m_b.vals[:, 0], atol=1e-4)


def test_manifold_batched_matches_per_composite(tmp_path):
    """Batched ``[m, d, d]`` produces ``vals[:, i]`` identical to a per-composite call."""
    steps, batch, seq, dim = 4, 2, 4, 12
    sampler = _build_cache(tmp_path, steps, batch=batch, seq=seq, dim=dim, base_cls=_RandomBase)
    forms = torch.stack([_random_form(dim, seed=s) for s in (10, 11, 12)])

    m_batched = Manifold(_IdAE(), sampler, forms, _empty_features(forms.size(0), dim), steps=steps)
    for i in range(forms.size(0)):
        m_one = Manifold(_IdAE(), sampler, forms[i:i + 1], _empty_features(1, dim), steps=steps)
        assert torch.allclose(m_batched.vals[:, i], m_one.vals[:, 0], atol=1e-5)

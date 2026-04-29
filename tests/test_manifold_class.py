"""Tests for the streaming-reservoir ``Manifold`` class.

The class samples k tokens per composite via Efraimidis-Spirakis A-ES rather than
materialising full ``(n, m, …)`` tensors. Forms are decomposed to top-K eigvecs
upfront; the streaming pass projects each cache token onto those eigvecs and
reconstructs ``h`` and ``intensity`` from the projection.
"""
import torch
from einops import einsum

from analysis.manifold import Manifold, topK_eigh
from autoencoders.utils.cache import Cache, CacheWriter


class _RandomSource:
    def __init__(self, n_steps, batch=4, dim=8, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.batches = [(torch.randn(batch, dim, generator=g),
                         torch.full((batch,), i, dtype=torch.int64),
                         torch.arange(batch, dtype=torch.int64))
                        for i in range(n_steps)]

    def __iter__(self):
        yield from self.batches


class _IdAE(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._anchor = torch.nn.Parameter(torch.zeros(1))


def _build_cache(tmp_path, steps, batch=4, dim=8):
    meta = {"model_name": "fake", "hook_layer": 0, "hook_target": "mlp", "batch_size": batch}
    src = _RandomSource(steps, batch, dim)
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


def _by_provenance(path, batch):
    out = {}
    for acts, seq_idx, pos in Cache(path, batch_size=batch):
        for i in range(acts.shape[0]):
            out[(seq_idx[i].item(), pos[i].item())] = acts[i]
    return out


def _build_manifold(forms, cache, *, K, **kw):
    """Helper: derive top-K representation from forms and call Manifold."""
    eigvals, Utop, Ltop = topK_eigh(forms, K)
    return Manifold(_IdAE(), cache, Utop, Ltop, eigvals, **kw)


def test_reservoir_shapes(tmp_path):
    """`feats` is (m, k, 3), `intensity` is (m, k), spectrum (m, d)."""
    torch.manual_seed(0)
    steps, batch, dim = 4, 4, 8
    cache = _build_cache(tmp_path, steps, batch, dim)
    forms = torch.stack([_random_form(dim, s) for s in (0, 1, 2)])
    m = _build_manifold(forms, cache, K=dim, k=8, chunk=2, steps=steps, neighbours_top=2)
    assert m.feats.shape == (3, 8, 3)
    assert m.intensity.shape == (3, 8)
    assert m.eigvals.shape == (3, dim)


def test_sampled_intensity_matches_xt_abs_b_x(tmp_path):
    """Each sampled token's intensity must equal xᵀ|B|x for that token's actual cache row."""
    torch.manual_seed(0)
    steps, batch, dim = 4, 4, 8
    cache = _build_cache(tmp_path, steps, batch, dim)
    form = _random_form(dim, 7)[None]
    m = _build_manifold(form, cache, K=dim, k=12, chunk=1, steps=steps, neighbours_top=0)
    by = _by_provenance(tmp_path, batch)
    abs_form = _abs_form(form[0])
    for s in range(m.intensity.shape[1]):
        x = by[(m.seq_idx[0, s].item(), m.pos[0, s].item())]
        expected = float(einsum(x, abs_form, x, "a, a c, c ->"))
        assert abs(m.intensity[0, s].item() - expected) < 1e-3


def test_sampled_feats_match_top3_eigvec_projections(tmp_path):
    """`feats[m, s]` must equal top-3-|λ|-eigvec projection of the sample's x."""
    torch.manual_seed(1)
    steps, batch, dim = 4, 4, 8
    cache = _build_cache(tmp_path, steps, batch, dim)
    form = _random_form(dim, 11)
    eigvals, eigvecs = torch.linalg.eigh(form.double())
    inds = eigvals.abs().topk(3).indices
    m = _build_manifold(form[None], cache, K=dim, k=12, chunk=1, steps=steps, neighbours_top=0)
    by = _by_provenance(tmp_path, batch)
    for s in range(m.feats.shape[1]):
        x = by[(m.seq_idx[0, s].item(), m.pos[0, s].item())]
        expected = (x.double() @ eigvecs[:, inds]).float()
        # Top-K eigh may pick eigvecs with arbitrary signs — compare magnitudes.
        assert torch.allclose(m.feats[0, s].abs(), expected.abs(), atol=1e-3)


def test_intensity_is_non_negative(tmp_path):
    torch.manual_seed(2)
    cache = _build_cache(tmp_path, steps=4, batch=4, dim=16)
    form = _random_form(16, 3)
    m = _build_manifold(form[None], cache, K=16, k=20, chunk=1, steps=4, neighbours_top=0)
    assert (m.intensity >= 0).all()


def test_histogram_counts_cover_full_stream(tmp_path):
    """The h-histogram is built over every streamed token."""
    torch.manual_seed(3)
    steps, batch, dim = 4, 4, 8
    cache = _build_cache(tmp_path, steps, batch, dim)
    forms = torch.stack([_random_form(dim, s) for s in (0, 1)])
    m = _build_manifold(forms, cache, K=dim, k=8, chunk=2, hist_bins=32, steps=steps,
                        neighbours_top=1)
    assert (m.hist_counts.sum(dim=-1) == steps * batch).all()


def test_h_accumulators_match_direct_sums(tmp_path):
    """`h_abs_sum`, `h_sq_sum`, `n_tokens` drive the Hoyer density — must match
    a direct computation on the full streamed activation tensor."""
    torch.manual_seed(5)
    steps, batch, dim = 4, 4, 12
    cache = _build_cache(tmp_path, steps, batch, dim)
    forms = torch.stack([_random_form(dim, s) for s in (0, 1, 2)])
    m = _build_manifold(forms, cache, K=dim, k=8, chunk=2, steps=steps, neighbours_top=2)

    acts = _read_acts(tmp_path, batch, steps)
    h_full = einsum(acts, forms, acts, "n a, m a c, n c -> n m")
    expected_abs = h_full.abs().sum(0)
    expected_sq = h_full.square().sum(0)

    assert m.n_tokens == steps * batch
    assert torch.allclose(m.h_abs_sum, expected_abs, atol=1e-3)
    assert torch.allclose(m.h_sq_sum, expected_sq, atol=1e-3)


def test_density_formula_recovers_known_cases(tmp_path):
    """Hoyer density (||h||₁/||h||₂ − 1)/(√n − 1): sparse → 0, uniform → 1."""
    n = 1024
    sparse = torch.zeros(n); sparse[0] = 5.0
    uniform = torch.ones(n)
    half = torch.cat([torch.ones(n // 2), torch.zeros(n // 2)])

    def density(h):
        ratio = h.abs().sum() / h.square().sum().sqrt().clamp_min(1e-10)
        return ((ratio - 1) / (n**0.5 - 1)).clamp(0, 1).item()

    assert density(sparse) < 1e-3
    assert abs(density(uniform) - 1.0) < 1e-3
    assert 0.69 < density(half) < 0.73


def test_neighbours_excludes_self_and_returns_k(tmp_path):
    """`nbr_idx`, `nbr_cos` precomputed in __init__: shape (m, top), no self."""
    torch.manual_seed(4)
    cache = _build_cache(tmp_path, steps=2, batch=4, dim=12)
    forms = torch.stack([_random_form(12, s) for s in range(5)])
    m = _build_manifold(forms, cache, K=12, k=8, chunk=2, steps=2, neighbours_top=3)
    assert m.nbr_idx.shape == (5, 3) and m.nbr_cos.shape == (5, 3)
    for i in range(5):
        assert i not in m.nbr_idx[i].tolist()

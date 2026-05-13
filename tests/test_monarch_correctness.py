"""MonarchComposite correctness against dense math at fp64.

Covers:
* **Paper-formula match**: an independent triple-nested-loop computation of
  ``y[(c, d)] = Σ_{a, b} L[c, d, b] · R[b, c, a] · x[(b, a)]`` (paper Def 3.1)
  is the reference for both ``materialize()`` and the TN. Without this, the
  rest of the suite only verifies that the TN agrees with ``materialize()`` —
  a systematic parameterisation error would be invisible (this exact trap
  shipped in a previous version of the file).
* All three loss terms (``target``, ``cross``, ``recon_sq``) match a manual dense
  reference computed from materialised weights.
* Non-square inner dims (so size-equality can't mask wiring bugs).
* Production shape (1024, 16384, 8192) at batch=1, fp64.
* ``n_factors=2`` (MM*-like chain) — the math composes via ``W = M_post · M_main``.
"""
import pytest
import quimb.tensor as qtn
import torch

from autoencoders import Autoencoder
from autoencoders.monarch import _Monarch, _MonarchChain, _x_leaf, _h_leaf


def _paper_monarch_formula(M, x):
    """Brute-force reference for paper's monarch:
    ``y[(c, d)] = Σ_{a, b} L[c, d, b] · R[b, c, a] · x[(b, a)]``.
    Quadruply-nested loop — slow on purpose, no shared internal state with
    ``_Monarch.{tensors,materialize}``."""
    L = M.L.view(M.m_c, M.m_d, M.m_b)
    R = M.R.view(M.m_b, M.m_c, M.m_a)
    x_2d = x.view(M.m_b, M.m_a)
    y = torch.zeros(M.m_c, M.m_d, dtype=x.dtype)
    for c in range(M.m_c):
        for d in range(M.m_d):
            for a in range(M.m_a):
                for b in range(M.m_b):
                    y[c, d] += L[c, d, b] * R[b, c, a] * x_2d[b, a]
    return y.reshape(-1)                                                     # c-outer flat


def test_monarch_matches_paper_formula_fp64():
    """``_Monarch.materialize()`` and the TN must both match the brute-force
    paper formula. This is the only test in this file that doesn't share
    internal state with the production code path."""
    torch.manual_seed(0)
    M = _Monarch(m_a=4, m_b=3, m_c=2, m_d=11).double()
    x = torch.randn(M.m_b * M.m_a, dtype=torch.float64)
    y_ref = _paper_monarch_formula(M, x)

    y_mat = M.materialize() @ x
    assert torch.allclose(y_mat, y_ref, atol=1e-12), \
        f"materialize() does not implement paper's monarch; max diff = {(y_mat - y_ref).abs().max():.2e}"

    tn = qtn.TensorNetwork([
        _x_leaf(x.unsqueeze(0), in_b="in_b", in_a="in_a", m_b=M.m_b, m_a=M.m_a),
        *M.tensors(in_b="in_b", in_a="in_a", out_c="out_c", out_d="out_d"),
    ])
    y_tn = tn.contract(optimize="auto-hq",
                       output_inds=("batch", "out_c", "out_d")).data.reshape(-1)
    assert torch.allclose(y_tn, y_ref, atol=1e-12), \
        f"TN does not implement paper's monarch; max diff = {(y_tn - y_ref).abs().max():.2e}"


def _dense_loss_terms(W_L, W_R, W_D, x):
    """Reference: ``(target, cross, recon_sq)`` from materialized dense matrices.

    ``recon[batch, α, β] = Σ_j (D^T h)[j] L[j, α] R[j, β]`` constructed explicitly
    (avoids the d_h × d_h Gram). ``recon_sq = ‖recon‖²_F`` per batch.
    """
    h = (W_D @ ((W_L @ x.T) * (W_R @ x.T))).T                                # (batch, d_l)
    g = h @ W_D                                                              # (batch, d_h)
    recon = (W_L.T * g[:, None, :]) @ W_R                                    # (batch, d_m, d_m)
    return (
        x.pow(2).sum(-1).pow(2),                                             # target = ‖x‖⁴
        h.pow(2).sum(-1),                                                    # cross  = ‖h‖²
        recon.pow(2).sum(dim=(-2, -1)),                                      # recon_sq = ‖B(h)‖²_F
    )


# ── all three terms via a fresh TN at non-square dims ───────────────────────────
@pytest.mark.parametrize("m_b_L,m_d_L,m_c_D,m_d_D", [
    (3, 7, 2, 11),                                                           # all distinct
    (8, 8, 4, 8),                                                            # half-square
])
def test_loss_terms_match_dense_fp64(m_b_L, m_d_L, m_c_D, m_d_D):
    torch.manual_seed(0)
    m_a_L, m_c_L = 4, 5
    # D's input split must match L's output split exactly.
    m_a_D, m_b_D = m_d_L, m_c_L

    L = _Monarch(m_a_L, m_b_L, m_c_L, m_d_L).double()
    R = _Monarch(m_a_L, m_b_L, m_c_L, m_d_L).double()
    D = _Monarch(m_a_D, m_b_D, m_c_D, m_d_D).double()
    W_L, W_R, W_D = L.materialize(), R.materialize(), D.materialize()
    d_m = m_b_L * m_a_L

    x = torch.randn(2, d_m, dtype=torch.float64)
    target_d, cross_d, recon_sq_d = _dense_loss_terms(W_L, W_R, W_D, x)

    encode_tn = qtn.TensorNetwork([
        _x_leaf(x, in_b="L:in:b", in_a="L:in:a", m_b=m_b_L, m_a=m_a_L),
        _x_leaf(x, in_b="R:in:b", in_a="R:in:a", m_b=m_b_L, m_a=m_a_L),
        *L.tensors(in_b="L:in:b", in_a="L:in:a", out_c="j:c", out_d="j:d"),
        *R.tensors(in_b="R:in:b", in_a="R:in:a", out_c="j:c", out_d="j:d"),
        *D.tensors(in_b="j:c",    in_a="j:d",    out_c="k:c", out_d="k:d"),
    ])
    latent = encode_tn.contract(optimize="auto-hq",
                                output_inds=("batch", "k:c", "k:d")).data.flatten(start_dim=1)

    recon_sq_tn = qtn.TensorNetwork([
        _h_leaf(latent, in_b="ka:c", in_a="ka:d", m_b=m_c_D, m_a=m_d_D),
        *D.tensors(in_b="ja:c", in_a="ja:d", out_c="ka:c", out_d="ka:d"),
        *L.tensors(in_b="row:b", in_a="row:a", out_c="ja:c", out_d="ja:d"),
        *R.tensors(in_b="col:b", in_a="col:a", out_c="ja:c", out_d="ja:d"),
        *L.tensors(in_b="row:b", in_a="row:a", out_c="jb:c", out_d="jb:d"),
        *R.tensors(in_b="col:b", in_a="col:a", out_c="jb:c", out_d="jb:d"),
        *D.tensors(in_b="jb:c", in_a="jb:d", out_c="kb:c", out_d="kb:d"),
        _h_leaf(latent, in_b="kb:c", in_a="kb:d", m_b=m_c_D, m_a=m_d_D),
    ])
    recon_sq_t = recon_sq_tn.contract(optimize="auto-hq", output_inds=("batch",)).data
    target_t = x.pow(2).sum(-1).pow(2)
    cross_t  = latent.pow(2).sum(-1)

    assert torch.allclose(target_t,   target_d,   atol=1e-12), "target mismatch"
    assert torch.allclose(cross_t,    cross_d,    atol=1e-12, rtol=1e-12), "cross mismatch"
    assert torch.allclose(recon_sq_t, recon_sq_d, atol=1e-12, rtol=1e-12), "recon_sq mismatch"


# ── production shape, all loss terms via the actual MonarchComposite class ──────
def test_production_loss_terms_match_dense_fp64():
    torch.manual_seed(0)
    mono = Autoencoder.from_config('monarch', d_model=1024,
                                   d_hidden=16384, d_latent=8192).double()
    W_L = mono.left .materialize()
    W_R = mono.right.materialize()
    W_D = mono.down .materialize()

    x = torch.randn(1, 1024, dtype=torch.float64)
    target_d, cross_d, recon_sq_d = _dense_loss_terms(W_L, W_R, W_D, x)

    with torch.no_grad():
        latent = mono.encode(x)
        recon_sq_t, cross_t, target_t = mono.reconstruction(latent, x)

    assert torch.allclose(target_t, target_d, atol=1e-12)
    assert ((cross_t - cross_d).abs() / cross_d.abs()).max() < 1e-12
    assert ((recon_sq_t - recon_sq_d).abs() / recon_sq_d.abs()).max() < 1e-10


# ── n_factors=2 chain composes correctly ────────────────────────────────────────
def test_n_factors_2_chain_matches_dense_fp64():
    torch.manual_seed(0)
    chain = _MonarchChain(m_a=4, m_b=3, m_c=2, m_d=11, n_factors=2).double()
    W_chain = chain.materialize()                                            # (d_out, d_in)
    assert W_chain.shape == (2 * 11, 3 * 4)

    # Manual reference: W_chain = M_post · M_main.
    W_main = chain.factors[0].materialize()
    W_post = chain.factors[1].materialize()
    assert torch.allclose(W_chain, W_post @ W_main, atol=1e-12)

    x = torch.randn(2, 3 * 4, dtype=torch.float64)
    y_dense = (W_chain @ x.T).T

    tn = qtn.TensorNetwork([
        _x_leaf(x, in_b="in:b", in_a="in:a", m_b=3, m_a=4),
        *chain.tensors(in_b="in:b", in_a="in:a", out_c="out:c", out_d="out:d", prefix="T"),
    ])
    y_tn = tn.contract(optimize="auto-hq", output_inds=("batch", "out:c", "out:d")).data.flatten(start_dim=1)
    assert torch.allclose(y_tn, y_dense, atol=1e-12)


# ── liveness: full forward + backward at production dims (fp32) ─────────────────
def test_loss_finite_and_grads_at_production():
    torch.manual_seed(0)
    ae = Autoencoder.from_config('monarch', d_model=1024,
                                 d_hidden=16384, d_latent=8192)
    x = torch.randn(8, 1024)
    loss, m = ae.loss_fn(x, torch.tensor(0.5))
    assert torch.isfinite(loss).all()
    assert torch.isfinite(m["mse"]).all()
    loss.backward()
    for p in ae.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), \
            f"bad grad on {tuple(p.shape)}"

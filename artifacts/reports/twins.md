# Twin pairs in Mixed-AE: diagnosis and a single regulariser

## Phenomenon

12 % of `D`'s 8192 rows form perfect twin pairs (`cos(D[k,:], D[k',:]) = ±1`), sign-balanced 1:1, ~8× smaller in norm than non-twin rows, persistent across 8× longer training. The existing `*-bsweep` and `*-hsweep` checkpoints isolate the cause:

| d_composites | twin % | | hoyer | twin % |
|---:|---:|---|---:|---:|
| 2048 (b=2) | 1.2 % | | 0 | 0.0 % |
| 4096 (b=4) | 7.8 % | | 0.1 | 0.1 % |
| 8192 (b=8) | 12.0 % | | 0.3 | 12.8 % |
| 16384 (b=16) | 16.5 % | | 1.0 | 52.6 % |

Below `hoyer ≈ 0.1` twins are absent; above 0.3 they explode. Mechanism: Hoyer's `density(h_k + o_k)` is minimised when `h_k` is sparse-across-batch, achieved by collapsing `D[k,:]` toward a single feature; random-sign init then yields ±-paired clusters on hot features. Competing hypotheses (Muon spectral floor, CPD gauge, learnable offset) all predict twin rates independent of `hoyer`, falsified by the sweep.

The cure must act on something more invariant than a `D` row — `(L, R, D)` carries a continuous gauge `(l_j → α_j l_j, r_j → β_j r_j, D[k,j] → D[k,j]/(α_j β_j))` that fixes the bilinear forms `B_k = Σ_j D[k,j] · l_j r_jᵀ` but freely moves D-row cosines.

## The model is a bilinear frame

Two identities collapse the whole loss onto `K` and `h`. First, `recon = Σ_k h_k B_k`:

```
‖recon‖²_F = Σ_{k,k'} h_k h_{k'} ⟨B_k, B_{k'}⟩ = h · K · hᵀ
K[k,k'] := ⟨B_k, B_{k'}⟩_F = ( D · ((LLᵀ) ⊙ (RRᵀ)) · Dᵀ )[k,k']
```

Second, the model's encoding `h = D f` happens to equal the projection of the target onto the basis:

```
h_k = (D f)_k = Σ_j D[k,j] · (l_j · x)(r_j · x) = ⟨B_k, xxᵀ⟩          (*)
```

— so encoder and decoder share the basis, and `⟨recon, xxᵀ⟩ = Σ_k h_k ⟨B_k, xxᵀ⟩ = ‖h‖²`. Putting it together:

```
‖recon − xxᵀ‖²_F = h K hᵀ − 2 ‖h‖² + ‖x‖⁴
```

`K` appears once, linearly; the cross term carries no `K`-dependence. The model is *its own dual frame* — `Σ_k ⟨B_k, xxᵀ⟩ B_k` reconstructs `xxᵀ` iff the frame constant is right.

`K` plays a double role: as the Gram of `{B_k}` (eigenvalue-side, where `tr(K)` and `tr(K²)` give the spectrum), and as the quadratic form whose value *is* the squared reconstruction (data-side). They are the same matrix. Computing it once via [`composite_kernel`](../../src/autoencoders/utils/functions.py) gives both recon and any function of frame geometry — `(h @ K * h).sum(-1)` is then a free byproduct.

## The penalty is the Parseval condition

Substitute `K = c · I_n` into the loss above:

```
‖recon − xxᵀ‖²_F = c ‖h‖² − 2 ‖h‖² + ‖x‖⁴ = (c − 2) ‖h‖² + ‖x‖⁴
```

At `c = 1` this is `‖x‖⁴ − ‖h‖²`, which equals zero iff `‖h‖² = ‖x‖⁴`. By identity `(*)`, `‖h‖² = Σ_k ⟨B_k, xxᵀ⟩²`. So perfect reconstruction holds iff

```
Σ_k ⟨B_k, xxᵀ⟩² = ‖xxᵀ‖²_F                  (Parseval)
```

— exactly the **tight-frame condition** for `{B_k}` covering the data subspace. `K = c · I_n` is *equivalent* to `{B_k}` being a tight frame; the penalty is asking for the necessary condition under which the model's own dual-frame reconstruction can be exact. Reconstruction loss handles the absolute scale `c`; the penalty handles uniformity.

The participation ratio measures distance from `K = c · I_n`:

```
penalty = 1 − PR(K) / n,       PR(K) = tr(K)² / tr(K²) ∈ [1, n],     penalty ∈ [0, 1 − 1/n]
```

Two scalar reductions on `K` (using `K = Kᵀ`, so `tr(K²) = ‖K‖²_F`). Decomposing with `m̄, σ²` the mean/variance of `K[k,k]` and `S = Σ_{k≠k'} K[k,k']²`:

```
penalty ≈ σ²/m̄²  +  S / (n · m̄²)
       =  CV²(composite masses)  +  (off-diag mass) / (n · m̄²)
```

The first term penalises mass concentration — Hoyer's "one composite dominates" sink. The second penalises off-diagonal alignment — twins. One gauge-invariant scalar, both effects, both flowing from the same departure-from-Parseval geometry.

Hoyer wants `h` sparse; the penalty wants `{B_k}` tight. Different objects: joint minimum is "few nonzero activations on a tight-frame basis", the regime where every fired composite reconstructs an independent rank-2 component of `xxᵀ`. **Worst case** is the upper bound: all mass on one composite gives `PR = 1`, `penalty = 1 − 1/n`.

## Result

At `penalty = 0.1` (matches `hoyer` weight class); `composite_kernel` adds ~25 % step overhead, fully shared between recon and penalty:

| | baseline (b=8) | `penalty = 0.1` |
|---:|---:|---:|
| twins (\|cos\|>0.99) | 979 | **0** |
| soft alignment (\|cos\|>0.9) | ~1500+ | **0** |
| MSE | ~0.5 | **0.397** |
| stable rank | 1273 | **1934** |
| nnz/row q50 | 8 | 13 |

Twins eliminated, MSE essentially unchanged, stable rank up ~50 %. The empirical signatures (zero twins, no satellite tail, doubled stable rank) are not direct optimisation targets — they are consequences of `K` becoming closer to a scaled identity.

Integrated into `Mixed` and `Combined` via `Config.penalty` (yaml default `0.1`, field default `0.0`); `MixedDecorr` removed. An earlier two-term variant (per-pair `cos²` + `−log` feature-mass barrier) made concentration *worse* and was discarded — the operator-side single term subsumes both signals.

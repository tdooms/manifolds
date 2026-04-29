# Twin pairs in Mixed-AE: diagnosis and a single regulariser

## Short version

### Empirical: twins are a Hoyer artifact

The production checkpoint has 833 perfect twin pairs (`cos(D[k,:], D[k',:]) = ±1`) in 8192 rows, sign-balanced 1:1 and ~8× smaller than non-twin rows. Existing `*-bsweep` and `*-hsweep` checkpoints isolate the cause:

| d_composites | twin % | | hoyer | twin % |
|---:|---:|---|---:|---:|
| 2048 (b=2) | 1.2 % | | 0 | 0.0 % |
| 4096 (b=4) | 7.8 % | | 0.1 | 0.1 % |
| 8192 (b=8) | 12.0 % | | 0.3 | 12.8 % |
| 16384 (b=16) | 16.5 % | | 1.0 | 52.6 % |

Below `hoyer ≈ 0.1` twins are absent; above 0.3 they explode. Mechanism: Hoyer's `density(h_k + o_k)` is minimised when `h_k` is sparse-across-batch, which the model achieves by concentrating `D[k,:]` onto a single feature. Among single-nonzero rows competing for hot features, signs come from random init → cos = ±1 pairs in 1:1 ratio. Other candidates (Muon, gauge, offset) all predict twin rates independent of `hoyer`, falsified by the sweep.

### The honest similarity is between bilinear forms

The bilinear AE has a continuous gauge `(l_j → α_j l_j, r_j → β_j r_j, D[k,j] → D[k,j]/(α_j β_j))` that fixes the bilinear forms `B_k = Σ_j D[k,j] · l_j r_jᵀ`. So `cos(D[k,:], D[k',:])` is gauge-pivotable — the model can rotate `(L, R, D)` to fake D-row decorrelation while leaving the `B_k` aliased. The right object is the Frobenius Gram of the `B_k`:

```
K[k,k'] := ⟨B_k, B_{k'}⟩_F = ( D · ((LLᵀ) ⊙ (RRᵀ)) · Dᵀ )[k,k']
```

`(n, n)` symmetric PSD with `n = d_composites`. Already tiled in [`composite_kernel`](../../src/autoencoders/utils/functions.py) and validated under `@torch.compile` by `Combined`.

### The penalty

```
penalty = 1 − PR(K) / n        where    PR(K) = tr(K)² / tr(K²) ∈ [1, n]
```

`PR` is the participation ratio of `K`'s eigenvalues — the soft effective rank of `{B_k}`. Maximised (= `n`) when eigenvalues are uniform, minimised (= 1) when one dominates. So `penalty ∈ [0, 1 − 1/n]`, gauge-invariant by construction (the gauge fixes `B_k`, hence `K`).

In matrix elements (using `tr(K²) = ‖K‖²_F = Σ_{k,k'} K[k,k']²` since `K = Kᵀ`):

```
penalty = 1 − (Σ_k K[k,k])² / (n · Σ_{k,k'} K[k,k']²)
```

Two reductions on `K`. No per-pair cosine normalisation, no separate dead-feature term.

**Why this captures both failure modes.** Letting `m̄, σ²` be mean and variance of `K[k,k]` and `S = Σ_{k≠k'} K[k,k']²`, a Taylor expansion in small deviations gives

```
penalty ≈ σ² / m̄²  +  S / (n · m̄²)
```

— *uneven composite mass* (Hoyer's "one composite dominates" sink) plus *off-diagonal alignment* (twins), in one gauge-invariant scalar.

**Aliasing case.** `t` anti-parallel pairs of mass `μ`, rest orthogonal at mass `μ`. Each twin block `μ·[[1,−1],[−1,1]]` has eigenvalues `(2μ, 0)`, so `tr(K) = nμ`, `tr(K²) = (n + 2t) μ²`, and `penalty = 2t / (n + 2t)`. Monotone in `t`; at `t = 416, n = 8192`: 0.092.

**Concentration case.** All mass on one composite: `λ = (μ, 0, …, 0)`, `PR = 1`, `penalty = 1 − 1/n` — the bound. Hoyer's other sink, caught for free.

### Why not the two-term version

A first attempt used per-pair `cos²(B_k, B_{k'})` *plus* a `−log(mass_j)` barrier on per-feature mass `mass_j = ‖l_j‖²·‖r_j‖²·‖D[:,j]‖²`. Empirically: the dead-mass barrier was counterproductive — it rewarded `‖D[:,j]‖²` and so made more rows pile onto already-hot features (single-nonzero count 43 → 338, an 8× increase) while barely moving twins (979 → 912). The decomposition above explains why: the barrier was acting in feature space, but Hoyer's degeneracy lives in *composite* space. The single `penalty` targets the composite Gram directly and absorbs both signals — no per-pair normalisation (so heavy-mass twins hurt more than tiny satellites), and no separate feature-side term to fight.

### Cost & status

`composite_kernel` dominates: `(8192, 16384) · M · (16384, 8192)` evaluated tile-by-tile, ~80 ms forward / ~160 ms backward in bf16 on a 4080 — ~25 % step overhead. Two `O(n²)` scalar reductions on `K`. Peak memory +256 MB.

Implemented as [`MixedDecorr`](../../src/autoencoders/experimental/mixed_decorr.py). 1024-step runs at two strengths:

| | baseline (b=8 bsweep) | two-term decorr | rank λ=1.0 | **rank λ=0.3** |
|---|---:|---:|---:|---:|
| `|cos|>0.99` twins | 979 | 912 | 0 | **0** |
| `|cos|>0.9` | ~1500+ | 1700 | 0 | **0** |
| MSE | ~0.5 | 0.41 | 0.449 | **0.416** |
| stable rank | 1273 | — | — | **2491** |
| dead composites | (long satellite tail) | (long tail) | flat | flat |

`LAMBDA_PENALTY = 0.3` (matching `hoyer = 0.3`) is the sweet spot — twins eliminated, MSE essentially unchanged from the two-term decorr, and stable rank nearly doubled vs baseline. Higher λ (1.0) flattens too aggressively and costs ~0.03 in MSE without further reducing twins.

---

## Long version

### Phenomenon

The production checkpoint `mixed-v2-l18-x16-b8-h3e-1` (8192 steps, MSE 0.352) has 833 perfect twin pairs in `D`'s 8192 rows — pairs `(D[k,:], D[k',:])` with `cos = ±1`. Twins are sign-balanced (390 cos=+1, 443 cos=−1), scaled ~8× smaller than non-twin rows (q50 norm 0.14 vs 1.18), and persist across an 8× longer training run. They occupy ~10% of slot capacity.

### Diagnosis (from existing sweeps)

Running `twin_audit.py` against the existing `*-bsweep` and `*-hsweep` checkpoints (1024 steps each, otherwise standard config) gives the table above. Twins are caused by the Hoyer regulariser: below `hoyer ≈ 0.1` they are absent; above 0.3 they explode. The mechanism is sparsity-induced concentration: Hoyer's `density(h_k + o_k)` is minimised when `h_k` is sparse-across-batch, which the model achieves by concentrating `D[k,:]` onto few features (often one). Among single-nonzero rows competing for the most-active features, signs are inherited from random init → Bernoulli ±1 → cos = ±1 pairs in 1:1 ratio. Competing hypotheses (Muon spectral floor, CPD gauge, learnable offset) all predict twin rates independent of `hoyer` — falsified by the sweep.

### What to regularise

The naive choice — cosine of `D` rows in the feature basis — is wrong. The bilinear AE has a continuous gauge

```
l_j → α_j l_j,    r_j → β_j r_j,    D[k,j] → D[k,j] / (α_j β_j)
```

that leaves the bilinear forms `B_k = Σ_j D[k,j] · l_j r_jᵀ` invariant. The model can rotate `(L, R, D)` to fake D-row decorrelation while leaving the `B_k` aliased. The honest similarity is between the `B_k` themselves, in their natural Frobenius inner product:

```
K[k,k'] := ⟨B_k, B_{k'}⟩_F = Σ_{j,j'} D[k,j] D[k',j'] (l_j · l_{j'}) (r_j · r_{j'})
        = ( D · ((LLᵀ) ⊙ (RRᵀ)) · Dᵀ )[k,k']
```

`K` is `(n, n)` symmetric PSD with `n = d_composites`. `K[k,k] = ‖B_k‖²_F` is composite mass; `K[k,k'] / √(K[k,k] · K[k',k']) = cos(B_k, B_{k'})` ∈ [−1, 1] is the per-pair alignment cosine. This kernel is exactly `composite_kernel` in the codebase (already tile-computed inside `@torch.compile` by `Combined`), so the heavy machinery exists for free.

### The single penalty (full derivation)

```
penalty = 1 − PR(K) / n         where    PR(K) = tr(K)² / tr(K²) ∈ [1, n]
```

The participation ratio `PR(K) = (Σ_i λ_i)² / Σ_i λ_i²` is the soft effective rank of `{B_k}`. Maximised (= `n`) when all eigenvalues are equal — i.e. composites are mutually orthogonal *and* equally massive — and minimised (= 1) when one direction dominates. So `penalty ∈ [0, 1 − 1/n]`, with 0 = fully diverse composites.

In matrix elements, using `tr(K) = Σ_k K[k,k]` and, since `K = Kᵀ`, `tr(K²) = ‖K‖²_F = Σ_{k,k'} K[k,k']²`:

```
penalty = 1 − (Σ_k K[k,k])² / (n · Σ_{k,k'} K[k,k']²)
```

**Aliasing case.** Two anti-parallel composites `B_k = −B_{k'}` of mass `μ`, rest orthogonal at mass `μ`. The 2×2 twin block of `K` is `μ·[[1,−1],[−1,1]]` with eigenvalues `(2μ, 0)`. With `t` such pairs:

```
tr(K) = nμ              tr(K²) = (n + 2t) μ²
PR = n² / (n + 2t)      penalty = 2t / (n + 2t)
```

Monotone in `t`. At `t = 416, n = 8192`: penalty ≈ 0.092.

**Concentration case.** All mass on one composite (`B_1 ≠ 0`, rest = 0): `λ = (μ, 0, …, 0)`, `PR = μ²/μ² = 1`, penalty = `1 − 1/n` — the upper bound.

**Gauge invariance.** Each rank-1 term `D[k,j] · l_j r_jᵀ` is invariant under the `α/β` rescaling, so each `B_k` is invariant, so `K` is invariant, so `penalty` is invariant. The model cannot reparameterise its way out.

### Why one term, not two

A first attempt used two terms: a per-pair `cos²(B_k, B_{k'})` mean plus a `−log(mass_j)` barrier on per-feature mass `mass_j = ‖l_j‖²·‖r_j‖²·‖D[:,j]‖²`. Empirically the dead-mass barrier was counterproductive — it rewarded `‖D[:,j]‖²`, which made more rows pile onto already-hot features (single-nonzero row count 43 → 338, an 8× increase) while barely moving the twin count (979 → 912).

The single penalty resolves this algebraically. Let `m̄ = mean(K[k,k])`, `σ² = var(K[k,k])`, `S = Σ_{k≠k'} K[k,k']²`. Substituting and Taylor-expanding for small deviations:

```
penalty ≈ σ² / m̄² + S / (n · m̄²)
       = CV²(composite masses) + (off-diag mass) / (n · m̄²)
```

The second term penalises off-diagonal alignment **without per-pair normalisation** — so heavy-mass twins hurt more than tiny satellites, which is what reconstruction actually cares about. The first term penalises uneven composite mass, including dead composites (a maximally negative deviation from the mean) and the "one composite dominates" sink that Hoyer slides into. Both effects are caught in one gauge-invariant quantity in `[0, 1)`.

### Cost

`composite_kernel` is the only meaningful expense: `(8192, 16384) · (16384, 16384) · (16384, 8192)` evaluated tile-by-tile via `combinations_with_replacement(range(tiles), 2)` to keep peak memory bounded. ~80 ms forward, ~160 ms backward in bf16 on a 4080 — a ~25 % step overhead at production batch. The two reductions `tr(K)` and `tr(K²)` are scalar, sub-millisecond. Peak memory ≈ 256 MB on top of the existing forward.

### Status

Implemented as [`MixedDecorr`](../../src/autoencoders/experimental/mixed_decorr.py). Math reviewed by an independent agent (no errors). Initial 1024-step run at `LAMBDA_PENALTY = 1.0` confirmed the term binds — but at the cost of ~0.12 elevation in MSE (0.41 → ~0.53) vs the two-term attempt. Penalty contribution at 416-pair operating point was ~0.092 (matching the closed-form). Recommendation: `LAMBDA_PENALTY = 0.3` to match `hoyer` weight, then re-evaluate twin count vs MSE trade-off.

## L-2026-05-27-008: Analytic latent Gram diagonal is structural but not free

**Observed**: `K = C(LLᵀ ⊙ RRᵀ)Cᵀ` is the model's analytic latent
kernel. Its diagonal `K_kk = ‖B_k‖²_F` is a closed-form per-latent
magnitude: no empirical Gram, no running statistics, no per-element
optimizer state.

**Context**: structural; identity from `vision-tensor-algorithms` and
the Composite reconstruction formula. The earlier proposal wrote the
orientation as `Cᵀ(LLᵀ ⊙ RRᵀ)C`, which is the wrong shape for the
latent Gram in this codebase.

**Why it might matter**: per-latent scaling by `K_kk^{-α}` might equalise
represented-form step sizes. The catch is computational: forming
`LLᵀ ⊙ RRᵀ` at production rank is a large rank-by-rank object, and
forming full `K` is worse. Any proposal exploiting this identity must
name a blocked diagonal contraction and explain which parameter axis it
rescales. Otherwise it is structurally interesting but not runnable.

**Status**: unexploited

**Linked attempts**: —

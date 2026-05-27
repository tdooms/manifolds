## L-2026-05-27-006: Antipodal symmetry is already quotiented

**Observed**: `xxᵀ = (-x)(-x)ᵀ`, and the implemented Composite encoder
also satisfies `encode(x) = encode(-x)` because `(Lx) ⊙ (Rx)` is
unchanged when both factors flip sign. The loss and parameter gradients
are therefore already even in `x`.

**Context**: structural; verified against the code path in
`Autoencoder.loss_fn` and `Composite.encode`. This corrects the earlier
Phase-0.5 claim that the gradient contains a removable odd-in-`x` noise
component.

**Why it might matter**: any proposal that averages gradients at
`(x, -x)` is a doubled-compute no-op unless a future architecture adds
an odd path. The right use of this identity is as a diagnostic: gradients
at `x` and `-x` should match up to numerical noise. If they do not, the
model or loss broke sign blindness.

**Status**: exploited (the architecture already quotients antipodal input
sign)

**Linked attempts**: P-007 rejected pre-run

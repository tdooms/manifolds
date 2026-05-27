## L-2026-05-27-009: k-permutation symmetry creates landscape plateaus

**Observed**: the loss `‖xxᵀ - Σ_k h_k B_k‖²_F` is invariant under
any permutation `π` of the k index (with corresponding permutation
of C-rows and h-entries). The dictionary atoms come from a *set*,
not a sequence.

**Context**: structural; group-theoretic.

**Why it might matter**: the loss landscape has `d_latent!` equivalent
basins related by permutation. Saddle points connect them; gradient
flow can spend time navigating between basins. Random initialisation
breaks the symmetry but does so *non-uniformly* — different atoms
get different initial gradients per seed, so seed-to-seed variance
includes the contribution of which atom gets "the easy direction"
first. An optimizer that respects k-permutation equivariance (every
operation commutes with permutation of k) would have lower seed-to-
seed variance and might avoid the saddle navigation.

**Status**: unexploited (every existing optimizer happens to be
k-equivariant in its update rule, but the *initialisation* breaks
it; the saddle navigation cost is real)

**Linked attempts**: —

"""Per-composite Frobenius cross-Gram via tensor-network contraction. Building block
for paper-Frobenius (sum) and Hungarian-aligned (matched-trace) similarity metrics."""
import torch


@torch.no_grad()
def cross(a, b, *, ma: str = "a", mb: str = "b") -> torch.Tensor:
    """F[k, k'] = ⟨B_k_a, B_k'_b⟩_F as a (K_a, K_b) tensor."""
    return (a.network(ma) | b.network(mb)).contract(
        all, output_inds=[f"h:{ma}", f"h:{mb}"], optimize="auto-hq",
    ).data

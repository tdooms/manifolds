"""Shared evaluation helpers for figure modules: load any AE kind, compute MSE on a fixed
cache batch. Per-composite density for mixed-only figures is computed directly at the
call site via ``analysis.similarity`` or model-internal tensors.

The MSE path is intentionally kind-agnostic: it calls ``ae.loss_fn(x, 0)`` and reads
``metrics["train/mse"]`` so vanilla / topk / mixed / ordered all evaluate uniformly.
"""
import torch
from torch.backends import opt_einsum

from autoencoders import ACTIVATIONS, Autoencoder
from autoencoders.utils import Cache

opt_einsum.strategy = "auto-hq"

MODEL_NAME = "Qwen/Qwen3.5-0.8B"
LAYER = 18
HOOK = "mlp"
EVAL_TOKENS = 8192                                                          # one full training batch (32 × 256)


def get_eval_batch(*, model_name=MODEL_NAME, layer=LAYER, hook=HOOK,
                   batch_size=EVAL_TOKENS) -> torch.Tensor:
    """First batch from the canonical cache, on GPU in bf16. Same batch every call so all
    AEs in a sweep are evaluated on identical inputs."""
    base = model_name.lower().split("/")[-1]
    cache = Cache(ACTIVATIONS / f"{base}-l{layer:02d}-{hook}",
                  batch_size=batch_size, model_name=model_name, layer=layer, hook=hook)
    acts, *_ = next(iter(cache))
    return acts.cuda().bfloat16()


def load_ae(*, kind: str, expansion: int, bottleneck: int = 2, hoyer: float = 0.0,
            tag: str = "", layer: int = LAYER, k: int | None = None):
    """Canonicalised, ready-to-eval AE on GPU. Works for any registered ``kind``
    (``mixed``, ``vanilla``, ``ordered``, ``combined``, ``topk``). ``tag=""`` loads
    the un-tagged production save path; pass a single string for sweep variants."""
    ae = Autoencoder.load(
        MODEL_NAME, kind, layer=layer, expansion=expansion, bottleneck=bottleneck,
        hoyer=hoyer, tags=(tag,) if tag else (),
    ).cuda().bfloat16()
    ae.canonicalize()                                                       # no-op for kinds without D
    return ae


def load_mixed(*, expansion: int, bottleneck: int, hoyer: float, tag: str = "", layer: int = LAYER):
    """Convenience wrapper for the mixed kind."""
    return load_ae(kind="mixed", expansion=expansion, bottleneck=bottleneck,
                   hoyer=hoyer, tag=tag, layer=layer)


@torch.no_grad()
def eval_mse(ae, acts: torch.Tensor) -> float:
    """MSE via the AE's own ``loss_fn``. Kind-agnostic — works for mixed (quadratic
    per-token cosine-sim against ``xxᵀ``), vanilla (same), topk (linear ``‖x−recon‖²``).
    Pays a one-shot torch.compile per AE instance."""
    _, metrics = ae.loss_fn(acts, torch.tensor(0.0).cuda())
    return float(metrics["train/mse"])

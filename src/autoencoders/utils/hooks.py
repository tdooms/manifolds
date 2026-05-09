"""Hook helpers for capturing per-block residual activations from a HuggingFace model.

Two pieces:

* :func:`hook_module` resolves which ``nn.Module`` to attach the hook to (the layer's
  pre-block residual via ``layer`` itself, or the post-attention residual via ``layer.mlp``).
* :class:`Hooked` wraps the model: every ``model(...)`` call captures the hooked module's
  *input* tensor as ``hooked.activations``. ``cli/extract.py`` and ``cli/train.py`` (live
  mode) read from this single buffer per LLM batch.
"""


def hook_module(model, layer: int, target: str = "mlp"):
    """Resolve the AE's training hook point: ``"mlp"`` = input to ``layer.mlp`` (post-attn
    residual), ``"layer"`` = input to ``layer`` itself (pre-block residual).
    """
    block = model.model.layers[layer]
    return {"layer": block, "mlp": block.mlp}[target]


class Hooked:
    """Captures input activations of ``module`` on each ``model(...)`` call."""
    def __init__(self, model, module):
        self.device = model.device
        self.model = model
        self.activations = None
        module.register_forward_hook(
            lambda _mod, inputs, _out: setattr(self, "activations", inputs[0])
        )

    def __call__(self, *args, **kwargs):
        self.model(*args, **kwargs)
        return self.activations

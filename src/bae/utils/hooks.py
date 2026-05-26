"""Forward-hook capture of a layer's input tensor.

``Hooked(model, module)`` registers a forward hook on ``module``. After each
``hooked(...)`` call returns, ``hooked.activations`` holds the tensor that was passed
in to ``module``. Used by extract scripts to capture mid-network activations without
modifying the model.

The path to the hooked module (``model.model.layers[L].mlp`` for Llama-family,
``model.layer[L].mlp`` for DINOv3 ViT, etc.) is inlined at each extract script — the
indirection of a shared helper doesn't pull its weight at two call sites.
"""
from torch import Tensor


class Hooked:
    """Captures input activations of ``module`` on each ``model(...)`` call."""
    def __init__(self, model, module):
        self.device = model.device
        self.model = model
        self.activations: Tensor | None = None
        def capture(_mod, inputs, _out):
            self.activations = inputs[0]
        module.register_forward_hook(capture)

    def __call__(self, *args, **kwargs) -> Tensor:
        self.model(*args, **kwargs)
        assert self.activations is not None, "forward hook didn't fire"
        return self.activations

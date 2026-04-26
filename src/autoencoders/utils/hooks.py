def hook_module(model, layer: int, target: str = "mlp"):
    """Resolve the sub-module matching the AE's training hook point.

    - ``"mlp"``:   input to ``layer.mlp`` (post-attention-normed residual stream).
    - ``"layer"``: input to ``layer`` itself (raw pre-block residual stream).

    Defaults to ``"mlp"`` — matches the canonical training config and the manifest
    written by ``CachedSampler``. Hooking the wrong sub-module feeds the AE a
    different signal than it was trained on; the AE only centers (``x − μ``), so
    a per-channel mismatch in scale is not absorbed by preprocessing.
    """
    block = model.model.layers[layer]
    return {"layer": block, "mlp": block.mlp}[target]


class Hooked:
    """Captures the input activations of ``module`` while running ``model(...)``."""
    def __init__(self, model, module):
        self.device = model.device
        self.dtype = model.dtype
        self.model = model
        self.module = module

    def __call__(self, *args, output=False, **kwargs):
        handle = self.module.register_forward_hook(
            lambda _mod, inputs, _out: setattr(self, "activations", inputs[0])
        )
        result = self.model(*args, **kwargs)
        handle.remove()
        acts, self.activations = self.activations, None
        return (result, acts) if output else acts

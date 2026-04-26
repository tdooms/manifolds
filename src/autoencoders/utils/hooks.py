class Input:
    def __init__(self, inner):
        self.inner = inner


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
    """Pulls activations from `Input(module)` while running `model(...)`."""
    def __init__(self, model, module):
        self.device = model.device
        self.dtype = model.dtype
        self.model = model
        self.module = module

    def hook(self, module):
        def cache(_module, inputs, _output):
            self.activations = inputs[0]
        return module.inner.register_forward_hook(cache)

    def __call__(self, *args, output=False, **kwargs):
        handle = self.hook(self.module)
        result = self.model(*args, **kwargs)
        handle.remove()
        acts, self.activations = self.activations, None
        return (result, acts) if output else acts

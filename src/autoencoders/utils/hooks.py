def hook_module(model, layer: int, target: str = "mlp"):
    """Resolve the sub-module matching the AE's training hook point.

    - ``"mlp"``:   input to ``layer.mlp`` (post-attention-normed residual stream).
    - ``"layer"``: input to ``layer`` itself (raw pre-block residual stream).

    Defaults to ``"mlp"`` — matches the canonical training config and the manifest
    written by ``Cache``. Hooking the wrong sub-module feeds the AE a
    different signal than it was trained on; the AE only centers (``x − μ``), so
    a per-channel mismatch in scale is not absorbed by preprocessing.
    """
    block = model.model.layers[layer]
    return {"layer": block, "mlp": block.mlp}[target]


class Hooked:
    """Captures input activations of ``module`` while running ``model(...)``.

    The forward hook is registered once at construction and stays live for the
    object's lifetime — calling ``hooked(...)`` runs the model and returns the
    most recently captured activations.
    """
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

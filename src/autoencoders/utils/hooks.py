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

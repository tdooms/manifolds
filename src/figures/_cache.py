"""Cache layer for the two-stage figure pipeline.

Each figure module exports::

    def compute() -> dict[str, pd.DataFrame | torch.Tensor | dict[str, torch.Tensor] | Any]:
        ...                                  # heavy computation
    def render(data: dict) -> plotly.Figure:
        ...                                  # cheap, deterministic

`save` writes one file per dict entry, routing by value type:
    - ``pd.DataFrame``                  → ``<key>.feather``
    - ``torch.Tensor``                  → ``<key>.safetensors``  (single-tensor file)
    - ``dict[str, torch.Tensor]``       → ``<key>.safetensors``  (multi-tensor file)
    - anything else                     → ``<key>.json``

`load` reads the directory back into the same dict shape.
"""
import json
import pathlib
from typing import Any

import pandas as pd
import torch
from safetensors.torch import load_file, save_file


def _is_tensor_dict(v: Any) -> bool:
    return isinstance(v, dict) and v and all(isinstance(t, torch.Tensor) for t in v.values())


def save(data: dict[str, Any], path: pathlib.Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    for key, value in data.items():
        if isinstance(value, pd.DataFrame):
            value.to_feather(path / f"{key}.feather")
        elif isinstance(value, torch.Tensor):
            save_file({key: value.contiguous().cpu()}, path / f"{key}.safetensors")
        elif _is_tensor_dict(value):
            save_file({k: v.contiguous().cpu() for k, v in value.items()}, path / f"{key}.safetensors")
        else:
            (path / f"{key}.json").write_text(json.dumps(value))


def load(path: pathlib.Path) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for f in sorted(path.iterdir()):
        if f.suffix == ".feather":
            out[f.stem] = pd.read_feather(f)
        elif f.suffix == ".safetensors":
            tensors = load_file(f)
            out[f.stem] = tensors[f.stem] if list(tensors.keys()) == [f.stem] else tensors
        elif f.suffix == ".json":
            out[f.stem] = json.loads(f.read_text())
    return out

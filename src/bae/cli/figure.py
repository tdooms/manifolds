"""Two-stage figure pipeline. Each figure module under :mod:`bae.figures` exports
``prepare(cache_dir)`` (GPU-side; writes feathers/safetensors) and ``plot(cache_dir)``
(GPU-free; reads files, returns ``go.Figure``). This CLI dispatches one or both.

    uv run figure list
    uv run figure prepare similarity layers
    uv run figure plot similarity                # writes pdf + png to artifacts/paper/figures/
    uv run figure all similarity                 # prepare then plot
"""
import argparse

import torch

from bae import figures


def _list() -> None:
    print("\n".join(figures.FIGURES))


def _run(name: str, phase: str) -> None:
    prepare, plot = figures.FIGURES[name]
    cache_dir = figures.CACHE / name
    if phase in ("prepare", "all"):
        prepare(cache_dir)
        print(f"prepared {cache_dir}")
    if phase in ("plot", "all"):
        fig = plot(cache_dir)
        for ext in figures.FORMATS:
            out_dir = figures.FIGS / ext
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"{name}.{ext}"
            fig.write_image(path, scale=1)                                  # logical pixels — paper uses PDF
            print(f"wrote {path}")


def main() -> None:
    torch.set_grad_enabled(False)
    p = argparse.ArgumentParser(prog="figure", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", choices=("list", "prepare", "plot", "all"),
                   help="``list``: print available figures. ``prepare`` / ``plot`` / ``all``: run on ``names``.")
    p.add_argument("names", nargs="*", help="figure names (required unless phase=list) — see `figure list`")
    args = p.parse_args()

    if args.phase == "list":
        _list()
        return
    assert args.names, f"phase={args.phase!r} requires at least one figure name"
    for name in args.names:
        _run(name, args.phase)


if __name__ == "__main__":
    main()

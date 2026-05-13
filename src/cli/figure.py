"""Two-stage figure pipeline. Each figure module under :mod:`figures` exports
``prepare(cache_dir)`` (GPU-side; writes feathers/safetensors) and ``plot(cache_dir)``
(GPU-free; reads files, returns ``go.Figure``). This CLI dispatches one or both.

    uv run figure --list
    uv run figure prepare similarity layers
    uv run figure plot similarity                # writes pdf + png to artifacts/paper/figures/
    uv run figure all similarity                 # prepare then plot
"""
import argparse
import importlib

import figures


def main() -> None:
    p = argparse.ArgumentParser(prog="figure", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("phase", nargs="?", choices=("prepare", "plot", "all"))
    p.add_argument("names", nargs="*", help="figure modules under figures.*")
    p.add_argument("--list", action="store_true", help="list available figures and exit")
    args = p.parse_args()

    if args.list or not args.phase:
        print("\n".join(figures.FIGURES))
        return

    for name in args.names:
        mod = importlib.import_module(f"figures.{name}")
        cache_dir = figures.CACHE / name
        if args.phase in ("prepare", "all"):
            mod.prepare(cache_dir)
            print(f"prepared {cache_dir}")
        if args.phase in ("plot", "all"):
            fig = mod.plot(cache_dir)
            for ext in figures.FORMATS:
                out_dir = figures.FIGS / ext
                out_dir.mkdir(parents=True, exist_ok=True)
                path = out_dir / f"{name}.{ext}"
                # PNGs stay at logical pixels — paper uses PDF; >2000px crashes the IDE preview.
                fig.write_image(path, scale=1)
                print(f"wrote {path}")


if __name__ == "__main__":
    main()

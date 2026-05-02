"""Render a figure from its cache. GPU-free: each module's ``plot(cache_dir)`` reads
files written by ``prepare`` and returns a ``go.Figure``.

    uv run plot --list
    uv run plot similarity
"""
import argparse
import importlib

import figures


def main() -> None:
    p = argparse.ArgumentParser(prog="plot", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?", help="figure module under figures.*")
    p.add_argument("--list", action="store_true", help="list available figures and exit")
    args = p.parse_args()

    if args.list or not args.name:
        print("\n".join(figures.FIGURES))
        return

    mod = importlib.import_module(f"figures.{args.name}")
    fig = mod.plot(figures.CACHE / args.name)
    for ext in figures.FORMATS:
        out_dir = figures.FIGS / ext
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{args.name}.{ext}"
        # PNGs stay at logical pixels — paper uses PDF; >2000px crashes the IDE preview.
        fig.write_image(path, scale=1)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

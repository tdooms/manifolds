"""Run a figure's GPU-side ``prepare(cache_dir)`` step. Each figure module owns the
filenames it writes; this CLI just dispatches.

    uv run prepare --list
    uv run prepare similarity
    uv run prepare similarity layers pareto
"""
import argparse
import importlib

import figures


def main() -> None:
    p = argparse.ArgumentParser(prog="prepare", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="figure modules under figures.*")
    p.add_argument("--list", action="store_true", help="list available figures and exit")
    args = p.parse_args()

    if args.list or not args.names:
        print("\n".join(figures.FIGURES))
        return

    for name in args.names:
        mod = importlib.import_module(f"figures.{name}")
        cache_dir = figures.CACHE / name
        mod.prepare(cache_dir)
        print(f"prepared {cache_dir}")


if __name__ == "__main__":
    main()

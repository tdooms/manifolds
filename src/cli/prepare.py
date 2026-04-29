"""Run a figure module's ``compute()`` and write the result to ``artifacts/figures/cache/<name>``.

This is the GPU-side half of the figure pipeline. The cache directory is the strict
data bottleneck: ``prepare`` writes it, ``plot`` reads it. Re-running ``prepare`` is
the only thing that touches the GPU; ``plot`` is pure-render and reproducible from
cache alone.

    uv run prepare --list           # enumerate available figures
    uv run prepare similarity        # (re)compute the similarity panel data
    uv run prepare manifolds circles # multiple at once
"""
import argparse
import importlib
import pkgutil

import figures
from figures import _cache

from cli.plot import CACHE                                                  # single source of truth for paths


def _available() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(figures.__path__) if not m.name.startswith("_"))


def main() -> None:
    p = argparse.ArgumentParser(prog="prepare", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("names", nargs="*", help="figure modules under figures.*")
    p.add_argument("--list", action="store_true", help="list available figures and exit")
    args = p.parse_args()

    if args.list or not args.names:
        print("\n".join(_available()))
        return

    for name in args.names:
        mod = importlib.import_module(f"figures.{name}")
        cache_dir = CACHE / name
        _cache.save(mod.compute(), cache_dir)
        print(f"prepared {cache_dir}")


if __name__ == "__main__":
    main()

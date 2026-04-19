"""Two-stage plot driver.

    uv run plot --list              # enumerate available figures
    uv run plot sims                # cache (if missing) then render
    uv run plot sims -r             # force recompute
    uv run plot sims -c             # cache only (skip render)
    uv run plot sims --ext svg      # change render format
"""
import argparse
import importlib
import pathlib
import pkgutil

import figures
from figures import _cache

CACHE = pathlib.Path("artifacts/cache")
OUT = pathlib.Path("artifacts/figures")


def _available() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(figures.__path__) if not m.name.startswith("_"))


def main() -> None:
    p = argparse.ArgumentParser(prog="plot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?", help="figure module under figures")
    p.add_argument("-r", "--recompute", action="store_true", help="ignore cache and recompute")
    p.add_argument("-c", "--compute-only", action="store_true", help="cache without rendering")
    p.add_argument("--ext", default="pdf", help="rendered file extension (default: pdf)")
    p.add_argument("--list", action="store_true", help="list available figures and exit")
    args = p.parse_args()

    if args.list or not args.name:
        print("\n".join(_available()))
        return

    mod = importlib.import_module(f"figures.{args.name}")
    cache_dir = CACHE / args.name

    if args.recompute or not cache_dir.exists():
        _cache.save(mod.compute(), cache_dir)

    if args.compute_only:
        return

    fig = mod.render(_cache.load(cache_dir))
    OUT.mkdir(parents=True, exist_ok=True)
    fig.write_image(OUT / f"{args.name}.{args.ext}")


if __name__ == "__main__":
    main()

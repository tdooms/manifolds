"""Render a figure from its cache. Strictly read-only on the data side: this command
NEVER triggers compute() or touches the GPU. ``uv run prepare <name>`` writes the
cache; ``uv run plot <name>`` reads it. The split makes the figure step reproducible
from cache alone — the cache directory is the data bottleneck.

Writes both PDF (vector, paper-ready) and PNG (raster, easy to preview) into
``artifacts/figures/{pdf,png}/<name>.{pdf,png}``.

    uv run plot --list              # enumerate available figures
    uv run plot similarity          # render the similarity panel
"""
import argparse
import importlib
import pathlib
import pkgutil

import figures
from figures import _cache

FIGS = pathlib.Path("artifacts/figures")                                    # all figure I/O lives here
CACHE = FIGS / "cache"                                                      #   prepare()'s output
FORMATS = ("pdf", "png")                                                    #   plot's output


def _available() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(figures.__path__) if not m.name.startswith("_"))


def main() -> None:
    p = argparse.ArgumentParser(prog="plot", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("name", nargs="?", help="figure module under figures.*")
    p.add_argument("--list", action="store_true", help="list available figures and exit")
    args = p.parse_args()

    if args.list or not args.name:
        print("\n".join(_available()))
        return

    cache_dir = CACHE / args.name
    if not cache_dir.exists():
        raise SystemExit(
            f"no cache at {cache_dir}. Run `uv run prepare {args.name}` first to compute it."
        )

    mod = importlib.import_module(f"figures.{args.name}")
    fig = mod.render(_cache.load(cache_dir))
    for ext in FORMATS:
        out_dir = FIGS / ext
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{args.name}.{ext}"
        if ext == "png":
            fig.write_image(path, scale=2)
        else:
            fig.write_image(path)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()

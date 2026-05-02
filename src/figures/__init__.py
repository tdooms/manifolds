"""Two-stage figure pipeline.

Each figure module under ``figures`` exports two functions::

    def compute() -> dict:                      # potentially slow (loads models, sweeps, ...)
        ...
    def render(data: dict) -> plotly.Figure:    # cheap; pure transformation of cached data
        ...

The :mod:`cli.plot` driver wires these together: the first run
caches ``compute()``'s output under ``artifacts/cache/<name>/`` (one file per
dict entry, format chosen by value type — see :mod:`figures._cache`)
and writes the rendered figure to ``artifacts/figures/<name>.pdf``. Subsequent
runs hit the cache and re-render in seconds.
"""
import pkgutil


def discover() -> list[str]:
    """Public figure modules — every ``figures/<name>.py`` whose name doesn't start with ``_``."""
    return sorted(m.name for m in pkgutil.iter_modules(__path__) if not m.name.startswith("_"))

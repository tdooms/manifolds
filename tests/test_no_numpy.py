"""Guard against accidental numpy conversions.

torch + polars + plotly cover every native use; numpy is only the unavoidable
boundary with UMAP / scipy / sklearn. Every `.numpy()` and `.to_numpy()` call
in the tree is either in one of the allowlisted boundary files below, or it is
a bug — plotly takes torch tensors directly, polars constructs from torch
directly, etc.

`torch.from_numpy(...)` is the *inbound* boundary and is fine: the regex
requires a `.` immediately before `numpy` / `to_numpy`, and `from_numpy` has
`_` in that position.

Ruff's `flake8-tidy-imports` already bans `import numpy` (see pyproject.toml);
this test catches the method calls ruff can't see.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Files where numpy is the unavoidable boundary. Add sparingly, with a comment.
ALLOWED = {
    "src/bae/analysis/metrics.py",      # scipy.optimize.linear_sum_assignment (Hungarian)
    "src/bae/analysis/clusters.py",     # sklearn KMeans.fit_predict
    "src/bae/cli/atlas.py",             # UMAP precomputed-distance layout
    "tutorials/images.ipynb",           # PCA boundary; cleanup pass pending
    "tutorials/scrna.ipynb",            # scanpy / pandas boundaries; cleanup pass pending
}

FORBIDDEN = re.compile(r"\.(?:to_numpy|numpy)\(")


def test_no_numpy_method_calls():
    offenders = []
    for sub in ("src", "tutorials", "tests"):
        for path in (ROOT / sub).rglob("*"):
            if path.suffix not in (".py", ".ipynb") or not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel in ALLOWED or rel == "tests/test_no_numpy.py":
                continue
            for n, line in enumerate(path.read_text().splitlines(), 1):
                if FORBIDDEN.search(line):
                    offenders.append(f"{rel}:{n}: {line.strip()[:120]}")
    assert not offenders, (
        "Forbidden .numpy() / .to_numpy() calls — plotly and polars accept "
        "torch tensors natively. Convert only at UMAP / scipy / sklearn "
        "boundaries, and allowlist the file in tests/test_no_numpy.py.\n  "
        + "\n  ".join(offenders)
    )

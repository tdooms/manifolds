"""Guard against accidental list materialisation at the wrong altitude.

``.tolist()`` (torch) and ``.to_list()`` (polars) drop into a Python list,
which is the right move ONLY at a Python-side boundary: tokenizer.decode,
JSON payloads, prompt assembly, label index lookup. Anywhere else, the call
allocates an O(n) list off the heap and bins the columnar/tensor pipeline
the surrounding code is trying to maintain.

Companion to ``test_no_numpy.py`` (the numpy boundary guard). Same allowlist
shape, same regex strategy, same allowlist-with-comment discipline.
"""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Files where the Python list is the actual downstream boundary. Add sparingly
# with a comment naming the API the list feeds into.
ALLOWED = {
    "src/bae/cli/atlas.py",          # tokenizer.decode + curate_describe(todo) Python lists
    "src/bae/cli/cluster.py",        # Claude prompt assembly + JSON payload
    "src/bae/analysis/atlas.py",     # returns Python set of token ids — caller iterates for vocab decode
    "src/bae/figures/scatter.py",    # Python label list at the Plotly trace boundary
    "tutorials/images.ipynb",        # tutorial boundary
    "tutorials/scrna.ipynb",         # tutorial boundary
    "tests/test_cache.py",           # assertions on token-provenance integers
}

FORBIDDEN = re.compile(r"\.(?:tolist|to_list)\(")


def test_no_python_list_materialisation():
    offenders = []
    for sub in ("src", "tutorials", "tests"):
        for path in (ROOT / sub).rglob("*"):
            if path.suffix not in (".py", ".ipynb") or not path.is_file():
                continue
            rel = path.relative_to(ROOT).as_posix()
            if rel in ALLOWED or rel == "tests/test_no_python_lists.py":
                continue
            for n, line in enumerate(path.read_text().splitlines(), 1):
                if FORBIDDEN.search(line):
                    offenders.append(f"{rel}:{n}: {line.strip()[:120]}")
    assert not offenders, (
        "Forbidden .tolist() / .to_list() calls — torch and polars stay columnar/"
        "tensor-shaped. Convert to a Python list only at tokenizer / Claude prompt / "
        "JSON payload / Plotly trace boundaries, and allowlist the file in "
        "tests/test_no_python_lists.py.\n  "
        + "\n  ".join(offenders)
    )

"""Iterative code-taste refinement via independent Claude agents.

Each cycle on a target file:
  1. Rater (fresh ``claude -p`` session, read-only) scores 1-10 + JSON cuts.
  2. Fixer (fresh ``claude -p`` session, Read+Edit) applies the cuts.
  3. Tests run; on failure the file is reverted.
  4. The next round's rater is independent of both prior agents.

Stops on score >= TARGET, no cuts, fixer no-op, or MAX_CYCLES exhausted. Per-cycle
log written to ``artifacts/review/<file>.json``.

    uv run refine <file>...
"""
import json
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from loguru import logger

CLAUDE = os.environ["CLAUDE_CODE_EXECPATH"]
REPO = Path(__file__).resolve().parents[2]
TARGET, MAX_CYCLES, MODEL = 9, 6, "sonnet"
OUT_DIR = REPO / "artifacts" / "review"

CONVENTIONS = """\
Project conventions (CLAUDE.md):
- "Conditions are code killers". Kill avoidable if/else.
- Let it crash. No defensive `if X is not None`, `if X in dict`, try/except for impossible cases.
- Comments: only WHY (when non-obvious), never WHAT.
- No `[N/M]` progress narration in logger calls (tqdm narrates).
- No single-use wrapper functions. No redundant intermediate variables.
- Polars > pandas, torch > numpy, loguru > print, uv > pip.
- Tuples for module constants, not lists.
- Decorators over context managers (`@torch.no_grad()` not `with torch.no_grad():`).
- No backwards-compat shims, no removed-code stubs."""

RATER = """\
You are a senior code reviewer obsessed with minimalism for research code.

Read {path}. Rate its TASTE 1-10. 10 = every line earns its place; 5 = typical OK code; 1 = codex-mess.

{conv}

Output STRICT JSON (one object, nothing else, no code fences):
{{"score": <int 1-10>, "praise": "<one sentence>", "cuts": [
  {{"location": "<line N or function foo>", "issue": "<what>", "fix": "<minimal alternative>"}}]}}

If score >= {target}, return cuts: []. Don't invent cuts to seem rigorous."""

FIXER = """\
Apply these specific minimalism cuts to {path} via the Edit tool. ONLY edit {path}.

Be surgical: apply only the listed cuts, do not introduce abstractions, rename, or reformat. Preserve behavior.

{conv}

Cuts:
{cuts}

When done, output a single line: DONE"""


def claude(prompt: str, tools: tuple[str, ...]) -> dict:
    """Block on a ``claude -p`` call with the given tool allowlist; return the parsed
    JSON the LLM emitted (extracted from any conversational wrap via ``{...}`` regex)."""
    out = subprocess.run(
        [CLAUDE, "-p", prompt, "--output-format", "json", "--model", MODEL,
         "--permission-mode", "bypassPermissions", "--add-dir", str(REPO),
         "--allowed-tools", ",".join(tools)],
        capture_output=True, text=True, check=True, timeout=900, cwd=REPO,
    )
    text = json.loads(out.stdout)["result"]
    return json.loads(re.search(r"\{[\s\S]*\}", text).group(0))


def refine(path: Path) -> list[dict]:
    """Drive up to ``MAX_CYCLES`` of rate→fix→test on ``path``. Stops on stable taste."""
    log = []
    for n in range(MAX_CYCLES):
        logger.info(f"  cycle {n + 1}/{MAX_CYCLES}")
        rate = claude(RATER.format(path=path, conv=CONVENTIONS, target=TARGET), tools=("Read",))
        entry = {"cycle": n, "ts": datetime.now(UTC).isoformat(), "rate": rate}
        log.append(entry)
        score, cuts = rate["score"], rate["cuts"]
        logger.info(f"    score={score}/10 cuts={len(cuts)}")
        if score >= TARGET or not cuts:
            return log

        pre = subprocess.check_output(["git", "hash-object", str(path)], cwd=REPO, text=True).strip()
        claude(FIXER.format(path=path, conv=CONVENTIONS, cuts=json.dumps(cuts, indent=2)),
               tools=("Read", "Edit", "Bash"))
        post = subprocess.check_output(["git", "hash-object", str(path)], cwd=REPO, text=True).strip()
        if pre == post:
            entry["phase"] = "no_diff"
            return log

        if subprocess.run(["uv", "run", "pytest", "tests/", "-q", "--no-header", "-x"],
                          cwd=REPO, capture_output=True).returncode != 0:
            subprocess.check_call(["git", "checkout", "--", str(path)], cwd=REPO)
            entry["phase"] = "revert"
            return log
        entry["phase"] = "ok"
    return log


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for arg in sys.argv[1:]:
        path = Path(arg).resolve().relative_to(REPO)
        logger.info(f"=== {path} ===")
        log = refine(path)
        out = OUT_DIR / f"{path.name}.json"
        out.write_text(json.dumps(log, indent=2))
        logger.info(f"    final: score={log[-1]['rate']['score']}, log={out}")


if __name__ == "__main__":
    main()

"""Per-round orchestrator: pop a proposal, run the harness, record the result.

The deterministic part of the autoresearch loop. Agent-based dispatches
(ideator, skeptic, curator) stay in the user's main Claude session;
this script handles the harness invocation + bookkeeping.

Usage:

    uv run python workspace/autoresearch/optimizer/orchestrator.py \\
        <round_id> <proposal_id>

Example:

    uv run python workspace/autoresearch/optimizer/orchestrator.py r000 P-000
    uv run python workspace/autoresearch/optimizer/orchestrator.py r001 P-001

What it does, in order:

1. Reads `proposals.md`; finds the proposal by ID; extracts hydra
   overrides + the proposal block text.
2. Confirms the skeptic precheck is APPROVE or REVISE — if REVISE,
   prints the gap and exits 1.
3. Runs `./run.sh <round_id> <proposal_tag> <hydra_overrides>...`;
   captures stdout (one JSON line).
4. Appends a row to `attempts.md` (transactional one-liner).
5. Drops a pre-filled experiment-log skeleton at
   `artifacts/experiments/optimizer/YYYY-MM-DD-<round_id>-<proposal_tag>.md`
   so the curator role has a starting draft.

NOT responsible for:
- Dispatching the ideator (the proposal already exists in proposals.md
  by the time this script runs; future rounds can append fresh
  proposals before invoking this script).
- Dispatching the skeptic (run a fresh `doubter` subagent in your main
  Claude session with the proposal text + context.md § skeptic checklist).
- Dispatching the curator (run a fresh `gardener` subagent on the
  attempts.md row + experiment log + current ledger.md to update the
  ledger).
- Updating ledger.md (the curator's job).
"""
import argparse
import datetime as dt
import json
import pathlib
import re
import subprocess
import sys

DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = DIR.parent.parent.parent
PROPOSALS = DIR / "proposals.md"
ATTEMPTS = DIR / "attempts.md"
HARNESS = DIR / "run.sh"
LOG_DIR = REPO_ROOT / "artifacts" / "experiments" / "optimizer"
LOG_TEMPLATE = LOG_DIR / "_template.md"


def find_proposal(proposal_id: str) -> dict:
    """Extract the YAML-style block for one proposal_id from proposals.md.

    Returns a dict with the parsed fields and the raw block text. Crashes
    loudly if the ID isn't found, has no block, or is missing required
    fields — the orchestrator's contract is "load-bearing precondition or
    fail." Callers don't need to defend against half-parsed proposals.
    """
    text = PROPOSALS.read_text()
    header = f"### {proposal_id}:"
    if header not in text:
        raise SystemExit(f"proposal_id not found in proposals.md: {proposal_id}")

    block_start = text.index(header)
    code_start = text.index("```yaml", block_start)
    code_end = text.index("```", code_start + len("```yaml"))
    body = text[code_start + len("```yaml"): code_end].strip()

    # Permissive YAML-ish parse: each top-level field is `key: value` or `key:`
    # followed by indented continuation; we only need a handful of fields.
    fields: dict = {}
    current_key = None
    for raw_line in body.splitlines():
        stripped = raw_line.lstrip()
        indent = len(raw_line) - len(stripped)
        if indent == 0 and ":" in stripped:
            key, _, value = stripped.partition(":")
            current_key = key.strip()
            value = value.strip()
            if value:
                fields[current_key] = value
            elif current_key.endswith("overrides") or current_key == "hydra_overrides":
                fields[current_key] = {}
        elif indent > 0 and current_key in ("hydra_overrides",) and ":" in stripped:
            sub_key, _, sub_val = stripped.partition(":")
            fields[current_key][sub_key.strip()] = sub_val.strip()
        elif indent > 0 and current_key == "skeptic_precheck":
            fields[current_key] = fields.get(current_key, "") + " " + stripped

    for required in ("proposal_id", "skeptic_precheck"):
        if required not in fields:
            raise SystemExit(f"proposal {proposal_id} missing field: {required}")

    fields["_block_text"] = body
    return fields


def proposal_tag(proposal_id: str, fields: dict) -> str:
    """Stable, filesystem-safe tag for a proposal — used as the wandb tag
    and embedded in save_dir names. `P-001` + `cpaurora_diag` → `P-001-cpaurora-diag`."""
    overrides = fields.get("hydra_overrides", {}) or {}
    optimizer = overrides.get("optimizer", "default")
    clean = re.sub(r"[^a-zA-Z0-9-]", "-", optimizer)
    return f"{proposal_id}-{clean}".lower()


def hydra_args(fields: dict) -> list[str]:
    """Render hydra_overrides into the list of `key=value` args run.sh expects."""
    overrides = fields.get("hydra_overrides", {}) or {}
    return [f"{k}={v}" for k, v in overrides.items()]


def append_attempts_row(round_id: str, proposal_id: str, tag: str, fields: dict, result: dict) -> None:
    """Append one transactional row per the attempts.md schema."""
    today = dt.date.today().isoformat()
    refs = fields.get("ledger_refs", "") or "—"
    artifact = result.get("weights") or "—"
    status = result.get("status", "error")
    one_line = (
        f"`{round_id}/{proposal_id}` | {today} | "
        f"{tag} | {refs} | {status} | {artifact}"
    )
    with ATTEMPTS.open("a") as f:
        f.write(one_line + "\n")


def render_experiment_log(round_id: str, proposal_id: str, tag: str, fields: dict, result: dict) -> pathlib.Path:
    """Drop a pre-filled H/M/R/L/Surprises log so the curator has a draft."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    today = dt.date.today().isoformat()
    path = LOG_DIR / f"{today}-{round_id}-{tag}.md"

    git_commit = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=REPO_ROOT,
    ).stdout.strip()

    body = f"""# Round {round_id}: {proposal_id}

**Status**: {result.get("status", "error")}
**Date**: {today} &nbsp; **Git**: `{git_commit}` &nbsp; **Branch**: `cp-aurora`
**Round**: {round_id} &nbsp; **Ideator anchor**: {fields.get("ideator_anchor", "—")}
**Skeptic verdict**: pending (run a fresh `doubter` pass against `proposals.md::{proposal_id}`)

## Hypothesis

Proposal block (verbatim from `proposals.md`):

```yaml
{fields["_block_text"]}
```

## Method

Harness: `./workspace/autoresearch/optimizer/run.sh {round_id} {tag}` with
hydra overrides {hydra_args(fields)}.
Raw stdout log at `/tmp/autoresearch-{round_id}-{tag}.log`.

## Result

Harness JSON:

```json
{json.dumps(result, indent=2)}
```

**vs Aurora baseline anchor**: [TODO curator — read `attempts.md` for the most
recent `P-000` row and fill in Δmse / Δdensity / Pareto status]

## Learning

[TODO curator — one paragraph: what does this round teach about the BAE's
optimisation landscape that the next round should know?]

## Follow-ups

[TODO curator — concrete next proposals, or "drop this thread" with reason;
cite which ledger entry each follow-up would exploit.]

## Surprises

[TODO curator — things that contradicted the framework prediction. If
nothing surprised you, the round was a sweep disguised as research.]
"""
    path.write_text(body)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("round_id", help="round identifier, e.g. r000")
    parser.add_argument("proposal_id", help="proposal id from proposals.md, e.g. P-000")
    args = parser.parse_args()

    fields = find_proposal(args.proposal_id)

    precheck = fields.get("skeptic_precheck", "").strip().upper()
    if precheck.startswith("REVISE"):
        print(f"skeptic precheck = REVISE on {args.proposal_id}:")
        print(f"  {fields['skeptic_precheck']}")
        print("address the gap in proposals.md before running, or invoke a fresh doubter pass.")
        sys.exit(1)
    if precheck.startswith("REJECT"):
        print(f"skeptic precheck = REJECT on {args.proposal_id}; not running.")
        sys.exit(1)

    tag = proposal_tag(args.proposal_id, fields)
    cmd = [str(HARNESS), args.round_id, tag, *hydra_args(fields)]
    print(f"running: {' '.join(cmd)}", file=sys.stderr)

    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO_ROOT)
    if proc.returncode != 0:
        print(f"harness exited {proc.returncode}", file=sys.stderr)
        print(proc.stderr, file=sys.stderr)
        sys.exit(proc.returncode)

    # The harness contract: one JSON line on stdout. Take the last non-empty line.
    json_lines = [line for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    if not json_lines:
        print("harness produced no JSON line on stdout:", file=sys.stderr)
        print(proc.stdout, file=sys.stderr)
        sys.exit(1)
    result = json.loads(json_lines[-1])

    append_attempts_row(args.round_id, args.proposal_id, tag, fields, result)
    log_path = render_experiment_log(args.round_id, args.proposal_id, tag, fields, result)

    print(json.dumps(result))
    print(f"attempts row appended; experiment log at {log_path.relative_to(REPO_ROOT)}", file=sys.stderr)


if __name__ == "__main__":
    main()

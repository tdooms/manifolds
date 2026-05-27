# driver.md — the hands-off playbook

The realistic answer to "how do we run this without user input": one
Claude Code session (current or fresh) opens this file, executes the
inner loop, and writes everything to files. The user doesn't type
between rounds; the session does.

## Preflight (once)

Before the first round:

1. **GPU.** `nvidia-smi`. Memory used < 4 GB AND utilization < 10%
   means idle enough for a 5-min training run.
2. **Activations cache exists.** `ls data/activations/qwen3.5-0.8b-l18-mlp`
   must show the canonical cache. If absent, run
   `uv run extract layer=18` first — this is a ~5 min extraction,
   not autoresearch territory.
3. **wandb credential works** for `project=auto-bae`. Smoke-test by
   running P-000 (Aurora baseline) once: if it lands a run in
   `wandb.ai/<your-entity>/auto-bae`, you're good.
4. **Branch sanity.** `git branch --show-current` should be
   `autoresearch`. The canonical `cp-aurora` branch raises on
   `optimizer=cpaurora*` — only the autoresearch branch wires the
   research optimizers in via lazy import.

If any of the above fails, **stop and flag**, don't paper over.

## The inner loop

Each round is one iteration of this loop. The driving Claude session
is the orchestrator; the four roles dispatch as fresh subagents (via
the `Agent` tool with `subagent_type` set as below).

```text
round_id = next_unused("r{NNN}", looking at artifacts/experiments/optimizer/)

# Step 1: ideator (K=2 in parallel)
Agent(claude,    prompt="ideator anchor=axis-1 / symmetry", ... )  ← writes proposals/P-NNN-*.md
Agent(claude,    prompt="ideator anchor=axis-2 / norm",     ... )  ← writes proposals/P-NNN-*.md

# Step 2: skeptic per proposal (in parallel)
Agent(doubter,   prompt="9-item checklist on proposals/P-NNN-axis1.md")
Agent(doubter,   prompt="9-item checklist on proposals/P-NNN-axis2.md")

# Step 3: runner per APPROVED proposal (sequential, GPU contention)
for P in approved:
    Bash("uv run python workspace/autoresearch/optimizer/orchestrator.py {round_id} {P}")

# Step 4: curator
Agent(gardener,  prompt="distil round artifacts into ledger/ updates",
                 context=experiment-logs-just-written + ledger/)

# Step 5: termination check
if ledger_growth == 0 for 5 rounds OR wall_clock > 8h OR STOP-file:
    Agent(gardener, prompt="distil full ledger into palace flag candidates")
    break
```

Each round takes roughly **5–6 min wall-clock**: 5 min experiment +
~30s for each agent dispatch, sequenced. K=2 doubles the experiment
cost. An 8-hour budget thus runs roughly **40–50 rounds** of K=2
ideation.

## Per-role prompt templates

When dispatching, use these as the agent's task description.

### Ideator (one agent per anchor, K=2)

```
You are the ideator role for the autoresearch optimizer track.

Read in this order:
1. workspace/autoresearch/optimizer/context.md (framework)
2. workspace/autoresearch/optimizer/ledger/*.md (durable identities)
3. The most recent 3 files under artifacts/experiments/optimizer/
   (what just happened)

Your anchor for this round: <axis-1 / symmetry / tensor-contraction>
OR <axis-2 / norm / Muon-family geometry>.

Generate ONE proposal that exploits a named ledger entry under your
anchor. Write it as a new file at
workspace/autoresearch/optimizer/proposals/P-<NNN>-<slug>.md following
the existing structure (see other P-*.md files for shape).

Required fields in the YAML block: proposal_id, ideator_anchor,
hydra_overrides, ledger_refs, framework_position, framework_justification,
predicted_direction, skeptic_precheck (pre-fill your own walkthrough of
the 9-item checklist), implementation_effort.

Output: ONLY the new file path. No commentary.
```

### Skeptic (one agent per proposal)

```
You are the skeptic role for the autoresearch optimizer track.
Read workspace/autoresearch/optimizer/context.md § "Skeptic's checklist"
for the 9-item criteria.

Evaluate workspace/autoresearch/optimizer/proposals/<proposal_id>-*.md
against the 9-item checklist. The proposal's `skeptic_precheck` field is
advisory only — apply your own judgment.

Output: ONE LINE: "VERDICT: APPROVE|REVISE|REJECT — <one-sentence reason
citing the check number(s)>".

If REVISE or REJECT, ALSO update the `skeptic_precheck` field in the
proposal file to match your verdict.
```

### Curator (one agent per round, AFTER experiments land)

```
You are the curator role for the autoresearch optimizer track.

Read:
1. workspace/autoresearch/optimizer/ledger/*.md
2. The N new experiment logs at
   artifacts/experiments/optimizer/2026-MM-DD-<round_id>-*.md
   (filter by round_id)

Fill in the TODO sections of each experiment log:
- vs Aurora baseline anchor (read the most recent P-000 log)
- Learning (one paragraph)
- Follow-ups
- Surprises

Then update the ledger:
- 0 to N new files under ledger/L-YYYY-MM-DD-NNN-<slug>.md if the
  round surfaced new identities
- Status / Linked-attempts edits to existing files for identities that
  were exploited / partially exploited this round

Output: ONE LINE: "LEDGER: +<n_new> new, ~<n_updated> updated".
This drives the stagnation-counter termination criterion.
```

### Distiller (one agent at end-of-run)

```
You are the distiller role for the autoresearch optimizer track.

Read the full ledger at workspace/autoresearch/optimizer/ledger/*.md
and the experiment logs at artifacts/experiments/optimizer/.

For each ledger entry that has Status: exploited (positive result),
draft a palace flag at ~/mind-palace/flags/YYYY-MM-DD-<slug>.md per
the flag protocol in ~/mind-palace/flags/README.md.

Output: list of draft flag paths, one per line.
```

## Termination criteria

The loop stops when ANY of:

1. **Stagnation.** Curator's `LEDGER: +0 new, ~0 updated` for 5
   consecutive rounds. Track the counter in the orchestrator state.
2. **Wall-clock.** 8 hours of orchestrator wall-clock budget.
3. **User STOP.** A file
   `workspace/autoresearch/optimizer/STOP` exists. The driver polls
   this between rounds.

Termination → invoke the distiller → run halts.

## Resuming

Files hold all the state. If the session disconnects mid-loop:

1. List `artifacts/experiments/optimizer/2026-MM-DD-r*.md`. The last
   `rNNN` filename is the last round that landed.
2. Re-dispatch from round `r<NNN+1>`. Previous proposals stay in
   `proposals/`; the new ideator(s) just create new ones.
3. Ledger state in `ledger/` is the durable knowledge — no resume
   work needed there.

## Known limitations

- **Hands-off within one Claude session only.** A truly overnight,
  no-session-needed run requires using the `anthropic` Python SDK
  directly from a daemon script; not implemented yet.
- **No in-flight NaN abort.** A diverged run burns the full 5-min
  budget before the post-hoc detector marks it `killed:nan`.
  Flagged to palace; ~10 LOC fix in train.py.
- **K=2 axis coverage is degenerate** until more ledger entries exist
  on the norm axis; round 1 ideators may both anchor on axis-1
  symmetry until the first axis-2 finding lands.

# Round <NNN>: <proposal name>

**Status**: success | killed:wallclock | killed:nan | killed:no-progress | error
**Date**: YYYY-MM-DD &nbsp; **Git**: `<commit>` &nbsp; **Branch**: `cp-aurora`
**Round**: r<NNN> &nbsp; **Ideator anchor**: axis-1 | axis-2 | other
**Skeptic verdict**: APPROVE | REVISE-then-APPROVE | (REJECT proposals don't get a log)

## Hypothesis

<The ideator's proposal verbatim. Cite ledger entries by ID. Name the
(axis-1 level, axis-2 norm) point in the framework. Predict the
(mse, density) direction vs the Aurora baseline anchor.>

## Method

<Locked harness, only the deltas matter. Single line per:
- Hydra override(s) the proposal added (e.g. `optimizer=cpaurora_diag`)
- Anything outside the locked default that needed to change (raise the
  bar high — this should almost always be empty)
- Reference to the raw stdout log at `/tmp/autoresearch-r<NNN>-<tag>.log`>

## Result

<The harness JSON, fielded:
- mse: <float>
- density: <float>
- weights: <path>
- vs Aurora baseline: Δmse=<+/->, Δdensity=<+/->
- Pareto: dominated | non-comparable | dominates>

Embed the wandb run URL if helpful.>

## Learning

<One paragraph. What does this round teach about the BAE's
optimisation landscape that the next round should know? If the
proposal worked, why? If it failed, what symmetry / identity was
the proposal fighting against?>

## Follow-ups

<Concrete next proposals, or "drop this thread" with reason. Cite by
which ledger entry they would exploit.>

## Surprises

<Things that contradicted the framework prediction. The highest-value
section — if nothing surprised you, the round was a sweep
disguised as research.>

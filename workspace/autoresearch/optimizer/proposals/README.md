# proposals/

One file per proposal. `P-NNN-<slug>.md`. Ideator's surface.

Each file is a single `### P-NNN: <title>` block followed by a YAML
fenced block with the proposal's framework data: `proposal_id`,
`ideator_anchor`, `hydra_overrides`, `ledger_refs`,
`framework_position`, `framework_justification`,
`predicted_direction`, `skeptic_precheck`, `implementation_effort`.

**Atomic ownership.** A new proposal is a new file. An existing
proposal's `skeptic_precheck` may change (REVISE → APPROVE etc.) and
its body may be edited; the filename is stable.

**Listing.** `ls proposals/` returns the queue. The orchestrator
discovers proposals by filename (`P-XXX-*.md`), so the ordering is
P-ID-numeric.

**No attempts.md.** Each proposal that gets run produces a per-round
experiment log under `artifacts/experiments/optimizer/`; that log
IS the attempt record. The orchestrator writes it; no separate
`attempts.md` accumulator exists.

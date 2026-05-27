# Autoresearch: tensor-aware optimisers for BAE

The single context file the orchestrator passes to every role. Three
sections: **what we're trying to do**, **how to run an experiment**,
and **the framework proposals must live inside**. The framework
section is the load-bearing one; the skeptic enforces it.

## Problem statement

Get lower validation MSE faster on the BAE (bilinear autoencoder)
training pipeline. The current harness baseline is `optimizer=aurora`
in `train.yaml`: a Muon-like spectral optimizer with row-leverage
uniformisation. The palace-wide optimizer prior remains
`Muon(matrix_params) + AdamW(scalar_params)`, but this autoresearch track
judges proposals against Aurora unless a strict Muon baseline is added
as an explicit proposal. We want optimisers that exploit the BAE's
specific structure (the latents are quadratic forms `z_i = x^T W_i x`;
the dictionary atoms are rank-1 or composite symmetric matrices).

Prior attempts at hand-rolled tensor-aware optimisers ran into:

1. Speed regression (5 min → 30 min runs, rationalised away).
2. Loss instability after ~2 steps, runs continued to completion
   wasting compute.
3. Patchwork ideas not grounded in literature or framework.

Autoresearch fixes (3) with the framework-constrained ideation
discipline below. It only fixes (1) and (2) once the harness hardening
blockers in this file are closed.

## Harness

Locked: [run.sh](run.sh). Single-round contract:

```bash
./workspace/autoresearch/optimizer/run.sh <round_id> <proposal_tag> [<hydra-overrides>...]
```

Returns one JSON line to stdout: `{"mse": float|null, "density":
float|null, "status": "success"|"killed:wallclock"|"killed:nan"|"error",
"weights": "<path>"}`. `killed:no-progress` is reserved for the
hardening patch below; the current deterministic runner cannot emit it.
The runner role parses this and writes it into [attempts.md](attempts.md).

**Default per-round configuration** (locked to the user's anchor):
`autoencoder.kind=composite`, `autoencoder.alpha=0.3`,
`autoencoder.d_hidden=16384`, `autoencoder.d_latent=8192`,
`steps=512` (half the canonical 1024 — fits the 5-min budget), Qwen3.5-0.8B
layer 18 MLP activations. Proposals override the optimizer + axis-2
norm choice via Hydra; they do **not** touch the architecture or alpha
unless the framework explicitly authorises it (see "Out-of-scope").

**Hard kills, current state:**

- Wall-clock: `timeout --signal=SIGKILL 300` on `uv run train`. Enforced.
- NaN / Inf: the training loop raises on non-finite loss, so the current
  harness reports this as `error`. Before an overnight run, map this
  specific exit mode to `killed:nan`.
- No-progress: specified but not implemented. Before an overnight run,
  the harness must kill or mark a run if loss has not dropped below the
  initial value by the step-N check.

**Blocker before overnight**: do not start the autonomous loop until NaN
status mapping and no-progress marking live in the deterministic runner.
Single calibration runs are fine; the overnight contract is not.

**Promotion budget.** A proposal that the curator marks as
`exploited:positive` in two consecutive rounds re-runs at the full
canonical budget (`steps=1024`, ~15 min) before claim-promotion to a
paper figure. The per-round 5-min budget is for *iteration*, not the
final number.

## Framework (approved 2026-05-26)

The approved scope for the run. Proposals that don't typecheck
against the primitives, transformations, or invariants below are
rejected by the skeptic. Source: surveyor lit review on the
Muon / Scion / Polar Express / CPDNewton / Aurora cluster, plus
user reframe to a two-axis solution space.

### Meta-principles (BAE operationalisation)

Two general principles, both palace-level. The flags
`2026-05-26-tensor-networks-as-universal-frame.md` and
`2026-05-26-math-first-not-optimizer-first.md` carry the general
form; below is what they mean for the BAE.

- **TN-first.** Every proposal must be expressible as a tensor-network
  operation on the BAE's structure (dictionary atoms, encoder /
  decoder weights, gradient, Hessian, update). A proposal that
  cannot be drawn as a TN diagram (or given as a quimb construction)
  is out-of-scope.
- **Math-first.** Before reaching for an axis-1 (geometry) or axis-2
  (norm) trick, ask whether a missing symmetry / identity / gauge in
  the BAE's structure explains the failure. The ideator's first
  question every round: "is there a symmetry the current optimiser
  is fighting against?" If yes, exploit or remove it. If no, the
  proposal lives on one of the two axes.

The ledger is the natural home for missing-symmetry observations:
entries like "the BAE loss is invariant under permutation of the
dictionary index" or "the CP-Hessian factor along the j-th atom
commutes with the polar factor" are exactly what should land there.

### Multi-objective metric

The run optimises against **two scalar signals**, both read from the
checkpoint's `metrics.json` after the 5-min cutoff:

1. **Validation MSE** (`acts/nmse/mean`, lower is better). Primary.
2. **Hoyer density** (`acts/density/mean`, closer to 0 = sparser).
   Secondary. See `room-bilinear-autoencoders`.

Every proposal's `framework_justification` must address both signals
and name any predicted trade-off explicitly.

**Ranking across rounds** (locked):

- **Pareto-dominance first.** Attempt A dominates B iff `A.mse ≤
  B.mse AND A.density ≤ B.density`, with at least one strict.
  Dominated attempts are never cited as winners.
- **Lexicographic fallback on the Pareto frontier.** Among
  non-comparable attempts, the one with lower MSE wins. The
  rationale: MSE is the headline paper number; density is the
  selectivity property we don't want to sacrifice but also don't
  primarily optimise.
- **Baseline comparison.** Every proposal is judged against the
  Aurora default (the current `optimizer: aurora` in `train.yaml`),
  not against the previous round. The default's (mse, density) pair
  is the anchor.

### The two axes

Every proposal sits at a point in the 2D plane below. The two axes
are orthogonal in principle but inform each other in practice: a
higher geometry level can motivate a non-default norm choice, and a
specific norm can expose geometric structure that suggests a higher
geometry level.

**Axis 1: Geometry-awareness.** How much does the update exploit the
local tensor-network structure around the parameter being updated,
including gauge removal?

| Level | Description | Examples |
|-------|-------------|----------|
| **0 Flat** | Treat parameter as a generic vector; no structure | Adam, Sophia, Adafactor (out-of-scope) |
| **1 Per-matrix** | Polar factor on each matrix parameter; norm-bound preserved | Canonical Muon |
| **2 Per-factor** | Update operates on the CP / tensor-network factorisation directly; per-factor preconditioning | CPDNewton, factor-wise Newton-Schulz |
| **3 Gauge-aware** | The update lives in the gauge quotient space; gauge symmetries are removed before applying | Canonical-form-preserving updates; polar-form factorisation per `vision-tensor-algorithms` |
| **4 TN-aware** | Neighbouring tensors' constraints inform the update | Aurora variants that propagate structure between layers |

Levels 1-4 are admissible. Level 0 is out-of-scope.

**Axis 2: Norm / LMO choice.** Which matrix norm bounds the update
direction? Per `Old Optimizer, New Norm` (arxiv:2409.20325) and Scion
(arxiv:2502.07529), this is a real degree of freedom, not a
hyperparameter.

| Norm | Bias of the update | Anchor |
|------|--------------------|--------|
| **Spectral** | Direction-uniform across singular values; the canonical Muon LMO | Muon (arxiv:2502.16982) |
| **Nuclear** | Low-rank-biased; concentrates update on the top singular direction | Scion (arxiv:2502.07529) |
| **Trace / Frobenius** | Symmetric / PSD-biased; useful when the parameter naturally lives near the PSD cone | Scion |
| **Max-row (∞→2)** | Sparse-row-biased; useful for dictionary-style parameters with row-wise selectivity | Scion |
| **Modular (per-layer choice)** | The norm is a free parameter per layer; width-transfer preserved | Modular Duality (arxiv:2410.21265) |
| **Polar Express coefficients** | Same spectral LMO, faster Newton-Schulz polynomial | Polar Express (arxiv:2505.16932) |

All admissible. A proposal must name its norm choice (per parameter
group if heterogeneous).

**Interactions worth probing.** Level 2 + nuclear: each CP factor's
update is rank-1-biased, matching the rank-1 atom structure. Level 3
+ trace: removing the gauge often leaves a residual that's naturally
symmetric. Level 1 + modular: standard Muon with per-layer norm
choice driven by heterogeneous parameter geometry (encoder vs
decoder vs bias). The ideator's `framework_justification` should
name the point (axis 1 level, axis 2 norm) and any interaction.

### Primitives (operations the agent can compose)

- `polar(G)` and `newton_schulz_k(G, k)`: the LMO under spectral norm
- `lmo_X(G)`: the LMO under norm `X` (one of the table)
- `cp_decompose(W, rank=r)`: factor a parameter into its CP form
- `cp_hessian(W, batch)`: closed-form Hessian factor under the CP
  decomposition (no empirical Gram)
- `gauge_canonicalise(W, neighbours)`: remove gauge by enforcing
  canonical form (per `vision-tensor-algorithms`)
- `modular_norm_apply(W, layer_norm_map)`: per-layer norm
  specification per Modular Duality

Combinations of the above are the legal proposal space.

### Invariants

- **No per-element state.** Per-element-stateful optimisers (Adam,
  Sophia, Adafactor) spike at sparsifier mask flips
  (`aurora-collapse-audit.md`); the framework excludes them
  structurally.
- **No empirical Gram matrices.** Estimators based on sample
  covariance / running statistics are not admissible. Closed-form CP
  derivations are; that's the structural property of geometry-level
  2+.
- **Width-transfer or gauge-invariance, depending on level.** Level
  1 proposals must preserve width-transfer (modular-norm property);
  level 3+ proposals must preserve the gauge invariance they claim
  to remove.

### Out-of-scope (will be rejected)

- Geometry level 0 (flat) under any norm.
- Per-element-stateful optimisers (Sophia, K-FAC, Shampoo, SOAP,
  Adafactor): violate the "no per-element state" invariant.
- Riemannian on rank-r symmetric PSD: the symmetric `L = R_W`
  variant is not yet validated. Reconsider if a ledger entry
  surfaces evidence.
- Trust-region / proximal methods: not relevant to BAE's structure
  at this stage.
- Hyperparameter sweeps without a framework justification: lr,
  weight decay, schedule are knobs INSIDE a framework, not framework
  alternatives. "lr=3e-3 worked better" is a result, not a proposal.
- Patchwork additions to the loss (extra terms, auxiliary heads):
  not expressible in the primitives above.

### Skeptic's checklist

For each proposal, the skeptic verifies (in order; stop at the first
REJECT):

1. **TN form**: is the operation drawn as a tensor-network diagram,
   given as a quimb construction, or written as an algebraic tensor
   contraction with named indices? If not, REJECT.
2. **Symmetry / identity audit**: did the ideator check for a
   missing symmetry, identity, or gauge before proposing an axis-1
   or axis-2 trick? Either a cited ledger entry, OR an explicit "no
   symmetry available; this is genuinely an optimiser problem". If
   absent, REJECT.
3. **Axis position**: does the proposal name its position on both
   axes (geometry level 1-4, norm from the table)?
4. **Geometry level ≥ 1.**
5. If the proposal claims gauge-awareness (level 3+), does it name
   **which gauge** is being removed?
6. If the proposal claims TN-awareness (level 4), does it name
   **which neighbouring tensors' constraints** inform the update?
7. Does the `framework_justification` address **both** MSE and Hoyer
   density?
8. Is the proposal a near-duplicate of any recent attempt?
9. Does the proposal cite at least one ledger entry it tries to
   exploit, OR explicitly state "no ledger entry exploited
   (greenfield proposal)"?

REJECT if any of 1-6 fails. REVISE if 7-9 fail. APPROVE only if all
nine pass.

## Operating procedure

### Per-round workflow

```text
1. Pick a proposal from proposals.md (or have a fresh ideator generate one
   anchored on a ledger entry).
2. Skeptic pass: dispatch a fresh `doubter` subagent with the 9-item
   checklist from this file's "Skeptic's checklist" section as the eval
   criteria. The embedded `skeptic_precheck` is advisory, not authority.
   Verdict APPROVE → continue. REVISE → fix the proposal and re-check.
   REJECT → drop.
3. Runner: `uv run python workspace/autoresearch/optimizer/orchestrator.py
   <round_id> <proposal_id>`. The orchestrator handles run.sh invocation +
   JSON parsing + attempts.md row + experiment-log skeleton.
4. Curator pass: dispatch a fresh `gardener` subagent with the new
   attempts.md row + the new experiment log + current ledger.md. Ask it
   to update the ledger (new entries, or status changes on existing).
5. Repeat. Termination criteria below.
```

The orchestrator (step 3) is the only deterministic piece. Steps 1, 2,
4 are agent dispatches in your main Claude session — keep them
human-in-the-loop until the workflow proves out.

### Role → subagent map

The four inner-loop roles map to the existing palace agents. Each
round dispatches them as fresh subagents (the orchestrator holds
state in this directory's files; the agents never carry context
across rounds).

| Role | Subagent | What it reads | What it writes |
| --- | --- | --- | --- |
| Ideator | `claude` (fresh, prompted with `context.md` + `ledger.md`) | both files | one proposal as a JSON-or-markdown block to stdout |
| Skeptic | `doubter` (9-item checklist as eval criteria) | the proposal + `ledger.md` | APPROVE / REVISE / REJECT verdict + cited rule |
| Runner | `claude` (invokes `./run.sh` + parses JSON) | the approved proposal | one row in `attempts.md` + the per-round experiment log under `../../../artifacts/experiments/optimizer/` |
| Curator | `gardener` (consolidation pass over the round's artifacts) | the experiment log + `attempts.md` + `ledger.md` | 0–N new entries in `ledger.md`; status updates on existing entries |

The surveyor (Phase 0) is already done; its findings are seeded into
`ledger.md` as `L-2026-05-26-001..005`. The distiller (Phase 2)
runs once at end-of-run via `Agent({subagent_type: "gardener",
prompt: "distil the full ledger into flag candidates for
~/mind-palace/flags/"})`.

### Multi-ideator (within-round parallelism)

Default `K=2`: the ideator role dispatches **two** fresh `claude`
subagents per round. Each gets the same context but is asked for
ONE proposal, with no awareness of the sibling. Both pass through
the skeptic; the runner executes any proposal the skeptic APPROVES
(both, if both pass). Genuine diversity per round, at the cost of
~2× compute per round.

Each ideator is anchored on a different framework corner — by
default ideator-A anchors on **axis-1 (geometry)** and ideator-B on
**axis-2 (norm)** — so the K=2 sweep covers the two-axis design
space symmetrically. The orchestrator may swap to other anchors as
the ledger evolves (e.g. once L-001 is exploited, ideator-A's
anchor might move to "level-4 TN-aware" specifically).

The flag for the general principle:
[~/mind-palace/flags/2026-05-26-tensor-networks-as-universal-frame.md](https://example.invalid)
(carries the meta-form; this section is its BAE operationalisation).

### Run-level termination

The loop stops when **any** of these fire:

1. **Stagnation.** The ledger has not gained a new entry — and no
   existing entry has moved from `unexploited` → `partial` /
   `exploited` — for **5 consecutive rounds**. The signal-per-round
   has gone to zero; either the framework is exhausted or it's
   wrong.
2. **Wall-clock.** 8 hours of orchestrator wall-clock (overnight
   budget). With 5-min per-experiment rounds and ~2× compute for
   K=2 ideators, that's roughly 30–40 rounds.
3. **User stop.** Explicit `STOP` written into this file (the
   orchestrator polls between rounds).

The overnight loop also refuses to start while the hard-kill blocker above
is open. Run `P-000` manually first; do not let a role rationalise a weak
harness into autonomy.

After termination, the distiller runs. A run that fires (1) is the
*expected* successful outcome — the ledger has reached steady state,
and the distiller is what extracts the learning back into the palace.

### Per-round artifacts

Each round writes (at minimum):

- One entry in `attempts.md` (transactional one-liner per proposal;
  K=2 means 2 entries per round, ordered by ideator anchor).
- One experiment log under `../../../artifacts/experiments/optimizer/
  2026-MM-DD-r<NNN>-<proposal_tag>.md` using the H/M/R/L/Surprises
  template (one log per surviving proposal — so 0, 1, or 2 logs per
  round depending on how many passed the skeptic).
- 0–N new entries in `ledger.md` (curator's call).

`/tmp/autoresearch-<round_id>-<proposal_tag>.log` carries the raw
training stdout; the runner cites it in the experiment log's Method
section.

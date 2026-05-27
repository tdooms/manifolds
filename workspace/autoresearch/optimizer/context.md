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
The runner role parses this; the orchestrator drops a per-round
experiment log under
[artifacts/experiments/optimizer/](../../../artifacts/experiments/optimizer/)
(no separate `attempts.md`).

**Default per-round configuration** (locked to the user's anchor):
`autoencoder.kind=composite`, `autoencoder.alpha=0.3`,
`autoencoder.d_hidden=16384`, `autoencoder.d_latent=8192`,
`steps=512` (half the canonical 1024, fits the 5-min budget), Qwen3.5-0.8B
layer 18 MLP activations. Proposals may override the optimizer, or add one
focused structural, sparsification, contraction, or diagnostic knob via
Hydra. They do **not** touch the architecture, alpha, dataset, layer, or
budget unless the framework explicitly authorises it (see "Out-of-scope").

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

## Framework

The rule: stay inside the BAE tensor model and the Muon/Aurora optimizer
family unless a ledger entry proves that frame is wrong.

The framework is wider than a norm-by-geometry grid. Norm choice matters,
geometry level matters, but they are levers inside a tensor program:
exploit symmetries, choose efficient contractions, simplify the
parametrisation, sparsify the right object, then apply Muon-family update
geometry to the degrees of freedom that remain.

### Anchors

Use anchors as proposal generators, not citation garnish.

**Skills**:
[study-bilinear-autoencoders](/home/thomas/mind-palace/skills/study-bilinear-autoencoders/SKILL.md)
for BAE/Hoyer/`C`/kernel trick;
[hall-tensor-algorithms](/home/thomas/mind-palace/skills/hall-tensor-algorithms/SKILL.md)
for lifting, symmetrisation, gauge, CP, Gram recursion;
[workshop-tensor-networks-idioms](/home/thomas/mind-palace/skills/workshop-tensor-networks-idioms/SKILL.md)
for quimb/cotengra contraction discipline;
[workshop-optimizers](/home/thomas/mind-palace/skills/workshop-optimizers/SKILL.md)
for Muon+AdamW;
[garden-autoresearch](/home/thomas/mind-palace/skills/garden-autoresearch/SKILL.md),
[garden-research-workflow](/home/thomas/mind-palace/skills/garden-research-workflow/SKILL.md),
and [garden-compute-priors](/home/thomas/mind-palace/skills/garden-compute-priors/SKILL.md)
for the ledger loop, 5-min signal budget, and napkin cost pass.

**Local reports**:
[ae_optimization_theory.md](../../../artifacts/reports/ae_optimization_theory.md),
[aurora-collapse-audit.md](../../../artifacts/reports/aurora-collapse-audit.md),
[gauge-fix-oscillation.md](../../../artifacts/reports/gauge-fix-oscillation.md),
[2026-05-18-composite-ae-hessian.md](../../../artifacts/experiments/2026-05-18-composite-ae-hessian.md),
[2026-05-18-muon-cpd-stability.md](../../../artifacts/experiments/2026-05-18-muon-cpd-stability.md),
[2026-05-23-gauge-fix-oscillation.md](../../../artifacts/experiments/2026-05-23-gauge-fix-oscillation.md).

**Optimizer literature**:
[Muon is Scalable](https://arxiv.org/abs/2502.16982) and Aurora for the
baseline family;
[Old Optimizer, New Norm](https://arxiv.org/abs/2409.20325),
[Scion](https://arxiv.org/abs/2502.07529), and
[Modular Duality](https://arxiv.org/abs/2410.21265) for norm/LMO choice;
[Polar Express](https://arxiv.org/abs/2505.16932) for faster Newton-Schulz;
[AMUSE](https://arxiv.org/pdf/2605.22432), [SF-NorMuon](https://arxiv.org/abs/2605.23061),
and [The Road Less Scheduled](https://arxiv.org/abs/2405.15682) for
schedule-free Muon stability. Schedule-free ideas are in-scope only when
they name the Muon/Aurora instability they suppress.

### Proposal levers

A proposal may pull one or more levers, but it must name them.

- **Symmetry / quotient**: remove permutation, sign, scaling, CP, or gauge
  slack before optimizing. If the loss is invariant, the optimizer should
  not spend steps moving inside the orbit.
- **Tensor contraction**: rewrite the update, metric, Hessian, or diagnostic
  as a closed-form contraction. Prefer kernel-trick, CP, block, sampled
  upper-triangle, or TN contractions over materialised `xx^T`, full `K`,
  full Hessian, or empirical Gram state.
- **Muon-family geometry**: choose the matrix update geometry, including
  spectral polar, alternative LMOs, modular norms, Polar Express
  coefficients, Aurora row-leverage uniformisation, or AMUSE-style averaged
  gradient evaluation.
- **Sparsification**: improve the live support of `C`, Hoyer density, top-k
  annealing, support freezing, or mask-aware tangent updates. Sparse
  structure is part of the model, not a post-hoc pruning pass.
- **Simplification**: delete representation slack if it carries no signal.
  Prefer a simpler parametrisation, exact quotient, or better sparsifier
  before adding optimizer state.
- **Diagnostics / baselines**: add a narrow check that changes decisions:
  small-run brute-force verification, closed-form vs literal `model(x)`,
  mask-flip audit, gauge-drift audit, Muon-vs-Aurora anchor.

### Metrics

The run optimises against two scalar signals, both read from the
checkpoint's `metrics.json` after the 5-min cutoff:

1. **Validation MSE** (`acts/nmse/mean`, lower is better). Primary.
2. **Hoyer density** (`acts/density/mean`, closer to 0 = sparser).
   Secondary. See
   [study-bilinear-autoencoders](/home/thomas/mind-palace/skills/study-bilinear-autoencoders/SKILL.md).

Every proposal's `framework_justification` must address both signals and
name the predicted trade-off.

**Ranking across rounds** (locked):

- **Pareto-dominance first**: attempt A dominates B iff `A.mse <= B.mse`
  and `A.density <= B.density`, with at least one strict. Dominated
  attempts are never cited as winners.
- **Lexicographic fallback on the Pareto frontier**: among
  non-comparable attempts, lower MSE wins. MSE is the paper number;
  density is the selectivity property to preserve.
- **Baseline comparison**: every proposal is judged against the Aurora
  default (the current `optimizer: aurora` in `train.yaml`), not against
  the previous round.

### Legal primitives

- **Muon geometry**: `polar(G)`, `newton_schulz_k(G, k)`, `lmo_X(G)`,
  `schedule_free_average(base_update)`.
- **Tensor structure**: `cp_factorise(W, rank=r)`, `cp_pullback(update)`,
  `symmetrise(W)`, `gauge_project(W, neighbours)`, `quotient_project(W)`.
- **Sparsity**: `masked_support_project(C, support)`, explicit support
  change rules, Hoyer-aware diagnostics.
- **Contractions**: `kernel_trick_loss`, `blocked_K`,
  `sampled_upper_triangle_K`, `closed_form_hessian_factor`.

Combinations are legal when the contraction and cost are explicit.

### Invariants

- **Tensor form first**: every proposal must be expressible as a TN diagram,
  a quimb/cotengra construction, or an algebraic contraction with named
  indices.
- **Efficient contraction**: no materialised `xx^T` batches, full Hessian,
  full empirical Gram, or full dense `K` unless the napkin pass proves it is
  within budget.
- **Muon-family default**: matrix params stay on Muon/Aurora-style updates;
  scalar and bias params stay on AdamW unless a proposal names the reason to
  deviate.
- **No optimizer state outside the tensor/Muon frame**: Adam-like state for
  matrix params, Sophia, and Adafactor are excluded by per-coordinate state;
  K-FAC, Shampoo, and SOAP are excluded by dense statistical preconditioner
  state and empirical-Gram dependence. AdamW remains the scalar/bias half of
  the canonical Muon split. Excluded methods can appear only as one-off
  diagnostic baselines.
- **Sparsity contract**: proposals that touch `C` must say whether they keep
  the current support, change support, or change the sparsifier.
- **Ledger hook**: every proposal cites a ledger entry, a local report, or a
  paper above. Greenfield proposals must state the missing ledger entry they
  would create if the run is informative.

### Out-of-scope

- Hyperparameter-only sweeps: learning rate, weight decay, warmup, schedule,
  and momentum are calibration knobs, not ideas.
- Patchwork loss additions: extra loss terms, auxiliary heads, or penalties
  that do not arise from the tensor framework.
- Flat vector optimizers as candidates. They can run only as diagnostic
  baselines.
- Dense state that fights sparse mask flips or gauge orbits.
- Riemannian rank-r PSD methods unless a ledger entry validates the symmetric
  `L = R` variant for this BAE setting.

### Skeptic's checklist

For each proposal, the skeptic verifies in order:

1. **Source hook**: does it cite a ledger entry, local report, skill, or
   paper?
2. **Lever**: does it name which lever(s) it pulls?
3. **Tensor form**: is the operation a TN, quimb/cotengra construction, or
   algebraic contraction with named indices?
4. **Cost**: does it avoid materialising product tensors, dense Hessians,
   full empirical Grams, and other budget-breaking state?
5. **Symmetry**: does it exploit a symmetry, quotient a gauge, or explicitly
   state why no symmetry is active?
6. **Muon compatibility**: does it remain inside Muon/Aurora-family updates,
   with AdamW only for scalar/bias params?
7. **Sparsity**: does it predict the effect on Hoyer density and `C` support?
8. **MSE**: does it predict the effect on validation MSE?
9. **Novelty**: is it distinct from recent proposals and not optimizer soup?

REJECT if any of 1-6 fails. REVISE if 7-9 fail. APPROVE only if all nine
pass.

## Operating procedure

### Per-round workflow

```text
1. Pick a proposal from `proposals/` (or have a fresh ideator generate
   one anchored on a `ledger/` entry, written as a new file
   `proposals/P-NNN-<slug>.md`).
2. Skeptic pass: dispatch a fresh `doubter` subagent with the 9-item
   checklist from this file's "Skeptic's checklist" section as the eval
   criteria. The proposal's embedded `skeptic_precheck` is advisory, not
   authority. Verdict APPROVE → continue. REVISE → edit the proposal
   file and re-check. REJECT → drop.
3. Runner: `uv run python workspace/autoresearch/optimizer/orchestrator.py
   <round_id> <proposal_id>`. The orchestrator handles run.sh invocation,
   JSON parsing, and per-round experiment-log creation under
   `artifacts/experiments/optimizer/`. The experiment log IS the attempt
   record — no separate `attempts.md`.
4. Curator pass: dispatch a fresh `gardener` subagent with the new
   experiment log + current `ledger/` contents. Ask it to add new
   `ledger/L-YYYY-MM-DD-NNN-<slug>.md` entries (one file per identity)
   or edit existing files' Status / Linked-attempts sections.
5. Repeat. Termination criteria below.
```

The orchestrator (step 3) is the only deterministic piece. Steps 1, 2,
4 are agent dispatches in your main Claude session. Keep them
human-in-the-loop until the workflow proves out.

### Role → subagent map

The four inner-loop roles map to the existing palace agents. Each
round dispatches them as fresh subagents (the orchestrator holds
state in this directory's files; the agents never carry context
across rounds).

| Role | Subagent | What it reads | What it writes |
| --- | --- | --- | --- |
| Ideator | `claude` (fresh, prompted with `context.md` + all files under `ledger/`) | both | one proposal as a new file under `proposals/P-NNN-<slug>.md` |
| Skeptic | `doubter` (9-item checklist as eval criteria) | the proposal file + `ledger/` | APPROVE / REVISE / REJECT verdict + cited rule |
| Runner | `claude` (invokes `orchestrator.py` + parses JSON) | the approved proposal | per-round experiment log under `../../../artifacts/experiments/optimizer/` |
| Curator | `gardener` (consolidation pass over the round's artifacts) | the experiment log + `ledger/` | 0–N new `ledger/L-*.md` files; status updates on existing files |

The surveyor (Phase 0) is already done; its findings are seeded into
`ledger/` as `L-2026-05-26-001..005`. The distiller (Phase 2)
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

Each ideator is anchored on a different lever. By default ideator-A
anchors on **symmetry / quotient / tensor contraction**, while ideator-B
anchors on **Muon-family geometry / sparsification / simplification**.
The orchestrator may rotate anchors as the ledger evolves, e.g. split
tensor contraction from symmetry once both have live entries.

### Run-level termination

The loop stops when **any** of these fire:

1. **Stagnation.** The ledger has not gained a new entry, and no
   existing entry has moved from `unexploited` → `partial` /
   `exploited`, for **5 consecutive rounds**. The signal-per-round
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
*expected* successful outcome: the ledger has reached steady state,
and the distiller extracts the learning back into the palace.

### Per-round artifacts

Each round writes (at minimum):

- One experiment log per surviving proposal under
  `../../../artifacts/experiments/optimizer/YYYY-MM-DD-r<NNN>-<proposal_tag>.md`
  using the H/M/R/L/Surprises template. The log IS the attempt record
  — there is no separate `attempts.md`. K=2 ideation means 0, 1, or 2
  logs per round depending on how many proposals passed the skeptic.
- 0–N new files under `ledger/L-YYYY-MM-DD-NNN-<slug>.md` (curator's
  call). Status updates on existing identities edit the existing
  file in place; the filename never changes.

`/tmp/autoresearch-<round_id>-<proposal_tag>.log` carries the raw
training stdout; the runner cites it in the experiment log's Method
section.

`/tmp/autoresearch-<round_id>-<proposal_tag>.log` carries the raw
training stdout; the runner cites it in the experiment log's Method
section.

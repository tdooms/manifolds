# BAE Codebase Improvement Audit

**Date**: 2026-06-07
**Scope**: `src/bae`, `tests`, `workspace`, `README.md`, `pyproject.toml`, and tracked experiment/report artifacts.
**Mode**: line-oriented improvement audit, not a patchset.

This is a consolidation document. It names the codebase changes that would make
BAE smaller, more unified, more data-contract driven, and more functional. I am
using the palace smell taxonomy explicitly:

- `study-bilinear-autoencoders`: keep the bilinear form / tensor representation as the design center.
- `garden-python-style`: inline first, three-call-site rule, pure functions where possible, no helper theater.
- `garden-data-organization`: parquet/feather for tabular data, safetensors for tensors, YAML for run/config sidecars, explicit schemas.
- `garden-project-organization`: transient vs production, prepare/plot split, one discoverable location for paper artifacts.
- `garden-experiment-logs`: one directory per run, `log.md` plus `meta.yaml`, queryable metrics sink.
- `garden-naming`: no type suffixes, no module-level math notation, `d_` and `n_` prefixes where dimensions/counts are introduced.
- `workshop-dataframes-idioms`: polars lazy first, no `.to_list()` / row loops except at human/API boundaries.
- `workshop-pytorch-idioms`: explicit device/dtype contracts, no hard `.cuda()` in reusable code, no gradient leaks.
- `workshop-figure-files`: figure files load, call utilities, build Plotly, save. Metric math belongs upstream.
- `workshop-test-writing`: property tests for math, artifact contract tests for pipelines, no tolerance weakening.

## Executive Read

The core mathematical code is smaller and better than the surrounding pipeline.
The main debt is not that `sym_gram`, `tile_recon_sq`, or `forms` are the wrong
objects. Those are the right objects. The debt is around them:

1. Experimental variants are now leaking into permanent model classes.
2. Artifact formats are mixed between JSON caches, CSV mirrors, feather tables,
   safetensors, loose per-latent files, and checkpoint-local mutable state.
3. CLI modules do too many jobs at once: discovery, compute, cache, DB upsert,
   presentation, and side-effect orchestration live in the same files.
4. Some paper/figure files still compute metrics inline rather than calling
   library functions.
5. Device handling is inconsistent: reusable code still hardcodes `.cuda()` and
   `torch.autocast("cuda")`.
6. The workspace contains useful conclusions encoded as scripts. Those should be
   promoted to experiment logs, then the scripts should be deleted.
7. Documentation is stale in a few places and describes files that no longer
   exist.

The codebase wants one cleanup pass with this north star:

> Keep the tensor math. Delete legacy experiments. Make every artifact a typed
> contract. Move orchestration out of compute. Move figure math out of figures.

## Highest Priority Changes

### P0. Decide the permanent density penalty and delete the losing variants

`MatrixQuadratic` and `MatrixComposite` are useful A/B scaffolding, but they
should not remain permanent classes by default. Current duplication:

- `src/bae/model/composite.py:104-124`: `MatrixQuadratic.loss_fn`.
- `src/bae/model/composite.py:127-142`: `MatrixComposite.loss_fn`.

The two `loss_fn` bodies are identical. That was a reasonable short-term choice
while testing matrix-Hoyer, but the palace rule is one canonical implementation.

Recommended end state:

- If matrix-Hoyer wins, make it the canonical `Composite`/`Quadratic` penalty or
  add one explicit `density_penalty: lifetime | matrix` config field.
- If it loses, delete `MatrixQuadratic` and `MatrixComposite`.
- Do not keep two subclasses whose only difference is a density formula.
- Do not add compatibility loaders for old checkpoints unless explicitly needed.

This is the most direct legacy-code removal available.

### P0. Stop mutating checkpoints for evaluation caches

`evaluate` writes `metrics.json` into each checkpoint directory:

- `src/bae/cli/evaluate.py:180-207`: load and write checkpoint-local cache.
- `src/bae/cli/evaluate.py:307-310`: writes after evaluation.

This makes evaluation a side effect on a weights artifact. It also makes the
autoresearch harness depend on a mutable JSON file:

- `workspace/autoresearch/optimizer/run.sh:77-95`: calls `evaluate`, then reads
  `metrics.json`.

Recommended end state:

- Checkpoints contain only `model.safetensors`, architecture config, and source
  provenance.
- Evaluation rows live under `artifacts/evals/` as parquet. One row per eval id.
- Optional run-local metadata lives in `artifacts/evals/<eval-id>/meta.yaml`.
- Remove the checkpoint-local `metrics.json` cache.
- Update `run.sh` to read the comparison parquet or a run-local eval parquet,
  not checkpoint-local JSON.

This is a data-boundary fix and a legacy fix at the same time.

### P0. Turn `workspace/transient` scripts into logs, then delete them

Current local transient scripts. `git ls-files` shows these are not tracked, so
the cleanup is still worth doing for the shared workspace but does not affect the
tracked tree until a script is promoted:

- `workspace/transient/eval_ab.py`: superseded by `uv run evaluate --scope weight --pairwise`.
- `workspace/transient/matrix_hoyer.py`: result belongs in an experiment log and
  should feed the P0 density decision.
- `workspace/transient/ab_auroralr.py`: superseded by `train` plus experiment log.
- `workspace/transient/ab_dataprecond.py`: belongs in optimizer experiment logs.
- `workspace/transient/pp_ab.py`: belongs in optimizer experiment logs or should be dropped.
- `workspace/transient/bench_optimizers.py`: benchmark result belongs in `artifacts/experiments/optimizer/`.
- `workspace/transient/smoke_naturalcp.py`: smoke result belongs in optimizer logs.
- `workspace/transient/measure_naturalcp.py`: diagnostic result belongs in optimizer logs.
- `workspace/transient/linear_decoder_ablation.py`: already produced a proper tracked
  experiment directory at
  `artifacts/experiments/linear-decoder-sanity/2026-06-06-linear-decoder-sanity/`.

Recommended end state:

- Keep `workspace/autoresearch/optimizer/` as research-grade if that thread is active.
- Delete `workspace/transient/*.py` after each script has either:
  - a corresponding `artifacts/experiments/.../log.md` plus `meta.yaml`, or
  - a clear "drop this thread" note.
- Delete `workspace/transient/*.log`. Ad-hoc logs belong in `artifacts/scratch/`
  or the experiment run directory, not next to scripts.

This is the single biggest legacy cleanup.

### P1. Define artifact schemas and enforce them in tests

Current artifact formats are individually sensible but not one contract:

- Activation cache: `manifest.json`, `sequences.safetensors`, `shard_*.safetensors`
  in `src/bae/data.py:50-72` and `src/bae/data.py:75-121`.
- Checkpoint: `config.json`, `model.safetensors`, `source.json` in
  `src/bae/model/base.py:167-179` and `src/bae/cli/train.py:85-87`.
- Evaluation DB: `comparison.parquet` plus CSV mirror in
  `src/bae/cli/evaluate.py:340-357`.
- Atlas: `index.feather`, `index.json`, `vocab.json`, `curated.json`,
  `clusters.json`, `latent_*.feather`, `latent_*.json` in
  `src/bae/analysis/atlas.py:213-256`.
- Experiment logs: good `log.md` plus `meta.yaml` pattern already present in
  `artifacts/experiments/linear-decoder-sanity/...`.

Recommended end state:

- Keep tensors in safetensors.
- Keep tabular metrics and atlas tables in parquet or feather.
- Keep run provenance in `meta.yaml`.
- Keep JSON only where a static browser or Claude prompt boundary actually needs JSON.
- Add schema tests for every artifact writer.
- Add atomic write discipline to multi-file writers.

The data contract should be testable without loading a real model.

### P1. Split CLI orchestration from compute and storage

The CLI files are functional, but they mix too many responsibilities:

- `src/bae/cli/evaluate.py` is 517 lines and contains checkpoint discovery,
  cache keying, activation loading, metric execution, DB upsert, table printing,
  pairwise printing, and argparse.
- `src/bae/cli/atlas.py` contains atlas compute, tokenizer vocabulary creation,
  UMAP, file layout decisions, curation merge, argparse, and timing.
- `src/bae/cli/cluster.py` contains prompt construction, dataframe conversion,
  Claude call shape, cluster artifact writing, and index refresh.
- `src/bae/cli/collapse.py` contains a metric (`inherited`) and the whole Plotly report.

Recommended end state:

- Compute functions live in `bae.analysis`.
- Artifact I/O functions live in the analysis module that owns the artifact.
- CLI `main()` functions parse arguments and call one or two library functions.
- Presentation printing is a final boundary, not interleaved with computation.

This reduces conditionals because each function serves one mode.

## Data Formats And Handling

### Activation Cache

Current good parts:

- Token-flat cache is the right universal interface.
- `write_shards` writes `manifest.json` last, so partial extracts lack the complete sentinel.
- `Activations.__iter__` validates manifest fields against requested metadata.
- Tensor columns use safetensors.

Issues:

- `write_shards` writes directly into the destination directory
  (`src/bae/data.py:86-121`). A failed write can leave mixed old/new shard state.
- `Activations.__iter__` silently drops the trailing non-full chunk in each shard:
  `src/bae/data.py:61-63`.
- Manifest validation is inline and partial, not a named schema:
  `src/bae/data.py:51-57`.
- `sequences` is optional by writer behavior but accessed as a guaranteed property:
  `src/bae/data.py:69-72`.
- `write_shards` accepts any 3- or 4-tuple, but the shape/dtype contract is not
  asserted before writing.

Recommendations:

- Write to a temporary sibling directory, then atomically rename to the final path.
- Add an activation-cache schema test:
  - manifest has required fields,
  - shard count matches total tokens,
  - all shard columns have equal length,
  - `seq_idx,pos` are integer tensors,
  - `total_tokens` equals the sum over shards.
- Decide whether incomplete final chunks should be yielded, dropped explicitly,
  or disallowed by writer padding. Today it is implicit.
- Make `sequences` presence explicit in the manifest and raise a named error if
  downstream code asks for it when absent.

### Checkpoints

Current good parts:

- `model.safetensors` is the right tensor format.
- `Autoencoder.from_path` is strict about state dict keys.
- Training refuses to overwrite an existing `model.safetensors`.

Issues:

- Checkpoint config is JSON and run provenance is split into `source.json`:
  `src/bae/model/base.py:170-178`, `src/bae/cli/train.py:85-87`.
- `Config.name` omits `alpha` and `d_hidden` by design:
  `src/bae/model/base.py:65-74`. That is fine for canonical recipes, but bad for
  experiments unless tags are disciplined.
- Promotion deletes the destination before copying:
  `src/bae/cli/train.py:92-96`.
- Checkpoint directories are later mutated by `evaluate` via `metrics.json`.

Recommendations:

- Keep `model.safetensors`.
- Prefer `config.yaml` and `source.yaml` for human provenance, unless the
  static browser or external tooling truly requires JSON.
- Move eval caches out of checkpoints.
- Make promotion no-clobber or copy to a temp directory before replacing.
- If names keep omitting `alpha`, enforce tags on non-canonical `alpha` runs or
  add a separate run id in `meta.yaml`.

### Evaluation Data

Current good parts:

- `comparison.parquet` is the right queryable sink.
- Weight metrics are now the default; activation metrics and SVD-style work are
  opt-in.
- Cache keys include checkpoint fingerprint and metric version.

Issues:

- Checkpoint-local `metrics.json` is mutable side-effect state.
- `_scalar` JSON-serializes nested metadata into strings:
  `src/bae/cli/evaluate.py:88-92`, then `_record_from_cache` flattens everything:
  `src/bae/cli/evaluate.py:314-337`.
- `_upsert_db` uses `.to_list()`:
  `src/bae/cli/evaluate.py:346`.
- CSV mirror is always written:
  `src/bae/cli/evaluate.py:355-356`.
- `HEADLINE_COLUMNS` still contains metric names that no longer appear in the
  current metric implementation, for example `acts/antisym_nmse/mean`:
  `src/bae/cli/evaluate.py:42-57`.

Recommendations:

- Store eval records as one parquet table, plus optional `meta.yaml` per eval.
- Drop the CSV mirror by default. Add `--csv` if a human export is needed.
- Use polars joins/anti-joins instead of `.to_list()` membership.
- Delete stale headline columns.
- Consider a small `EvalRecord` patito schema or at least a test that asserts
  required columns and dtypes.

### Atlas / Manifold Data

Current good parts:

- `atlas.sample`, `atlas.describe`, `atlas.pack`, `atlas.write` are a good pipeline shape.
- Polars DataFrames are the right representation for per-token and per-latent rows.
- Preserving `curated.json` and `clusters.json` prevents losing Claude labeling work.

Issues:

- `atlas.write` writes many files directly to the final directory:
  `src/bae/analysis/atlas.py:237-256`.
- `write_per_latent` writes both `latent_*.feather` and `latent_*.json`:
  `src/bae/analysis/atlas.py:213-234`. That makes the per-latent JSONs a second
  source of truth for histograms/neighbours.
- `write_per_latent` uses `iter_rows` and `.to_list()`:
  `src/bae/analysis/atlas.py:224-234`.
- `sample` stores `global_idx` as float32 and asserts `< 2**24`:
  `src/bae/analysis/atlas.py:71-103`. The comment is honest, but the representation
  is still a fragile encoding of an integer.
- `sample` collects all `seq_idx` and `pos` arrays in Python lists:
  `src/bae/analysis/atlas.py:77-105`.
- `pack` assumes `sequences` exists and is indexable:
  `src/bae/analysis/atlas.py:184-210`.

Recommendations:

- Make `index.feather` or `latents.feather` the only source of per-latent metadata.
- Generate `latent_*.json` only if the frontend cannot read list/array columns.
- Write atlas output into a temp directory, then atomically swap, while preserving
  curation files by copying them into the temp output before the swap.
- Store integer global indices as int64, or avoid global index storage by retaining
  `seq_idx,pos` in the reservoir directly.
- Add atlas schema tests:
  - `index.feather` columns and dtypes,
  - every indexed latent has a matching per-latent data file,
  - curation files survive rebake,
  - context arrays have fixed width.

### Experiment Logs

Current good parts:

- `artifacts/experiments/linear-decoder-sanity/...` is the right pattern:
  `log.md`, `meta.yaml`, `metrics.feather`, figure, citable flag.
- Templates exist under `artifacts/experiments/_template/`.

Issues:

- Several transient scripts have no corresponding experiment log.
- Autoresearch logs can be created with TODO sections by
  `workspace/autoresearch/optimizer/orchestrator.py:138-185`. That is fine only
  if the curator pass is actually run.
- `orchestrator.py` writes only markdown, not a `meta.yaml` sidecar:
  `workspace/autoresearch/optimizer/orchestrator.py:118-187`.

Recommendations:

- Every concluded experiment gets `log.md` and `meta.yaml`.
- Autoresearch `orchestrator.py` should write `meta.yaml` beside the markdown.
- TODO-filled logs should be marked `status: incomplete` or similar until curated.
- Delete transient scripts after their result is logged.

## Model Layer

### `src/bae/model/base.py`

Good:

- `density` is a simple, reusable mathematical primitive.
- `Autoencoder.loss_fn` unifies bilinear and vector reconstruction through the
  `(recon_sq, cross, target)` triple.
- `from_path` is strict and simple.

Issues and improvements:

- `Config` is a mixed architecture/training bag:
  `kind`, `d_model`, `d_latent`, `d_hidden`, `alpha`, `tags`, `k` at
  `src/bae/model/base.py:49-60`. It is still useful because `name` is behavior,
  but `alpha` and `tags` are not architecture. If experiment naming remains
  brittle, split run metadata out rather than adding more fields.
- `self.composition: nn.Linear | None` in the base class
  (`src/bae/model/base.py:89`) forces downstream conditionals. A cleaner
  representation is to keep bilinear-only functions typed to `Primitive |
  Composite` and not expose composition on the base class. If that makes type
  checking worse, keep the optional field but treat it as a known concession.
- `forward` uses `assert` for runtime validation:
  `src/bae/model/base.py:108-110`. Use an explicit `ValueError` if this is a
  public API boundary.
- `fit` hardcodes `.cuda()`:
  `src/bae/model/base.py:146`. Pass device or move the cache batch to the
  model's parameter device.
- `fit` handles wandb logging:
  `src/bae/model/base.py:150-155`. For purity, return metrics or accept a
  logging callback. The model method should not know wandb exists.
- `save` writes directly to final files:
  `src/bae/model/base.py:174-179`. Use a temp directory for multi-file checkpoint writes.

Function-level notes:

- `density`: keep. Consider clamping only at presentation boundaries, not in the
  math, because >1 due to bf16 is useful diagnostic information.
- `Config.__post_init__`: keep if tags may arrive as a list from Hydra.
- `Config.name`: good, but the omission of `alpha` needs stronger run-id discipline.
- `Autoencoder.sparsify`: good contract.
- `Autoencoder.loss_fn`: good abstraction boundary.
- `Autoencoder.fit`: biggest purity/device smell in this file.
- `Autoencoder.from_config/from_path/save`: good minimal surface, but update the
  artifact format if moving config/source to YAML.

### `src/bae/model/composite.py`

Good:

- `Composite.importance` is the right gauge-invariant score.
- `Composite.reconstruction` uses the shared `tile_recon_sq`, not a separate
  materialized Gram path.
- `canonicalize_` is a clear in-place gauge fix.

Issues and improvements:

- `Composite.reconstruction` hardcodes CUDA autocast:
  `src/bae/model/composite.py:71`. This will behave poorly on CPU. Gate autocast
  by device type or let caller choose dtype/device.
- `tile_pairs` is a Python list made per instance:
  `src/bae/model/composite.py:32-33`. This is fine, but the same pattern appears
  in `Primitive`. Do not abstract it unless a third independent use appears.
- `Quadratic.sparsify` is a clean subclass because "same architecture, no
  sparsifier" is behavior, not only a flag:
  `src/bae/model/composite.py:95-101`.
- `MatrixQuadratic` and `MatrixComposite` are temporary experiment variants. See P0.

Function-level notes:

- `Composite.__init__`: keep. The repeated 4 lines with `Primitive` are acceptable.
- `Composite.sparsify`: keep.
- `Composite.importance`: keep and test against a direct perturbation formula if not already covered.
- `Composite.encode`: keep.
- `Composite.reconstruction`: fix device/autocast.
- `Composite.canonicalize_`: keep. Add a test that all represented `B_k` remain invariant for dense and sparse `C`.
- `Matrix*loss_fn`: delete or express through one canonical penalty option.

### `src/bae/model/primitive.py`

Good:

- Small and direct.
- Uses `tile_recon_sq`, which is the right shared math.

Issues:

- Docstring says `Composite extends this class` at `src/bae/model/primitive.py:5-7`,
  but current `Composite` is a sibling. This is stale documentation.
- Same tile construction as `Composite`, but two call sites is not enough to add a helper.

Recommendation:

- Fix the docstring. Keep the code shape.

### `src/bae/model/baseline.py`

Good:

- The baseline fits the parent `loss_fn` through the reconstruction triple.
- Tied init is clear.

Issues:

- `self.k = config.k` can be `None`, then `pre.topk(self.k, ...)` fails later:
  `src/bae/model/baseline.py:17-31`. Validate in `__init__`.
- If `k > d_latent`, fail in `__init__`, not inside `topk`.

Recommendation:

- Add explicit `k` validation.

### `src/bae/model/reconstruct.py`

Good:

- This is the cleanest file in the repo.
- `sym_gram` and `tile_recon_sq` are the right production primitives.

Issues:

- `tile_recon_sq` initializes `recon_sq = 0` at `src/bae/model/reconstruct.py:38`.
  This is harmless but technically begins as an int. It can stay, or become
  `None` plus first assignment if type tooling complains.

Recommendation:

- Keep as-is unless type checking forces a change.

## Analysis Layer

### `src/bae/analysis/metrics.py`

Good:

- Weight metrics and activation metrics are now separated by cost.
- Pair redundancy metrics are default, which matches the latest user intent.
- `_accumulate` does the right two-pass streaming for centered activation density.
- `cross_gram` is the right shared bilinear similarity primitive.

Issues and improvements:

- `metrics.py` now owns multiple domains: forms/eigenspectra, cross-AE similarity,
  row leverage, condition numbers, weight rollups, activation rollups. It is still
  readable, but it is nearing the point where compute families should split.
- `_is_bilinear` uses concrete type dispatch:
  `src/bae/analysis/metrics.py:195-196`. That is acceptable if there are only two
  bilinear classes, but it is exactly the kind of conditional that grows with new
  model kinds.
- `_matrix_weights` switches between bilinear and baseline:
  `src/bae/analysis/metrics.py:199-207`. This is a candidate for a model method
  only if another analysis path needs the same matrix inventory.
- `cross_ae_similarity` recomputes self grams every call:
  `src/bae/analysis/metrics.py:283-285`. Fine for one pair; inefficient for a sweep.
  `figures/similarity.py` already caches self grams.
- `hungarian` converts to numpy for SciPy:
  `src/bae/analysis/metrics.py:127`. This is an acceptable library boundary.
- `forms` has a dense fallback:
  `src/bae/analysis/metrics.py:66-68`. It is justified for dense `C`, but should
  stay opt-in at call sites if run over many latents.

Recommendations:

- Keep `forms`, `cross_gram`, `weight_summary`, and `activation_summary` as the
  public analysis surface for now.
- If this file grows again, split by domain:
  - `forms.py`: `forms`, `trace_norm_share`, `encoder_support`.
  - `similarity.py`: `cross_gram`, `frobenius`, `hungarian`, `cross_ae_similarity`.
  - `summaries.py`: weight and activation rollups.
- Add property tests:
  - `cross_gram(a, b) == cross_gram(b, a).T`.
  - `forms` eigenvalues match explicit dense `B_k` on tiny cases.
  - `weight_summary(expensive=False)` does not include SVD keys.
  - pair counts are invariant under `canonicalize_`.

Function-level notes:

- `forms`: keep. Consider moving dense fallback into a named branch if a caller
  needs to reason about cost.
- `trace_norm_share`: keep.
- `encoder_support`: keep, but type the AE as `Composite`.
- `cross_gram`: keep. It is the central similarity primitive.
- `frobenius`: keep.
- `off_diagonal_mean`: keep only because figures use it. If only one caller remains, inline.
- `hungarian`: keep.
- `row_leverage`, `row_leverage_stats`, `effective_rank`, `stable_rank`: expensive metrics, keep opt-in.
- `khatri_rao_conditioning`: expensive, keep opt-in.
- `_normalise_tokens`: keep, but if a third caller appears, consider making it public.
- `_is_bilinear`, `_matrix_weights`, `_latent_gram`: watch these. They are conditional concentration points.
- `_accumulate`: keep.
- `cross_ae_similarity`: good pairwise API.
- `weight_summary`: good, but should be the only place pair redundancy defaults live.
- `activation_summary`: good, but add empty-acts validation.

### `src/bae/analysis/atlas.py`

Good:

- The pipeline is naturally functional until `write`.
- `sample`, `describe`, and `pack` return DataFrames rather than mutating files.

Issues and improvements:

- `sample` takes untyped `ae, cache`:
  `src/bae/analysis/atlas.py:39-41`. Type these as `Composite` and `Activations`.
- `sample` uses a float global index:
  `src/bae/analysis/atlas.py:71-103`.
- `write_per_latent` and `write` are side-effect-heavy:
  `src/bae/analysis/atlas.py:213-256`.
- `write_per_latent` returns a Python `set` of token IDs from `.to_list()`:
  `src/bae/analysis/atlas.py:234`.
- `describe` mutates a cloned similarity matrix in place with `fill_diagonal_`:
  `src/bae/analysis/atlas.py:170`. It is local and fine, but name the clone if
  this becomes hard to read.
- `pack` creates a browser-oriented fixed-width context array, which is good,
  but the artifact schema is not asserted anywhere.

Recommendations:

- Keep `sample`, `describe`, `pack` as pure functions.
- Replace `write_per_latent` with a writer that consumes a typed payload and uses
  atomic directory writes.
- Make `write` preserve curation files intentionally by copying them forward.
- Delete per-latent JSONs if the frontend can read the same data from `index.feather`.

### `src/bae/analysis/curation.py`

Good:

- Claude calls are isolated to this module.
- `_context_rows` uses polars lazy operations for the heavy text assembly.

Issues:

- `claude_json` trusts a regex JSON extraction and type schema is only documentary:
  `src/bae/analysis/curation.py:66-78`.
- `_context_rows` builds `vocab_df` from Python dict lists:
  `src/bae/analysis/curation.py:95`. Fine at the API boundary, but it should be
  understood as a boundary.
- `_context_rows` uses `iter_rows` to assemble prompt strings:
  `src/bae/analysis/curation.py:104-108`. This is acceptable because prompt text is
  a human/API boundary.
- `curate_describe` coerces missing labels to `"(unlabeled)"`:
  `src/bae/analysis/curation.py:123-127`. This is an honest boundary fallback, but
  the result should also log missing ids.

Recommendations:

- Validate Claude JSON shape explicitly before returning.
- Return both labels and a list of missing ids.
- Keep prompt rendering close to the Claude boundary. Do not over-abstract it.

### `src/bae/analysis/clusters.py`

Good:

- Pure compute, no I/O, no Claude, no prompt.
- Sklearn/numpy boundary is clear and small.

Issues:

- `cluster_points` does not validate `k` against sample count.
- `cluster_stats` assumes required columns and equal length.

Recommendations:

- Add explicit validation for `k`, columns, and `cluster_id.shape[0]`.
- Add a schema test for cluster output columns.

## Training Layer

### `src/bae/train/aurora.py`

Good:

- Vendored optimizer is clearly documented.
- The optimizer wrapper isolates Aurora behind `.step()`.

Issues:

- `assert` is used for public/runtime validation:
  `src/bae/train/aurora.py:28` and `src/bae/train/aurora.py:119`.
- The vendored nature argues against aggressive style edits unless there is a bug.

Recommendations:

- Keep vendored code mostly intact.
- If editing, replace public-shape asserts with `ValueError`.
- Add a short "vendored, intentionally not fully palace-styled" note if needed.

### `src/bae/train/auroralr.py`

Good:

- The optimizer is conceptually central to current training.
- State is small and chart-local.

Issues:

- Identifier names `L`, `R_W`, `U`, `V`, `gU`, `gV` violate palace naming
  preferences at function boundaries:
  `src/bae/train/auroralr.py:41-74`.
- `_INV_SQRT2` is a trivial constant:
  `src/bae/train/auroralr.py:30`.
- `assert` validates constructor input:
  `src/bae/train/auroralr.py:43`.

Recommendations:

- Rename signature parameters to `left`, `right` or `left_weight`, `right_weight`.
- Inline `2 ** -0.5` or name it only inside the tight chart block if readability needs it.
- Replace constructor assert with `ValueError`.

### `src/bae/train/sparsifier.py`

Good:

- `topk_mask` is simple and tested.
- The AE owns importance scoring, sparsifier owns scheduling and top-k.
- Boundary values (`support=1`, `row_floor=0`) are clean.

Issues:

- `_Mask` is a tiny wrapper but earned by PyTorch parametrization API.
- `Sparsifier.items` is an untyped tuple list:
  `src/bae/train/sparsifier.py:53-57`.
- `_mask_optimizer_state` uses `isinstance(value, Tensor)`:
  `src/bae/train/sparsifier.py:71-78`. This is a pragmatic optimizer-state boundary.
- `len(starved)` on a Tensor:
  `src/bae/train/sparsifier.py:106`. Works, but `starved.numel()` is clearer.

Recommendations:

- Keep the class. A dataclass would not improve this.
- Add type aliases for the item tuple only if type checking becomes painful.
- Use `starved.numel()` for the row-floor branch.
- Add a regression test for optimizer-state masking across AuroraLR and Muon if
  both are used in production.

## CLI Layer

### `src/bae/cli/train.py`

Good:

- Hydra is the right interface for training.
- Cache token count is checked before training.
- Existing checkpoint overwrite fails.
- HF repo format now crashes if unset and push is requested.

Issues:

- Hard `.cuda()` at `src/bae/cli/train.py:54-57`.
- Optimizer construction assumes every trained model has `left`, `right`, and
  `composition`:
  `src/bae/cli/train.py:66-71`. This breaks `baseline` and `atomic`, despite docs
  advertising those kinds.
- Promotion deletes the destination before copying:
  `src/bae/cli/train.py:92-96`.
- Training writes only wandb metrics, not a local `metrics.parquet` sink.
- `source.json` records only model/layer/hook, not dataset info:
  `src/bae/cli/train.py:85-87`.

Recommendations:

- Add `device` to train config or infer once and use `.to(device=device, dtype=dtype)`.
- Build optimizers by model kind:
  - bilinear with composition: AuroraLR on left/right, Muon on composition.
  - atomic: AuroraLR on left/right only, or a named fallback.
  - baseline: Muon or AdamW according to the canonical optimizer rule.
- Do not silently support a kind if the optimizer contract is not defined.
- Use no-clobber promotion or temp-copy plus rename.
- Write a run directory with `meta.yaml` and `metrics.parquet`.

### `src/bae/cli/extract.py`

Good:

- Thin HF extraction layer over `write_shards`.
- Refuses to overwrite an existing complete cache.

Issues:

- `model.model.layers[cfg.layer]` assumes Llama/Qwen/Gemma internals:
  `src/bae/cli/extract.py:37`.
- Forward hook uses a lambda side effect:
  `src/bae/cli/extract.py:39-40`.
- `stream` is nested and stateful:
  `src/bae/cli/extract.py:49-61`.
- No explicit tokenizer pad-token fallback. If Qwen is fine, okay, but README
  advertises Gemma/Llama too.

Recommendations:

- Keep thinness. Do not invent a generic extraction abstraction yet.
- Add a tiny helper for resolving hook target only when supporting more model families.
- Add an extraction smoke test with a fake model or isolate `write_shards` tests
  if a fake HF stack is too much.

### `src/bae/cli/evaluate.py`

Good:

- Latest default split is correct: weight-only by default, activations opt-in,
  expensive weight metrics opt-in.
- Checkpoint discovery supports roots and filters.
- Activation batches are loaded once per activation source group.

Issues:

- Monolithic file with too many responsibilities.
- Checkpoint-local mutable `metrics.json`.
- Stale headline columns.
- `.to_list()` in `_upsert_db`.
- `argparse` across several CLIs while the project prefers typer.
- `_normalise_cache` is called repeatedly inside `needs_acts`:
  `src/bae/cli/evaluate.py:474-478`.

Recommendations:

- Keep the simple flags from the recent fix.
- Move checkpoint discovery and eval-record writing to library functions.
- Replace checkpoint-local cache with parquet eval records.
- Use a single normalized cache lookup per checkpoint if the JSON cache stays temporarily.
- Convert to typer only if doing a broader CLI pass. Do not churn one CLI alone.

### `src/bae/cli/atlas.py`

Good:

- `compute_atlas` is intended as pure compute and mostly is.
- Phases are explicit.

Issues:

- `compute_atlas` imports UMAP inline:
  `src/bae/cli/atlas.py:44-46`. This is a warning workaround, but it keeps compute
  in the CLI.
- `compute_atlas` hardcodes `.cuda()` for latent ids:
  `src/bae/cli/atlas.py:47`.
- `sample` hardcodes `.cuda()` for the model:
  `src/bae/cli/atlas.py:77`.
- `active_ids = sorted(...to_list())`:
  `src/bae/cli/atlas.py:56`.
- `describe` reads ids via `.to_list()`:
  `src/bae/cli/atlas.py:101`.

Recommendations:

- Move UMAP and vocab decode into `bae.analysis.atlas` or a storage helper.
- Pass device explicitly.
- Keep `.to_list()` only where building Python prompt/vocab dictionaries is the
  actual boundary.

### `src/bae/cli/cluster.py`

Good:

- Heavy numerical cluster computation lives in `analysis.clusters`.
- Prompt is local to the Claude boundary.

Issues:

- `contexts = df["context"].to_list()` and `h = df["h"].to_list()`:
  `src/bae/cli/cluster.py:97-99`.
- `cluster_id.tolist()` in JSON payload:
  `src/bae/cli/cluster.py:141`.
- The CLI writes one cluster JSON and refreshes an index:
  `src/bae/cli/cluster.py:137-156`, directly to final paths.
- `fmt` nested helper is fine, but the whole prompt/data assembly belongs in a
  named function if another cluster labeling path appears.

Recommendations:

- Keep Python lists at the Claude/JSON boundary, but make that boundary explicit.
- Write cluster output atomically.
- Consider writing cluster assignments as feather/parquet and emitting JSON only
  for frontend compatibility.

### `src/bae/cli/collapse.py`

Good:

- Useful diagnostic, clear output.

Issues:

- `inherited` is a metric function in a CLI:
  `src/bae/cli/collapse.py:31-36`.
- SVD row leverage is expensive and currently always performed.
- Runtime invariants use `assert`:
  `src/bae/cli/collapse.py:63-65`.
- Plot construction and metric computation are mixed in one `main`.

Recommendations:

- Move `inherited` into `analysis.metrics` if it remains useful.
- Convert this into a figure-style `prepare`/`plot` pair or delete it after the
  report it produced is accepted.
- Replace asserts with explicit errors.

### `src/bae/cli/figure.py`

Good:

- Simple dispatcher.

Issues:

- Uses `assert args.names` for CLI validation:
  `src/bae/cli/figure.py:29`.
- Writes only images, no HTML interactive output from the paper pipeline.

Recommendations:

- Replace assert with `parser.error`.
- Consider writing `.html` for local inspection if figures are not paper-only.

## Figure Layer

The figure layer has a good prepare/plot shape, but several figure modules still
violate the stricter palace rule: figure files should call utilities for math.

### `src/bae/figures/__init__.py`

Issues:

- `load_ae` hardcodes `.cuda()`:
  `src/bae/figures/__init__.py:37-45`.
- Figure registry includes `layers_gemma` and `layers_llama`, while
  `artifacts/paper/README.md` also references `feature.pdf` but current
  `FIGURES` has no `feature` entry.

Recommendations:

- Add a `device` argument to `load_ae`.
- Reconcile registry, README, and existing paper outputs.

### `src/bae/figures/composites.py`

Good:

- Uses `forms`, `trace_norm_share`, and `encoder_support`.

Issues:

- Plot-time derives `alive`, quantiles, and histograms inline:
  `src/bae/figures/composites.py:61-116`. Some of this is plotting, but the
  alive mask and trace-share summaries could be prepared upstream.

Recommendation:

- Acceptable for now, but if the same spectral summary appears elsewhere, move
  the summary computation into `analysis.metrics`.

### `src/bae/figures/layers.py`

Issues:

- `_prepare` performs model loading, activation loading, loss evaluation, baseline
  correction ingredients, and writes feather:
  `src/bae/figures/layers.py:44-64`.
- `_make` creates prepare/plot closures:
  `src/bae/figures/layers.py:87-102`. This is clever and compact, but it obscures
  discoverability.

Recommendations:

- Move layer evaluation into an analysis function.
- Keep the closure only if you want one module to own all base-model variants.
  Otherwise split into explicit registry entries with the same underlying compute function.

### `src/bae/figures/pareto.py`

Issues:

- `prepare` directly evaluates checkpoints:
  `src/bae/figures/pareto.py:29-40`.

Recommendation:

- Reuse `evaluate` activation metrics or a shared `evaluate_loss_on_batch`
  analysis function. The figure should not own eval semantics.

### `src/bae/figures/similarity.py`

Good:

- Caches self grams once per sweep.
- Uses the right similarity primitives.

Issues:

- `pairwise` is useful beyond this figure:
  `src/bae/figures/similarity.py:40-53`.
- `prepare` creates uninitialized AEs inline:
  `src/bae/figures/similarity.py:63-67`.

Recommendation:

- Move pairwise sweep computation into `analysis.metrics` or a `figures.prepare`
  utility if another figure or CLI needs it.

### `src/bae/figures/scatter.py` and `theme.py`

Good:

- `theme.py` is small and focused.
- `scatter.py` is tutorial-specific.

Issues:

- `scatter.py` uses `sel.tolist()`:
  `src/bae/figures/scatter.py:22-25`. This is a Plotly/tutorial boundary, not
  core data processing.

Recommendation:

- Keep, but update docstrings referencing `analysis.manifold`.

## Package, Docs, And Tooling

### README and docs

Stale references:

- `README.md:84` links `src/bae/analysis/manifold.py`, but current source has
  `analysis/atlas.py`, `clusters.py`, `curation.py`, and `metrics.py`.
- `README.md:117` lists `manifold, spectrum, similarity, atlas, forms, metrics`,
  but current `src/bae/analysis` does not have those files.
- `artifacts/paper/README.md:124-130` references `src/bae/aurora.py` and
  `workspace/transient/train_aurora.py`, neither matching the current tree.
- `README.md:139` recommends `uvx ty check src tests`, but `pyproject.toml`
  has no `[tool.ty]` config and `dev` extras do not include `ty`.

Recommendations:

- Update README after structural cleanup, not before.
- Add `ty` to dev extras or remove the command.
- Delete stale references to removed modules and transient scripts.

### `pyproject.toml`

Issues:

- `matplotlib>=3.10.9` appears in dependencies at `pyproject.toml:37`, but no
  current source imports matplotlib.
- Dev extras omit `ty`.
- Ruff ignores several categories globally:
  `pyproject.toml:50-59`. Some are justified, but `N803/N806` allow exactly the
  math-identifier drift the palace wants reduced.

Recommendations:

- Remove matplotlib if no tutorial or hidden dependency needs it.
- Add `ty` to dev extras and configure it, or make README not promise it.
- Consider shrinking naming ignores after `auroralr.py` and other math-signature
  names are cleaned up.

## Tests

Current strengths:

- Core math has real tests: `test_composite.py`, `test_form_identities.py`,
  `test_canonicalize.py`.
- Cache tests exercise shard conservation.
- Evaluate tests now cover cheap vs expensive weight metrics.
- CLI import smoke tests exist.

Issues:

- `tests/test_no_numpy.py` guards `.numpy()` / `.to_numpy()`, but not `.tolist()`
  / `.to_list()`. The smell scan found `.to_list()` in source:
  `src/bae/analysis/atlas.py:234`, `src/bae/cli/atlas.py:56,101`,
  `src/bae/cli/cluster.py:97-98`, `src/bae/cli/evaluate.py:346`.
- Some test names/docstrings still say "manifold" despite `atlas.py` being the
  current module: `tests/test_manifold_class.py`, `tests/test_form_identities.py`.
- Artifact schema is under-tested.
- CLI smoke tests prove `--help`, not behavior.

Recommendations:

- Extend `test_no_numpy.py` or add `test_no_python_list_boundaries.py` to guard
  `.tolist()` / `.to_list()` in `src`, with explicit allowlist entries for
  human/API boundaries.
- Add artifact schema tests for:
  - activation cache,
  - checkpoint folder,
  - eval parquet,
  - atlas folder,
  - experiment run directory.
- Add a tiny behavior smoke for each CLI using temporary fake artifacts where possible.
- Rename manifold tests or update docstrings to `atlas`.
- Keep property tests for math primitives. Do not replace them with spot tests.

## Workspace And Artifacts

### `workspace/autoresearch/optimizer`

Good:

- This directory has a structured research-grade shape: context, proposals,
  ledger, orchestrator, harness.
- Ledger entries are one-file-per-identity, which matches palace practice.

Issues:

- `orchestrator.py` hand-parses YAML-ish proposal blocks:
  `workspace/autoresearch/optimizer/orchestrator.py:69-93`. Use a YAML parser if
  this remains active.
- `orchestrator.py` writes markdown logs but no `meta.yaml`.
- `run.sh` assumes old eval cache behavior and reads `metrics.json`.
- `run.sh` says no-progress is not implemented:
  `workspace/autoresearch/optimizer/run.sh:15-19`.

Recommendations:

- Keep the folder if the optimizer thread is active.
- Update `run.sh` for the new eval artifact contract.
- Write `meta.yaml` from `orchestrator.py`.
- Implement no-progress status before any hands-off run.

### `workspace/transient`

Recommendation by file:

| File | Action |
| --- | --- |
| `eval_ab.py` | Delete after noting superseded by `evaluate --scope weight --pairwise`. |
| `matrix_hoyer.py` | Promote result to an experiment log, then delete. |
| `ab_auroralr.py` | Promote result or merge into optimizer ledger, then delete. |
| `ab_dataprecond.py` | Promote result or merge into optimizer ledger, then delete. |
| `pp_ab.py` | Promote result if it changed decisions, otherwise delete. |
| `bench_optimizers.py` | Promote benchmark table to optimizer experiment artifacts, then delete. |
| `smoke_naturalcp.py` | Delete after result is in optimizer notes. |
| `measure_naturalcp.py` | Promote diagnostic result if used, otherwise delete. |
| `linear_decoder_ablation.py` | Delete or move to a tracked `workspace/linear-decoder-sanity/` only if follow-ups are active. The experiment artifact already exists. |
| `*.log` | Delete or move to `artifacts/scratch/` if still needed. |

## Conditional And Purity Smells

The conditionals that matter are not the tiny local ones. The important ones are
where representation varies by model kind or artifact mode:

- `Autoencoder.composition is None` checks in analysis.
- `evaluate` branches over weight vs activation vs all.
- CLI branches over sample/describe, prepare/plot/all.
- Train assumes one optimizer shape despite multiple advertised model kinds.
- Atlas writer preserves curation files while rebaking generated files.

Recommendations:

- Split mode-specific flows into separate functions when the branch selects a
  different contract.
- Keep local data conditionals, for example `if row_floor == 0`, when the math
  naturally no-ops.
- Prefer pure compute functions that return tensors/DataFrames/dicts.
- Put side effects at named I/O boundaries.

## Pythonic And Functional Cleanup

Good candidates for list/dict comprehensions:

- Already good: `_expand_weight_paths` uses normal loops because it has early
  exits and filters.
- Already good: `curate_describe` batch construction.
- Could improve: cluster prompt assembly can become smaller but should not become
  clever. It is a human text boundary.

Places where list comprehensions are the wrong goal:

- Tensor operations should stay vectorized with torch.
- Polars dataframe work should stay lazy/columnar.
- File writes should stay explicit for readability and failure handling.

Concrete style cleanup:

- Replace `.cuda()` in reusable code with `.to(device)`.
- Replace `assert` in public/runtime paths with explicit errors.
- Replace `.to_list()` / `.tolist()` in `src` except at frontend/Claude/Plotly
  boundaries.
- Remove stale math-letter identifiers in public optimizer signatures.
- Do not add helper functions for two call sites.

## Suggested Implementation Order

1. **Artifact contract pass**:
   - Move eval cache out of checkpoints.
   - Add eval parquet schema test.
   - Update autoresearch `run.sh`.

2. **Legacy experiment pass**:
   - Log or delete every `workspace/transient` script.
   - Decide matrix-Hoyer status.
   - Delete or canonicalize `MatrixQuadratic` / `MatrixComposite`.

3. **Device/API pass**:
   - Remove hard `.cuda()` from model, train, atlas, figures.
   - Add device arguments where needed.
   - Fix `Composite.reconstruction` autocast on CPU.

4. **Model-kind contract pass**:
   - Make `train` either support every documented kind or fail loudly for unsupported optimizer contracts.
   - Validate `Baseline.k`.

5. **Atlas storage pass**:
   - Atomic atlas writes.
   - Schema tests.
   - Remove duplicate per-latent JSON if the frontend can consume the table.

6. **Figure purity pass**:
   - Move metric computation out of `figures/layers.py`, `pareto.py`, and `similarity.py` where it is reusable.
   - Keep figure files as load/call/plot/save.

7. **Docs/tooling pass**:
   - Fix README stale modules.
   - Fix `artifacts/paper/README.md` stale paths.
   - Remove matplotlib if unused.
   - Add/configure `ty` or remove the README command.

8. **Boundary guard pass**:
   - Add `.tolist()` / `.to_list()` source guard.
   - Add artifact schema tests.
   - Add property tests named above.

## What To Keep

Do not over-clean these:

- `sym_gram` and `tile_recon_sq`: central, correct, compact.
- `Composite.importance`: good gauge-invariant local method.
- `Autoencoder.loss_fn` triple abstraction: this is the right unification.
- `Sparsifier`: the class earns its keep because it owns PyTorch parametrization state.
- `analysis.clusters`: already a good pure compute module.
- `workspace/autoresearch/optimizer/ledger`: this is not legacy scratch if the
  optimizer thread remains active.
- Prompt text near Claude boundaries: moving it away may reduce readability.

## Final Thesis

BAE does not need a broad architecture rewrite. It needs pruning and sharper
contracts.

The core tensor representation is right. The cleanup should make every surrounding
piece respect that:

- one canonical model family,
- one explicit artifact contract per stage,
- one place for evaluation records,
- one direction for experiment promotion,
- one clear boundary between compute and I/O.

That is how the repo gets smaller while becoming more capable.

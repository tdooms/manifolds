# Code-audit open questions

This document collects every **genuinely ambiguous** taste / design call I
hit during the 3-round lean sweep on `/home/thomas/bae/src/`. Each item is
a real judgment call where I didn't want to decide unilaterally. Read at
your own pace; recommendations are tagged so you can scan-and-decide.

**Snapshot context:** rounds 1 + 2 of the sweep deleted ~365 LOC (9%) and
3 files (`analysis/recon.py`, `figures/layers_{gemma,llama}.py`). Round 3
landed a small `hasattr` + monarch-`_leaf` dedup + stale-docstring pass.
The questions below remain.

---

## A — type-dispatch warts (the explicit-rule violations)

### A1. `composite.py:97` — `hasattr(other, "composition")`

The cross-kind dispatch for `Composite.cross_with(other)`. Bilinear-form
inner products work for Composite × Composite, Composite × Primitive
(no right-side projection), Primitive × Primitive. The branch is in
Composite's method.

```python
M = bilinear_gram(self.left.weight, self.right.weight, other.left.weight, other.right.weight)
M = self.composition.weight @ M
return M @ other.composition.weight.T if hasattr(other, "composition") else M
```

You already said "oh well I guess" but documenting the alternatives:

| Option | Cost |
|---|---|
| `hasattr` (current) | breaks `feedback_no_getattr` memory pin, minimal |
| `isinstance(other, Composite)` | breaks CLAUDE.md "Never isinstance" |
| `getattr(other, "composition", None) is not None` | same as hasattr |
| Add `projection: Tensor \| None` property on both classes; `if x is not None` dispatch | relocates the same conditional pattern |
| Make `Composite` extend `Primitive`; use `super().cross_with(other)` for the gram | invasive — `__init__` shapes differ (`d_hidden` vs `d_latent` on L/R), would force an `__init__` override that suppresses super's body |

**Recommend:** keep `hasattr` and live with the one memory-pin violation.

### A2. `monarch.py:_encode/_recon` — `assert isinstance(out, qtn.Tensor)`

```python
out = self._encode_tn(x).contract(optimize=self._opt, output_inds=("batch", "k:c", "k:d"))
assert isinstance(out, qtn.Tensor)
return out.data.flatten(start_dim=1)
```

`quimb.tensor.TensorNetwork.contract` returns `Tensor | TensorNetwork`.
When `output_inds=` is given, you always get back a single `Tensor` — the
assert is a pyright-narrowing safety net. Remove it and `.data` would
`AttributeError` naturally on the TensorNetwork branch (which doesn't
happen at runtime here).

| Option | Cost |
|---|---|
| Keep `assert isinstance` | breaks CLAUDE.md "Never isinstance" but explicit |
| Delete (`# type: ignore[union-attr]` on `.data`) | breaks pyright cleanliness or needs ignore |
| `cast(qtn.Tensor, out)` | isinstance-flavoured, same shape |

**Recommend:** delete + `# type: ignore[union-attr]` on the `.data` line.
Or wait for quimb to add overloads.

---

## B — defensive-guard judgment calls

### B1. `cli/curation.py:79-80` — `if blob is None: raise ValueError`

```python
blob = re.search(r"\{[\s\S]*\}", text)
if blob is None:
    raise ValueError(f"no JSON object in Claude response: {text[:200]!r}")
return json.loads(blob.group(0))
```

CLAUDE.md says "Let it crash". `.group(0)` would `AttributeError` natively.
Trade-off: less informative debug message (no truncated payload).

**Recommend:** keep the friendlier error — debug pain at the Claude API
boundary is high.

### B2. `cli/cache.py:88` — Llama `pad_token` fallback

```python
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token
```

Pinned in your memory as `pad_token_fallback` — load-bearing for Llama-class
tokenizers that ship without a pad token. Not a defensive null-check, a
real workaround.

**Recommend:** keep, no change needed.

### B3. `analysis/atlas.py:38-41` — `exists()` guards on `curated.json` / `clusters.json`

```python
if not (out / "curated.json").exists():
    (out / "curated.json").write_text('{"labels": {}}')
if not (out / "clusters.json").exists():
    (out / "clusters.json").write_text("[]")
```

Looks defensive, IS load-bearing: PRESERVES Claude-labeled data across
`uv run dashboard` rebakes. Wipe them and you lose hours of label
curation.

**Recommend:** keep, no change needed.

---

## C — small structural calls (zero LOC, taste only)

### C1. `analysis/spectrum.py` (33 LOC) — merge candidate

Three functions: `eigvalsh_per_latent` (1 caller: figures/composites),
`trace_norm_share` (2 callers: composites, feature), `encoder_support`
(2 callers: composites, dashboard). Candidate to fold into
`analysis/metrics.py` (related: per-latent quantities) or move
consumer-local.

**Recommend:** leave separate — 33 LOC and a clean conceptual boundary
("eigen + support from a single AE") earns its own file.

### C2. `analysis/__init__.py` — `INT8_MAX` / `INT16_MAX` constants

Used only by `manifold.py` for quantisation. Could move there for
locality. `EPSILON` and `ZERO_THRESHOLD` are shared, stay.

**Recommend:** move to `manifold.py`.

### C3. `figures/feature.py:38` — the only `.csv` in the repo

```python
pl.DataFrame({...}).write_csv(cache_dir / "stats.csv")
```

Every other tabular write is `.feather`. CSV here is human-readable
stats. Switching to feather loses grep-ability.

**Recommend:** keep CSV — the file is genuinely for human eyes.

### C4. `figures/theme.py:manifold_scatter` (60 LOC tutorial helper)

Lives in `theme.py` alongside `COLORS`, `INK`, `BG`. Mixes "visual
constants" with a "data viz function". Could split to `figures/scatter.py`
or move to `tutorials/_scatter.py`.

**Recommend:** split to `figures/scatter.py` — it's the only function in
the file, doesn't belong with the constants.

### C5. `cli/dashboard.py` (168 LOC) — phase split

4 phase functions (sample, describe, repoint, compute_atlas) + main. Could
split into `cli/dashboard/{__init__, sample, describe, repoint}.py`. Net
0 LOC, more files, better navigability.

**Recommend:** leave — 168 LOC is still readable end-to-end.

### C6. `analysis/` folder restructure

Mixed concerns:

- Pure compute: `similarity, spectrum, metrics, manifold.sample`
- Dashboard pipeline: `manifold.{describe, pack, write_per_latent}, atlas, curation, clusters`

Could split `analysis/{compute,dashboard}/`. Pure churn.

**Recommend:** leave — current grouping is intuitive enough that I'd lose
more in import-path noise than I'd gain in clarity.

### C7. `composite.py:_gauge_mask` — single-caller, lives on Composite

[composite.py:49-56](src/autoencoders/composite.py#L49-L56) is a method
used only by `Sparsifier` (via the `Composite.sparsify` property). Could
move into Sparsifier as a kind-specific branch.

**Recommend:** keep on Composite — gauge math belongs with the AE.

---

## D — security / robustness

### D1. `cli/train.py:36` — `_HF_REPO_FMT` default

```python
_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT", "{base}-scope")
```

The default `"{base}-scope"` would push to a `<base>-scope` repo on HF Hub
if `BAE_HF_REPO_FMT` isn't set and `cfg.push_to_hub=True`. Whose
namespace is `scope`? If it's not yours, anyone running training with
`push_to_hub` would attempt to push to a repo they don't own.

**Recommend:** make the default a sentinel that crashes loudly if
`push_to_hub=True` and the env var is unset:
```python
_HF_REPO_FMT = os.environ.get("BAE_HF_REPO_FMT")
...
if cfg.push_to_hub:
    assert _HF_REPO_FMT, "set BAE_HF_REPO_FMT to e.g. '<your-org>/{base}-scope' before push_to_hub"
```

### D2. `cli/refine.py:24` — bare `os.environ["CLAUDE_CODE_EXECPATH"]`

```python
CLAUDE = os.environ["CLAUDE_CODE_EXECPATH"]
```

Raises `KeyError` at module import if missing. Intentional (this script
only runs inside Claude Code) but the error message is cryptic.

**Recommend:** move the lookup to `main()` with a `raise SystemExit(...)`
that explains the script needs Claude Code's executable path.

---

## E — cross-file / cross-CLI duplication (low signal)

### E1. Magic numbers `SEQ_LEN = 256`, `BATCH = 32`

- `cli/evaluate.py`: `N_BATCHES = 4, SEQ_LEN = 256, BATCH = 32`
- `cli/dashboard.py`: `BATCH_SEQS = 32, SEQ_LEN = 256, STEPS = 1024`
- `cli/train.py` (via `cfg`): `cfg.data.batch_size, cfg.data.sequence_length`

`SEQ_LEN = 256` and `BATCH = 32` repeat. Could be `cli/__init__.py`
constants. But: each CLI has its own batching semantics (evaluate samples,
dashboard streams), so they may legitimately diverge.

**Recommend:** leave per-CLI — sharing the constant invites accidental
coupling.

### E2. `cli/cluster.py:PROMPT` (~50 LOC) and `cli/refine.py:{CONVENTIONS, RATER, FIXER}` (~35 LOC) and `curation.py:PROMPT_LABEL` (~25 LOC)

Three CLIs with long inline Claude prompts (~110 LOC total). Could move
to a `cli/conf/prompts/*.txt` or derive from CLAUDE.md (fragile).

**Recommend:** keep inline — these are CLI-orchestration text, not data;
moving them out makes each script less self-contained for an unfamiliar
reader.

---

## F — out of scope, flagging anyway

### F1. `tests/` folder (1439 LOC, 14 files) — not touched

No tests deleted or refactored in any round. The biggest two
(`test_v2_mse.py` 199 LOC, `test_sparsifier.py` 217 LOC) likely contain
overlapping 6-line cases. Aggressive pass could shave 30-50 LOC.

**Recommend:** a separate "test slim" pass, not folded into the src sweep.

### F2. `frontend/` — entirely unaudited

The Svelte/TypeScript side wasn't in scope. The user wants src/ lean
first; frontend should get its own audit cycle if/when desired.

### F3. `workspace/transient/` — explicit user policy: throwaway

Per CLAUDE.md and memory pin `transient_scripts`. Not audited.

---

## Reference: what was DONE across the 3 rounds

| Round | LOC removed | Files deleted | Headline |
|---|---:|---:|---|
| R1 | −184 | 3 (recon.py, layers_gemma.py, layers_llama.py) | dead-code purge + figure registry + Qwen-target constants centralised |
| R2 | −181 | 0 | metrics micro-functions inlined; manifold NamedTuples dropped; dashboard helpers inlined; `figures.load_ae` helper; `evaluate.py` bug fix |
| R3 | ~−10 | 0 | train.py hasattr → kind-check + `weights_2d` factored; monarch `_x_leaf`/`_h_leaf` deduped; stale doctest paths fixed; metrics docstring refresh |
| **Total** | **~−375** (9.4%) | 3 | |

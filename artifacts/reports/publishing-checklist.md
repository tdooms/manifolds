# Publishing Checklist

What's left before `bae` is a first-class PyPI + HuggingFace package.

## PyPI

The package builds today; the gaps are metadata, polish, and a release flow.

### Metadata gaps in `pyproject.toml`

- **`authors`** is `[{ name = "Anonymous" }]` (NeurIPS double-blind). Update on publication.
- **`[project.urls]`** is missing entirely. Add `Homepage`, `Repository`, `Documentation`, `Issues`.
- **`version`** is `0.1.0` and hard-coded. Either keep manual (fine for early releases) or wire `hatch-vcs` for git-tag-driven versioning.
- **`description`** is one line — fine. Keep it under ~120 chars so PyPI's card renders cleanly.
- **`classifiers`** has the basics; add `"Framework :: Pytest"` and `"Typing :: Typed"` if you publish a `py.typed` marker (see below).

### Release polish

- **`LICENSE`** still says `Copyright (c) 2026 Anonymous`. Update name + year on publication.
- **`py.typed`** marker file under `src/bae/py.typed` (empty file) tells downstream type-checkers the package ships types. Pair with jaxtyping annotations that already exist on the math primitives.
- **`CHANGELOG.md`** — even a minimal `0.1.0` → `0.2.0` log helps users.
- **`CONTRIBUTING.md`** — short doc pointing at `uv sync --extra dev`, `pytest`, `ruff`, the hook setup.
- **Pre-commit config** is already wired (`uv run pre-commit install`); the badge for it in the README is optional but cheap.
- **`.github/workflows/`** — CI workflow that runs `uv run pytest` + `uv run ruff check` on push/PR. The repo's CI mention is in CLAUDE.md but I didn't see a `.github/` dir; if there isn't one, that's a hole.

### Build + release

- `uv build` to verify wheel + sdist build cleanly from the new `[tool.hatch.build.targets.wheel].packages = ["src/bae"]` config.
- `uv publish --index testpypi …` to dry-run on TestPyPI before the real PyPI publish.
- After publishing, smoke-install from a fresh venv: `pip install bae`, then run the 10-line MNIST snippet from the README to confirm the user experience matches what the README promises.

### Deps audit

The split between core / `paper` / `examples` / `figures` / `dev` is clean but worth sanity-checking once more:

- **Core** (torch, einops, jaxtyping, safetensors, tqdm, opt_einsum, loguru, triton) — anything in `src/bae/{base,composite,primitive,monarch,topk,utils/sparsifier,utils/cache,utils/hooks}.py`. Verify by `uv pip install bae` in a clean venv (no extras) and running just the 10-line README snippet.
- **paper** extra — anything used by `src/bae/cli/*`. `wandb`, `hydra-core`, `transformers`, `datasets`, etc.
- **figures** extra — anything used by `src/bae/figures/*` plus `quimb`/`cotengra` (currently in figures but really used by `src/bae/monarch.py` — verify, may need to move to core).
- **examples** extra — tutorial-only (`scanpy`, `pooch`, `scikit-misc`, `ipykernel`).

`quimb` and `cotengra` deserve a closer look. `monarch.py` uses them for tensor-network contraction. If `monarch` is on the public path (it's exported from `bae/__init__.py`), then those deps should be core or `monarch` should be optional and only loaded on `kind="monarch"`. Worth a small refactor: lazy-import `quimb`/`cotengra` inside `monarch.py` so they're only required if the user instantiates `MonarchComposite`.

### Discoverability

- **HF Hub tag** — when you push an AE, add `library_name: bae` and `tags: ["bilinear-autoencoder", "sae", "interpretability"]` to the model card frontmatter. This makes them discoverable from the package's HF org page.
- **PyPI keywords** — currently empty. Add `keywords = ["bilinear", "autoencoder", "sparse-autoencoder", "interpretability", "dimensionality-reduction"]` to `[project]`.

## HuggingFace — which AEs to publish

You already have 145 promoted AEs spanning 3 language models × 5 layers × 4 kinds. The right unit on HF is **one repo per (model, kind) pair** with the layer sweep as subdirectories. That's 12 repos, manageable, and the structure mirrors how researchers think about it: "give me the composite AE for Qwen3.5 at layer 12."

### Tier 1 (publish first — proof of concept)

One repo, the cleanest single AE you'd point a new user at. Suggest:

- **`bae/qwen3.5-0.8b-l18-mlp-composite`** — `production/composite-x16-b8-a3e-1`. The canonical paper showcase: composite kind, layer 18 of Qwen3.5-0.8B (the model's midpoint), sparsifier on. This is what `tutorials/images.ipynb` and `tutorials/scrna.ipynb` build toward at smaller scale.

Once that's up, the README's "Load a trained AE" example becomes:

```python
from bae import Autoencoder
ae = Autoencoder.from_path("bae/qwen3.5-0.8b-l18-mlp-composite")
```

`from_path` already supports HF repo IDs (per the existing `push` API symmetry); confirm this in the smoke install.

### Tier 2 (the systematic sweep — for the paper)

Twelve repos covering the full cross-kind / cross-model sweep that's actually been trained:

| Repo | Layers (sweep dirs) | n |
| --- | --- | --- |
| `bae/qwen3.5-0.8b-{atomic,composite,quadratic,topk}` | `l00, l02, l04, l06, l08, l10, l12, l14, l16, l18, l20, l22` | 12 layers × 4 kinds |
| `bae/llama-3.2-1b-{atomic,composite,quadratic,topk}` | `l00, l04, l08, l12, l15` | 5 × 4 |
| `bae/gemma-3-1b-pt-{atomic,composite,quadratic,topk}` | `l00, l06, l12, l18, l24` | 5 × 4 |

Each repo has subdirectories per layer; the model card at the top describes the recipe (Muon + AdamW, Sparsifier with `support=0.001`, Hoyer α, dataset = fineweb-edu sample-10BT, etc.) and links to the paper.

`Autoencoder.push` currently writes one repo per call. If you want one repo with multiple layer subdirs, that's a small extension: push to a subfolder via the `path_in_repo=` kwarg of `huggingface_hub.upload_folder` and stop creating per-AE repos.

### Tier 3 (after the DINOv3 PoC lands)

- **`bae/dinov3-vitl16-l12-mlp-composite`** — the canonical vision example. Concrete proof that the library factors across modalities. Pair with a `tutorials/dinov3.ipynb` rerun that loads it instead of training from scratch.

### Org name

You're currently pushing under `BAE_HF_REPO_FMT` (env var template, e.g. `<your-org>/{base}-scope`). For a public release, register a clean HF org — `bae` if it's available, otherwise `bilinear-ae` — and use that. Personal-account repos work but read as research code, not a package.

## Things to fix in the code before publishing

These are quick — couple of hours of focused work each — but they'd be friction the moment someone tries to use the package.

1. **`Autoencoder.from_path` doesn't currently accept HF repo IDs.** Verify by reading `bae/base.py:from_path`. If it only takes local paths, extend it: `from_path("bae/qwen3.5-0.8b-l18-mlp-composite")` should download from HF, cache, then load. The `push` side already uses `huggingface_hub`; the `from_path` side should mirror.

2. **Lazy-load `quimb`/`cotengra` in `monarch.py`.** Currently they're hard imports at module top, which means *every* `import bae` pays the cost of importing `quimb` even if the user only wants `Composite`. Move the import inside the methods that actually use it.

3. **`BAE_HF_REPO_FMT` env var is undocumented in the README.** Either document it (with example) or remove and make `repo=` an explicit kwarg to `push`. The env-var pattern is fragile for first-time users.

4. **`autoencoders.experimental/` is mentioned in the old README but doesn't exist in `src/bae/`.** Confirm what got renamed/removed and either restore or drop the reference. (Already done in the new README — verify.)

5. **The `Autoencoder.push` model card is minimal.** Right now it just dumps the weights + config. A good model card has: a one-line description, the loading snippet, the training recipe, links to the paper / repo. Worth a 50-line template in `bae/base.py` that fills in the AE's own config.

6. **`tutorials/dinov3.ipynb` is theoretical until you run it.** Once you do a real run, save the trained AE, push to `bae/dinov3-vitl16-l12-mlp-composite`, and update the notebook to load instead of train (with the train cell kept for "from scratch" users behind a `IF_TRAIN_FROM_SCRATCH = False` toggle).

## A note on what NOT to publish (yet)

- **`workspace/research/`** modules (Aurora, MuonCPD, spectral_init, LSUV, whiten) — deliberately kept out of the package. If users ask, point them to the paper. Publishing these as a separate `bae-research` package is overkill until someone actually asks.
- **The full 145-AE matrix** — start with one, then a sweep per model, not the whole grid all at once. Each repo is a maintenance burden.
- **The Svelte frontend** — separate concern from the Python package. Live demo at a fixed URL is fine; don't bundle the SPA into the wheel.

## Order of operations (a realistic week)

1. Update LICENSE author. Run `uv build` and verify wheel installs from a clean venv. Run the 10-line README snippet. *~30 min.*
2. Add `[project.urls]`, `keywords`, `py.typed`. *~15 min.*
3. Fix `from_path` to accept HF repo IDs. Smoke-test by pushing one AE and pulling it back. *~2 hours.*
4. Lazy-load `quimb`/`cotengra` in `monarch.py`. Run tests, run `uv pip install bae` in a clean venv. *~1 hour.*
5. Push Tier-1 AE to `bae/qwen3.5-0.8b-l18-mlp-composite`. Test the load from a fresh venv. Take screenshots of the model card. *~1 hour.*
6. `uv publish --index testpypi`. Smoke-install. *~30 min.*
7. `uv publish` (real PyPI). Tag `v0.1.0`. Announce. *~30 min.*
8. Tier-2 sweep — script it once, push all 12 repos in a batch. *~2 hours of script-writing + however long the upload takes.*
9. DINOv3 run + Tier-3 push. *Schedule-dependent.*

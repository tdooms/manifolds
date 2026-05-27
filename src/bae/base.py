"""``Config`` (arch + training hyperparameters) and registry-aware ``Autoencoder`` base.

Each child implements:

* ``encode(x) → latent`` — the encoder math.
* ``reconstruction(latent, x) → (recon_sq, cross, target)`` — the three terms of
  ``‖recon - target‖²``, per token.

Bilinear kinds (Primitive, Composite) additionally expose ``self.left`` /
``self.right`` and an optional ``self.composition``; cross-AE Frobenius inner
products of their bilinear forms are computed by :func:`bae.analysis.similarity.cross_gram`
— not a member method.

Save-folder name comes from ``Config.name``. Provenance (model_name, layer, hook)
lives in a sibling ``source.json``, not in ``Config``.
"""
import json
import pathlib
from dataclasses import dataclass
from typing import ClassVar

from jaxtyping import Float
from safetensors.torch import load_file, save_model
from torch import Tensor, nn


def density(x: Float[Tensor, "... n"], dim: int = -1) -> Tensor:
    """0 = sparse (one-hot), 1 = dense (uniform). Mathematically in [0, 1] (Cauchy–
    Schwarz: ``‖x‖_1/‖x‖_2 ≤ √n``), but bf16 rounding in ``‖x‖_2`` can push the
    computed value a fraction above ``1.0`` for near-uniform inputs — see notes.

    Not decorated with ``@beartype``: this is called from ``loss_fn`` which is
    compiled by ``torch.compile`` at the training-step level (see
    ``bae.cli.train.main``), and Dynamo can't trace through beartype's
    decorator. The jaxtyping annotation is documentation, not runtime-enforced.
    """
    n = x.size(dim)
    return (x.norm(p=1, dim=dim) / x.norm(p=2, dim=dim).clamp_min(1e-10) - 1.0) / (n**0.5 - 1.0)


@dataclass(kw_only=True)
class Config:
    """Architecture + training hyperparameters. Dataset-agnostic — provenance
    (LM layer/hook, dataset name) lives in a sibling ``source.json`` in the
    save folder, never in ``Config``. ``Config.name`` is the canonical save-folder name."""
    kind: str
    d_model: int
    d_latent: int
    d_hidden: int | None = None
    alpha: float = 0.0          # weight on the density penalty
    tags: tuple[str, ...] = ()
    tiles: int = 1              # bilinear tile-pair count (memory chunking, not architecture)
    k: int | None = None        # Baseline only: features kept per token

    def __post_init__(self):
        self.tags = tuple(self.tags)

    @property
    def name(self) -> str:
        """``{kind}-x{exp}[-b{bot}][-k{K}]-a{alpha}[-{tags}]``. ``b{bot}`` only when
        there's a separate latent bottleneck (Composite/Quadratic); ``k{K}`` only for Baseline."""
        exp = (self.d_hidden or self.d_latent) // self.d_model
        parts = [self.kind, f"x{exp}"]
        if self.d_hidden:
            parts.append(f"b{self.d_latent // self.d_model}")
        if self.k:
            parts.append(f"k{self.k}")
        if self.alpha == 0:
            parts.append("a0")
        else:
            tag = f"a{self.alpha:.0e}".replace("e-0", "e-").replace("e+0", "e").replace("e+", "e")
            parts.append(tag)
        parts.extend(self.tags)
        return "-".join(parts)


class Autoencoder(nn.Module):
    """Registry-aware base. Subclasses register via ``kind="..."`` in their class header."""

    _subclasses: ClassVar[dict[str, type]] = {}

    def __init_subclass__(cls, *, kind: str, **kw):
        super().__init_subclass__(**kw)
        Autoencoder._subclasses[kind] = cls

    def __init__(self, config: Config):
        super().__init__()
        self.config = config
        self.composition: nn.Linear | None = None                           # bilinear kinds override in their __init__
        # Set by from_path when reading a pre-bae config.json that inlined LM provenance,
        # consumed by save() to write the sibling source.json on the next persist.
        self._legacy_provenance: dict[str, str | int] | None = None

    @property
    def name(self) -> str:
        return self.config.name

    @property
    def sparsify(self) -> list:
        """``[(linear, importance_fn), ...]`` — Sparsifier targets paired with per-entry
        importance scorers. Empty by default; Composite returns its composition matrix
        paired with the gauge-invariant ``importance`` scorer."""
        return []

    def encode(self, x):
        raise NotImplementedError

    def reconstruction(self, latent, x):
        raise NotImplementedError

    def forward(self, x: Float[Tensor, "n d_model"]):
        assert x.dim() == 2, f"expected token-flat (n, d_model); got {tuple(x.shape)}"
        return self.encode(x)

    def loss_fn(self, x: Float[Tensor, "n d_model"]):
        """``(loss, metrics)``. Inputs are L2-unit-normalised so the product-space loss
        ``‖recon - xxᵀ‖²_F / ‖xxᵀ‖²_F`` reduces to ``recon_sq - 2·cross + target`` with
        ``target = ‖x‖⁴ = 1`` per sample.

        Density is computed on the per-latent batch-centred values: the per-batch mean
        is the maximum-likelihood bias to subtract for the symmetric density formula,
        so the metric measures the *shape* of each latent's firing distribution and is
        translation-invariant by construction."""
        x = x / x.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        latent = self.forward(x)
        recon_sq, cross, target = self.reconstruction(latent, x)
        mse = (recon_sq - 2 * cross + target).mean()
        d = density(latent - latent.mean(dim=0, keepdim=True), dim=0)
        reg = self.config.alpha * d.pow(2).mean()
        return mse + reg, {"mse": mse, "density": d.mean()}

    # Legacy `kind` aliases for on-disk configs predating the bae rename. Each entry is
    # documented in CHANGELOG.md under the renames that landed in the same release.
    _kind_aliases: ClassVar[dict[str, str]] = {"topk": "baseline"}
    # Legacy Config fields moved to a sibling source.json (or dropped entirely). Filtered
    # from on-disk config.json so pre-bae checkpoints stay loadable.
    _legacy_config_fields: ClassVar[frozenset[str]] = frozenset({"layer", "hook", "model_name"})

    @staticmethod
    def from_config(kind: str, **kw):
        kind = Autoencoder._kind_aliases.get(kind, kind)
        return Autoencoder._subclasses[kind](Config(kind=kind, **kw))

    @staticmethod
    def from_path(folder: pathlib.Path | str) -> "Autoencoder":
        """Load from a local folder containing ``config.json`` + ``model.safetensors``.
        Use :meth:`from_hub` for the HuggingFace Hub round-trip.

        Read-only on the filesystem: any legacy ``layer`` / ``hook`` / ``model_name``
        fields inlined into a pre-bae ``config.json`` are attached to the returned AE
        as ``_legacy_provenance``; :meth:`save` writes them into a sibling ``source.json``
        when the AE is next persisted. This keeps :meth:`from_hub` from mutating the
        HuggingFace snapshot cache and avoids parallel-load races on a shared folder."""
        folder = pathlib.Path(folder)
        data = json.loads((folder / "config.json").read_text())
        legacy = {k: data.pop(k) for k in Autoencoder._legacy_config_fields & data.keys()}
        ae = Autoencoder.from_config(**data)
        ae.load_state_dict(load_file(str(folder / "model.safetensors")), strict=True)
        if legacy:
            ae._legacy_provenance = legacy
        return ae

    @staticmethod
    def from_hub(repo: str) -> "Autoencoder":
        """Download from HuggingFace Hub, then load via :meth:`from_path`.

            ae = Autoencoder.from_hub("bae/qwen3.5-0.8b-l18-mlp-composite")
        """
        from huggingface_hub import snapshot_download  # lazy: only loaded on Hub path
        return Autoencoder.from_path(snapshot_download(repo_id=repo))

    def save(self, folder: pathlib.Path) -> pathlib.Path:
        """Write ``config.json`` + ``model.safetensors`` into ``folder``. If this AE was
        loaded from a pre-bae directory whose ``config.json`` carried inlined LM
        provenance, write the legacy fields out as ``source.json`` here (one-shot
        migration, only when the target file doesn't already exist)."""
        folder.mkdir(parents=True, exist_ok=True)
        save_model(self, folder / "model.safetensors")
        (folder / "config.json").write_text(json.dumps(vars(self.config), indent=2))
        if self._legacy_provenance and not (folder / "source.json").exists():
            (folder / "source.json").write_text(json.dumps(self._legacy_provenance, indent=2))
        return folder

    def push(self, folder: pathlib.Path, *, repo: str) -> None:
        """Upload ``folder`` contents to HuggingFace Hub ``repo`` root. ``from_path(repo)``
        round-trips."""
        from huggingface_hub import HfApi  # lazy: only loaded on push
        HfApi().upload_folder(folder_path=folder, repo_id=repo)

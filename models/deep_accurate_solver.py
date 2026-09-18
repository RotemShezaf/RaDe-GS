"""
DeepAccurateSolver — the neural *local solver* of

    S. Huberman, A. Bracha, R. Kimmel, "Deep Accurate Solver for the Geodesic
    Problem", arXiv:2602.22275v1 (Feb 2026)   [local copy:
    geodesic_propagation/2602.22275v1.pdf]

replicated as a second model family next to ``GaussianPatchTransformer``.
Select it with ``model.architecture: deep_solver`` (training YAML / ``--architecture``);
the factory ``create_gaussian_patch_transformer`` routes here, so the Trainer,
``ModelHandler`` and ``FastMarchingPropagator`` need no architecture-specific code.
Plan / decisions: ``plans/plan_deep_accurate_solver_2026-09-18.md``.

Paper → code mapping (section / figure / table numbers refer to the article):

* **§4.1 "Local solver"** — for a wavefront point *p* the solver receives the
  canonical coordinates and distance values of its VISITED ring neighbours
  {(x_i, y_i, z_i, u(p_i))} and regresses u(p). The canonical form (centre on
  *p*, subtract min_j u(p_j), scale, SO(3)-align) is produced by the repo's
  existing two-stage normalization + ``GaussianPatchCanonicalRotate`` (decision
  D17: unchanged, so the architecture is the only delta vs the transformer).
* **Fig. 3 (architecture)** — input v_i = (x_i, y_i, z_i, u(p_i)) →
  shared-weight residual MLP: ``Linear(4,128)+act → Pres(128) → Pres(128) →
  Linear(128,256)+act → Pres(256) → Pres(256) → Linear(256,512)`` →
  **per-feature max pooling** → regression MLP ``(512, 1024, 512, 256, 1)``.
  A "Pres" (point residual) block is ``Linear → act → Linear → (+ skip) → act``
  [Ma et al. 2022 residual MLP]. Here: :class:`SharedPointEncoder`
  (``stage_widths=(128, 256)``, ``blocks_per_stage=2``, ``latent_dim=512``),
  :class:`PointResidualBlock`, masked max pool, ``head_dims=(1024, 512, 256)``.
* **Table 4 (neural architectures)** — Model 1 (the proposed network, DEFAULT):
  residual ✓, LeakyReLU slope 0.2, max pooling. Model 2: avg pooling. Model 3:
  slope 0.001. Model 4: ReLU. Model 5: no residual + ReLU. LPK (Lichtenstein et
  al. 2019 baseline): no residual, ReLU, max pooling, 1024-entry latent (§7:
  "Out of the 1024 entries of this vector, only 96 were different than zero").
  The regression head uses LeakyReLU with negative slope 0.001 in ALL variants
  (Table 4 caption). All six rows are :data:`SOLVER_PRESETS`.
* **§4.2, Eq. (11)** — MSE on canonical targets: ``loss_type: mse`` with the
  SAME ``get_loss`` / ``get_metrics`` as the transformer.
* **§6.2 numerical precision** — the paper runs the network in double; use
  ``model.compute_dtype: float64`` (or the ``_f32c`` boundary-cast siblings).
* **§7 / Fig. 16 diagnostics** — ``forward(..., return_embeddings=True)`` also
  returns the pooled latent, how many of its entries are non-zero (latent
  sparsity) and, for max pooling, the share of latent features each neighbour
  "won" in the arg-max (the paper's attention map).

Interface contract (identical to ``GaussianPatchTransformer``):
``forward(neighborhood (B,N,entry), point_features (B,P), valid_mask (B,N)) → (B,1)``.
``point_features`` are accepted and IGNORED (D14: after Stage-2 centring the
target is the origin; the paper feeds only the neighbours). The ``geodesic_center``
column (mesh-track sort/cull helper, never a learned feature) is dropped before
the MLP (D9, mirrors the transformer's ``geo_center_mode='drop'``), so on the
mesh / sphere track the per-neighbour input is exactly the paper's 4-vector.
Weight init is PyTorch's default (D13). The output is the raw linear head value
(the paper puts no activation after the last Linear); non-negativity comes from
the denormalization / FM floors downstream.
"""
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

# Follow the import style of THIS module (package `models.…` vs top-level with
# models/ on sys.path) so the sibling modules are the same objects the caller
# already imported (the repo uses both styles: pytest → package, train script → top-level).
if __package__:
    from .GaussianPatchTransformer import GaussianPatchTransformer as _GPT
    from .utils import ATTRIBUTE_DIMS
else:  # pragma: no cover - top-level import (models/ on sys.path)
    from GaussianPatchTransformer import GaussianPatchTransformer as _GPT
    from utils import ATTRIBUTE_DIMS


ARCHITECTURE_NAME = "deep_solver"

#: Table 4 of the paper (+ the LPK baseline). Every preset fixes the FOUR
#: non-structural knobs and the latent size; explicit constructor arguments
#: override individual entries (``resolve_solver_hparams``).
SOLVER_PRESETS: Dict[str, Dict[str, Any]] = {
    # Model 1 — the proposed network (Fig. 3): residual ✓, LeakyReLU 0.2, max.
    "model1": dict(residual=True,  activation="leaky_relu", negative_slope=0.2,   pool="max", latent_dim=512),
    # Model 2 — average pooling instead of max.
    "model2": dict(residual=True,  activation="leaky_relu", negative_slope=0.2,   pool="avg", latent_dim=512),
    # Model 3 — LeakyReLU with the PyTorch-default slope 0.001 (paper wording).
    "model3": dict(residual=True,  activation="leaky_relu", negative_slope=0.001, pool="max", latent_dim=512),
    # Model 4 — ReLU activations in the shared MLP.
    "model4": dict(residual=True,  activation="relu",       negative_slope=0.0,   pool="max", latent_dim=512),
    # Model 5 — no residual connections, ReLU.
    "model5": dict(residual=False, activation="relu",       negative_slope=0.0,   pool="max", latent_dim=512),
    # LPK — Lichtenstein, Pai, Kimmel 2019 baseline as characterised in Table 4
    # (no residual, ReLU, max) with the 1024-entry latent quoted in §7.
    "lpk":    dict(residual=False, activation="relu",       negative_slope=0.0,   pool="max", latent_dim=1024),
}
DEFAULT_PRESET = "model1"

#: training-YAML / CLI key  →  constructor keyword. The ``solver_`` prefix keeps
#: these apart from the transformer's own ``pool`` etc.
SOLVER_CONFIG_KEYS: Dict[str, str] = {
    "solver_preset": "preset",
    "solver_residual": "residual",
    "solver_activation": "activation",
    "solver_negative_slope": "negative_slope",
    "solver_pool": "pool",
    "solver_stage_widths": "stage_widths",
    "solver_blocks_per_stage": "blocks_per_stage",
    "solver_latent_dim": "latent_dim",
    "solver_head_dims": "head_dims",
    "solver_head_negative_slope": "head_negative_slope",
}

_POOLS = ("max", "avg")
_ACTIVATIONS = ("leaky_relu", "relu")


def resolve_solver_hparams(preset: Optional[str] = None, **explicit: Any) -> Dict[str, Any]:
    """Expand a Table-4 preset and overlay the explicit (non-``None``) values.

    Returns a dict with keys ``residual, activation, negative_slope, pool,
    latent_dim``. ``preset=None`` ⇒ :data:`DEFAULT_PRESET` (Model 1).
    """
    name = preset or DEFAULT_PRESET
    if name not in SOLVER_PRESETS:
        raise ValueError(f"solver preset must be one of {sorted(SOLVER_PRESETS)}, got '{name}'")
    out = dict(SOLVER_PRESETS[name])
    for key, val in explicit.items():
        if key not in out:
            raise ValueError(f"unknown solver hyper-parameter '{key}'")
        if val is not None:
            out[key] = val
    if out["pool"] not in _POOLS:
        raise ValueError(f"solver pool must be one of {_POOLS}, got '{out['pool']}'")
    if out["activation"] not in _ACTIVATIONS:
        raise ValueError(f"solver activation must be one of {_ACTIVATIONS}, got '{out['activation']}'")
    out["residual"] = bool(out["residual"])
    out["negative_slope"] = float(out["negative_slope"])
    out["latent_dim"] = int(out["latent_dim"])
    return out


def solver_input_dim(attributes: Sequence[str], drop_geodesic_center: bool = True) -> int:
    """Per-neighbour input width: attribute dims (+1 for the geodesic-from-source
    value), minus the ``geodesic_center`` column when it is dropped."""
    dim = 0
    for a in attributes:
        if drop_geodesic_center and a == "geodesic_center":
            continue
        dim += ATTRIBUTE_DIMS.get(a, 0)
    return dim + 1


def _make_activation(activation: str, negative_slope: float) -> nn.Module:
    if activation == "leaky_relu":
        return nn.LeakyReLU(negative_slope)
    if activation == "relu":
        return nn.ReLU()
    raise ValueError(f"unknown activation '{activation}'")


class PointResidualBlock(nn.Module):
    """"Pres" block of Fig. 3: ``Linear → act → Linear → (+ skip) → act``.

    With ``residual=False`` (Table 4 Model 5 / LPK) the skip addition is
    omitted; the two Linear layers and activations are unchanged, so the
    parameter layout (and therefore the state dict) is identical either way.
    """

    def __init__(self, dim: int, activation: str = "leaky_relu",
                 negative_slope: float = 0.2, residual: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.act1 = _make_activation(activation, negative_slope)
        self.act2 = _make_activation(activation, negative_slope)
        self.residual = bool(residual)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.fc2(self.act1(self.fc1(x)))
        if self.residual:
            y = y + x
        return self.act2(y)


class _EncoderStage(nn.Module):
    """``Linear(in → width) + act`` followed by ``blocks`` Pres blocks at ``width``."""

    def __init__(self, in_dim: int, width: int, blocks: int, activation: str,
                 negative_slope: float, residual: bool):
        super().__init__()
        self.proj = nn.Linear(in_dim, width)
        self.act = _make_activation(activation, negative_slope)
        self.blocks = nn.ModuleList([
            PointResidualBlock(width, activation, negative_slope, residual)
            for _ in range(blocks)
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.proj(x))
        for blk in self.blocks:
            x = blk(x)
        return x


class SharedPointEncoder(nn.Module):
    """Shared-weight per-neighbour MLP of Fig. 3 ("MLP" box).

    Paper layout = ``stage_widths=(128, 256)``, ``blocks_per_stage=2``,
    ``latent_dim=512``: Linear(in,128)+act, Pres(128)×2, Linear(128,256)+act,
    Pres(256)×2, Linear(256,512). The final projection has NO activation (as
    drawn in Fig. 3); the max pooling follows it directly.
    """

    def __init__(self, input_dim: int, stage_widths: Sequence[int], blocks_per_stage: int,
                 latent_dim: int, activation: str, negative_slope: float, residual: bool):
        super().__init__()
        if len(stage_widths) == 0:
            raise ValueError("stage_widths must contain at least one width")
        stages, d = [], int(input_dim)
        for w in stage_widths:
            stages.append(_EncoderStage(d, int(w), int(blocks_per_stage), activation,
                                        negative_slope, residual))
            d = int(w)
        self.stages = nn.ModuleList(stages)
        self.out = nn.Linear(d, int(latent_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for stage in self.stages:
            x = stage(x)
        return self.out(x)


def _build_head(latent_dim: int, head_dims: Sequence[int], negative_slope: float) -> nn.Sequential:
    """Regression MLP of Fig. 3: ``Linear, LeakyReLU (512, 1024, 512, 256, 1)``.

    LeakyReLU(``negative_slope``, paper 0.001) after every hidden Linear, a bare
    Linear(→1) at the end. State-dict keys: ``head.0, head.2, head.4, …``.
    """
    layers: List[nn.Module] = []
    d = int(latent_dim)
    for h in head_dims:
        layers += [nn.Linear(d, int(h)), nn.LeakyReLU(float(negative_slope))]
        d = int(h)
    layers.append(nn.Linear(d, 1))
    return nn.Sequential(*layers)


class DeepAccurateSolver(nn.Module):
    """Residual point-MLP + max-pool local geodesic solver (arXiv:2602.22275v1 Fig. 3).

    Args:
        attributes: dataset attribute list of the neighbour rows (the last column
            of every row is always the geodesic-from-source value ``u``).
        max_neighbors: neighbour cap of the patches (informational — a set model
            has no sequence length; kept for interface parity / config printing).
        point_attributes: accepted for interface parity, IGNORED in forward.
        stage_widths: encoder stage widths (paper ``(128, 256)``).
        blocks_per_stage: Pres blocks per stage (paper 2).
        head_dims: regression-head hidden widths (paper ``(1024, 512, 256)``).
        head_negative_slope: head LeakyReLU slope (paper 0.001, all variants).
        preset: Table-4 row (``model1`` … ``model5``, ``lpk``); ``None`` ⇒ model1.
        residual, activation, negative_slope, pool, latent_dim: explicit
            overrides of the preset (``None`` ⇒ take the preset's value).
        drop_geodesic_center: remove the ``geodesic_center`` column before the
            MLP (default True — it is a sort/cull helper, not a feature).
    """

    architecture = ARCHITECTURE_NAME

    def __init__(
        self,
        attributes: Sequence[str] = ("xyz",),
        max_neighbors: int = 32,
        point_attributes: Optional[Sequence[str]] = None,
        stage_widths: Sequence[int] = (128, 256),
        blocks_per_stage: int = 2,
        head_dims: Sequence[int] = (1024, 512, 256),
        head_negative_slope: float = 0.001,
        preset: Optional[str] = None,
        residual: Optional[bool] = None,
        activation: Optional[str] = None,
        negative_slope: Optional[float] = None,
        pool: Optional[str] = None,
        latent_dim: Optional[int] = None,
        drop_geodesic_center: bool = True,
    ):
        super().__init__()
        hp = resolve_solver_hparams(preset, residual=residual, activation=activation,
                                    negative_slope=negative_slope, pool=pool,
                                    latent_dim=latent_dim)
        if int(blocks_per_stage) < 0:
            raise ValueError("blocks_per_stage must be >= 0")

        self.attributes = list(attributes)
        self.max_neighbors = int(max_neighbors)
        self.point_attributes = [] if point_attributes is None else list(point_attributes)
        self.drop_geodesic_center = bool(drop_geodesic_center)
        self.pool = hp["pool"]

        # ── column bookkeeping ───────────────────────────────────────────
        # Row layout follows the dataset: attributes in config order, then the
        # geodesic-from-source value u as the LAST column.
        attr_dim, keep, off = 0, [], 0
        self._geo_center_cols: Optional[Tuple[int, int]] = None
        for a in self.attributes:
            n = ATTRIBUTE_DIMS.get(a, 0)
            if a == "geodesic_center" and self.drop_geodesic_center:
                self._geo_center_cols = (off, off + n)
            else:
                keep.extend(range(off, off + n))
            off += n
            attr_dim += n
        keep.append(attr_dim)  # the u column
        self.entry_size = attr_dim + 1
        self.input_dim = len(keep)
        self.register_buffer("_keep_cols", torch.tensor(keep, dtype=torch.long), persistent=False)

        # ── network (Fig. 3) ─────────────────────────────────────────────
        self.encoder = SharedPointEncoder(
            input_dim=self.input_dim, stage_widths=stage_widths,
            blocks_per_stage=blocks_per_stage, latent_dim=hp["latent_dim"],
            activation=hp["activation"], negative_slope=hp["negative_slope"],
            residual=hp["residual"])
        self.head = _build_head(hp["latent_dim"], head_dims, head_negative_slope)

        self.hparams: Dict[str, Any] = dict(
            preset=preset or DEFAULT_PRESET, **hp,
            stage_widths=tuple(int(w) for w in stage_widths),
            blocks_per_stage=int(blocks_per_stage),
            head_dims=tuple(int(h) for h in head_dims),
            head_negative_slope=float(head_negative_slope),
            input_dim=self.input_dim, entry_size=self.entry_size,
            drop_geodesic_center=self.drop_geodesic_center,
        )

    # ------------------------------------------------------------------
    # construction helpers
    # ------------------------------------------------------------------
    @classmethod
    def from_config(cls, config: Dict[str, Any]) -> "DeepAccurateSolver":
        """Build from a flat model-config dict (training YAML ``model:`` section
        merged with dataset-derived ``attributes`` / ``max_neighbors``).

        Consumes ``attributes, max_neighbors, point_attributes,
        drop_geodesic_center`` and the ``solver_*`` keys of
        :data:`SOLVER_CONFIG_KEYS`; every other key (transformer knobs such as
        ``embed_dim``, ``pos_encoding_type``, …) is ignored.
        """
        kwargs: Dict[str, Any] = {}
        for key in ("attributes", "max_neighbors", "point_attributes", "drop_geodesic_center"):
            if config.get(key) is not None:
                kwargs[key] = config[key]
        for yaml_key, ctor_key in SOLVER_CONFIG_KEYS.items():
            val = config.get(yaml_key)
            if val is None:
                continue
            kwargs[ctor_key] = tuple(val) if isinstance(val, (list, tuple)) else val
        return cls(**kwargs)

    # ------------------------------------------------------------------
    # forward
    # ------------------------------------------------------------------
    def _select_columns(self, neighborhood: torch.Tensor) -> torch.Tensor:
        if neighborhood.shape[-1] != self.entry_size:
            raise ValueError(
                f"DeepAccurateSolver expects neighbour rows of width {self.entry_size} "
                f"(attributes {self.attributes} + u), got {neighborhood.shape[-1]}")
        if self._geo_center_cols is None:
            return neighborhood
        return neighborhood.index_select(-1, self._keep_cols)

    def _pool(self, tokens: torch.Tensor, valid_mask: torch.Tensor
              ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Masked per-feature pooling over the VALID neighbours.

        ``max``: Fig. 3 max pooling. Invalid rows are filled with the dtype's
        lowest finite value so the max ignores them; a patch with zero valid
        neighbours pools to zeros (D15) instead of raising / producing -inf.
        ``avg``: Table 4 Model 2 — mean over valid rows (zeros when none).
        Returns ``(pooled (B, L), argmax (B, L) or None)``.
        """
        mask = valid_mask.unsqueeze(-1)                      # (B, N, 1)
        any_valid = valid_mask.any(dim=1, keepdim=True)      # (B, 1)
        if self.pool == "max":
            lowest = torch.finfo(tokens.dtype).min
            pooled, argmax = tokens.masked_fill(~mask, lowest).max(dim=1)
            pooled = torch.where(any_valid, pooled, torch.zeros_like(pooled))
            return pooled, argmax
        summed = tokens.masked_fill(~mask, 0.0).sum(dim=1)
        count = valid_mask.sum(dim=1, keepdim=True).clamp(min=1).to(tokens.dtype)
        return summed / count, None

    def forward(
        self,
        neighborhood: torch.Tensor,
        point_features: Optional[torch.Tensor] = None,
        valid_mask: Optional[torch.Tensor] = None,
        return_embeddings: bool = False,
    ):
        """Predict the (canonical) geodesic distance of the centre point.

        Args:
            neighborhood: (B, N, entry_size) neighbour rows ``[attributes…, u]``.
            point_features: (B, P) — ignored (paper: neighbours only).
            valid_mask: (B, N) bool, True for real (visited) neighbours; ``None``
                ⇒ all valid.
            return_embeddings: also return the per-neighbour latents, the pooled
                latent and the §7 / Fig. 16 diagnostics.

        Returns:
            (B, 1) prediction, or a dict when ``return_embeddings`` is True with
            ``prediction, neighbor_tokens (B,N,L), pooled (B,L), latent_nonzero (B,),
            argmax_share (B,N) [max pool only, else None], attention_mask (B,N)``.
        """
        batch_size, n_nbrs = neighborhood.shape[0], neighborhood.shape[1]
        if valid_mask is None:
            valid_mask = torch.ones(batch_size, n_nbrs, dtype=torch.bool, device=neighborhood.device)
        valid_mask = valid_mask.bool()

        x = self._select_columns(neighborhood)
        tokens = self.encoder(x)                              # (B, N, L)
        pooled, argmax = self._pool(tokens, valid_mask)       # (B, L)
        prediction = self.head(pooled)                        # (B, 1)

        if not return_embeddings:
            return prediction

        latent_dim = pooled.shape[-1]
        argmax_share = None
        if argmax is not None:
            counts = F.one_hot(argmax, num_classes=n_nbrs).sum(dim=1).to(pooled.dtype)  # (B, N)
            argmax_share = counts / float(latent_dim)
            argmax_share = torch.where(valid_mask.any(dim=1, keepdim=True), argmax_share,
                                       torch.zeros_like(argmax_share))
        return {
            "prediction": prediction,
            "neighbor_tokens": tokens,
            "pooled": pooled,
            "latent_nonzero": (pooled != 0).sum(dim=-1),
            "argmax_share": argmax_share,
            "attention_mask": valid_mask,
        }

    # Same loss / metric definitions as the transformer (Eq. 11 = loss_type 'mse').
    get_loss = _GPT.get_loss
    get_metrics = _GPT.get_metrics

    # ------------------------------------------------------------------
    # info
    # ------------------------------------------------------------------
    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def print_model_info(self):
        hp = self.hparams
        print("=" * 80)
        print("DeepAccurateSolver (arXiv:2602.22275v1 Fig. 3 — residual point-MLP + pooling)")
        print("=" * 80)
        print(f"Neighbor attributes: {self.attributes}  (geodesic_center dropped: {self.drop_geodesic_center})")
        print(f"Per-neighbor input dim: {self.input_dim}  (row width {self.entry_size})")
        print(f"Point features: IGNORED (point_attributes={self.point_attributes})")
        print(f"Max neighbors (informational): {self.max_neighbors}")
        print(f"Preset: {hp['preset']}  residual={hp['residual']}  activation={hp['activation']}"
              f"(slope {hp['negative_slope']})  pool={hp['pool']}")
        print(f"Encoder: {self.input_dim} -> " + " -> ".join(
            f"{w} [x{hp['blocks_per_stage']} Pres]" for w in hp['stage_widths'])
              + f" -> latent {hp['latent_dim']}")
        print(f"Head: {hp['latent_dim']} -> {' -> '.join(str(h) for h in hp['head_dims'])} -> 1"
              f"  (LeakyReLU {hp['head_negative_slope']})")
        total = self.num_parameters()
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"Total parameters: {total:,}")
        print(f"Trainable parameters: {trainable:,}")
        print("=" * 80)


# ----------------------------------------------------------------------
# state-dict introspection (ModelHandler support)
# ----------------------------------------------------------------------
def is_deep_solver_state_dict(sd: Dict[str, Any]) -> bool:
    """True iff ``sd`` has the solver's layout (``encoder.stages.*`` + ``head.*``
    and no transformer ``cls_token`` / ``encoder_blocks``)."""
    keys = list(sd.keys())
    has_solver = any(k.startswith("encoder.stages.") for k in keys) and \
        any(k.startswith("head.") for k in keys)
    has_transformer = any(k == "cls_token" or k.startswith("encoder_blocks.") for k in keys)
    return has_solver and not has_transformer


def infer_solver_structure_from_state_dict(sd: Dict[str, Any]) -> Dict[str, Any]:
    """Recover the STRUCTURAL hyper-parameters from tensor shapes.

    Returns ``input_dim, stage_widths, blocks_per_stage, latent_dim, head_dims``.
    ``residual`` / activation / slope / pool leave no footprint in the state dict
    (identical parameter layout) — those come from the training YAML preset.
    """
    def _idx(prefix: str, suffix: str) -> List[int]:
        out = set()
        for k in sd:
            if k.startswith(prefix) and k.endswith(suffix):
                rest = k[len(prefix):-len(suffix)]
                head = rest.split(".")[0]
                if head.isdigit():
                    out.add(int(head))
        return sorted(out)

    stage_ids = _idx("encoder.stages.", ".proj.weight")
    if not stage_ids:
        raise ValueError("state dict has no DeepAccurateSolver encoder stages")
    stage_widths = tuple(int(sd[f"encoder.stages.{i}.proj.weight"].shape[0]) for i in stage_ids)
    input_dim = int(sd["encoder.stages.0.proj.weight"].shape[1])
    blocks_per_stage = len(_idx("encoder.stages.0.blocks.", ".fc1.weight"))
    latent_dim = int(sd["encoder.out.weight"].shape[0])
    head_ids = _idx("head.", ".weight")
    head_out = [int(sd[f"head.{i}.weight"].shape[0]) for i in head_ids]
    if not head_out or head_out[-1] != 1:
        raise ValueError("DeepAccurateSolver head must end in a Linear(->1) layer")
    return dict(input_dim=input_dim, stage_widths=stage_widths,
                blocks_per_stage=blocks_per_stage, latent_dim=latent_dim,
                head_dims=tuple(head_out[:-1]))


__all__ = [
    "ARCHITECTURE_NAME", "SOLVER_PRESETS", "DEFAULT_PRESET", "SOLVER_CONFIG_KEYS",
    "resolve_solver_hparams", "solver_input_dim", "PointResidualBlock",
    "SharedPointEncoder", "DeepAccurateSolver", "is_deep_solver_state_dict",
    "infer_solver_structure_from_state_dict",
]

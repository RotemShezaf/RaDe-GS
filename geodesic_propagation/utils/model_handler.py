"""
Model handler for loading and using geodesic distance prediction models.

This module provides utilities for:
- Loading trained GaussianPatchTransformer models
- Running inference on Gaussian patches
- Managing model configuration
"""

import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional, List, Union
import json
import sys

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# DeepAccurateSolver no-YAML fallback: (input width - 1) → attribute list. The
# solver drops geodesic_center, so `xyz` and `xyz+geodesic_center` both map to
# width 4 — hence only a fallback (ModelHandler._infer_solver_config).
_SOLVER_DIM_TO_ATTRS: Dict[int, List[str]] = {
    3: ["xyz"],
    4: ["xyz", "opacity"],
    6: ["xyz", "normals"],
    7: ["xyz", "opacity", "scale"],
    11: ["xyz", "opacity", "scale", "rotation"],
    14: ["xyz", "opacity", "scale", "rotation", "sh"],
}


class ModelHandler:
    """
    Handler for loading and using geodesic distance prediction models.
    
    This class manages:
    - Model loading from checkpoints
    - Configuration management
    - Inference on Gaussian patches
    """
    
    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        config: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None,
        train_config_path: Optional[Union[str, Path]] = None,
        arith_dtype: Optional[str] = None,
    ):
        """
        Initialize the model handler.

        Args:
            model_path: Path to model checkpoint (.pt/.pth file)
            config: Model configuration dict (if not loading from checkpoint)
            device: Device to use ('cuda', 'cpu', or None for auto-detection)
            train_config_path: Explicit path to the training YAML that produced
                this checkpoint. When the caller already knows this (e.g. it
                was passed as ``--train_config`` on the CLI), pass it here
                instead of relying on a same-named "companion YAML" living
                next to the checkpoint — that convention only holds if someone
                remembered to copy the YAML into the checkpoint dir, which is
                not the case for most checkpoints (they only ever contain
                ``best_model.pth``). Takes precedence over the checkpoint-dir
                search in ``_load_yaml_config``.
            arith_dtype: Opt-in INFERENCE-ONLY arithmetic override
                (plan_haber_h_embedding_correction_2026-12-01, step E-1).
                ``"float64"`` upcasts a float32 checkpoint AFTER its weights are
                loaded, so the SAME trained weights (exactly representable in
                float64) are evaluated in float64 arithmetic. ``None`` (default)
                = unchanged: the checkpoint weight dtype decides.
        """
        if arith_dtype not in (None, "float32", "float64"):
            raise ValueError(f"arith_dtype must be None|float32|float64, got {arith_dtype!r}")
        self._arith_dtype = arith_dtype
        # Set device
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        self.model: Optional[nn.Module] = None
        self.config: Dict[str, Any] = config or {}
        self.model_path = Path(model_path) if model_path else None
        self._raw_yaml: Optional[Dict[str, Any]] = None  # full companion YAML
        self._train_config_path_override: Optional[Path] = (
            Path(train_config_path) if train_config_path else None
        )

        if model_path is not None:
            self.load_model(model_path)

    def _load_yaml_config(self, model_path: Path) -> Optional[Dict[str, Any]]:
        """
        Resolve a companion YAML config for a checkpoint.

        Preferred source: the explicit ``train_config_path`` passed to the
        constructor. The caller (e.g. run_eval_propagation.py) already knows
        exactly which training YAML produced this checkpoint — there is no
        need to guess or require it to be copied next to the checkpoint file.

        Falls back to searching next to the checkpoint (legacy convention,
        kept for callers that don't have the training YAML path handy):
        1. <checkpoint_dir>/<checkpoint_stem>.yaml  (e.g. best_model.yaml)
        2. <checkpoint_dir>/<checkpoint_dir_name>.yaml

        If found, reads the ``model`` section (training YAML format) or the
        flat dict (evaluate YAML format) and returns a flat model-config dict.
        Returns None if no YAML is found.
        """
        import yaml as _yaml

        if self._train_config_path_override is not None:
            candidates = [self._train_config_path_override]
        else:
            checkpoint_dir = model_path.parent
            dir_name = checkpoint_dir.name
            # Only search within the checkpoint directory — never fall back to
            # models/configs/ by guessing a name, which could silently load the
            # wrong config for a different dataset variant (e.g. old
            # combined_polynomial_ring3.yaml instead of
            # new_data_4_sources/combined_polynomial_ring3.yaml). If the exact
            # path is known, pass it via train_config_path instead.
            candidates = [
                checkpoint_dir / f"{model_path.stem}.yaml",
                checkpoint_dir / f"{dir_name}.yaml",
            ]

        for candidate in candidates:
            if candidate.exists():
                print(f"Loading model config from: {candidate}")
                with open(candidate, 'r') as f:
                    raw = _yaml.safe_load(f)
                self._raw_yaml = raw  # keep full YAML for dataset config etc.
                # Training YAMLs have a nested 'model' section; flatten it.
                cfg = raw.get('model', raw)
                return cfg

        return None

    def _infer_config_from_state_dict(self, sd: Dict[str, Any]) -> Dict[str, Any]:
        """
        Infer model configuration from state dict key names and tensor shapes.

        This is a best-effort inference used when no config was saved in the
        checkpoint.  It covers the parameters that actually affect the model
        structure (and therefore the state dict layout).
        """
        # ---- embed_dim -------------------------------------------------------
        embed_dim: int = int(sd['cls_token'].shape[2])

        # ---- max_neighbors ---------------------------------------------------
        # pos_embed.pe shape: [1, max_len, embed_dim] where
        #   max_len = (1 + use_point_token + max_neighbors) + 1  (the +1 is a safety margin)
        # We need to know use_point_token first (determined by whether point_encoder weights exist).
        has_point_encoder = any(k.startswith('point_encoder.') for k in sd)
        # use_point_token is True when point_encoder was used during training.
        # (When point_attributes=[] the encoder is omitted entirely.)
        point_token_offset = 1 if has_point_encoder else 0
        # max_len = 1 (CLS) + point_token_offset + max_neighbors + 1 (safety)
        max_neighbors: int = int(sd['pos_embed.pe'].shape[1]) - 1 - 1 - point_token_offset

        # ---- encoder_depth ---------------------------------------------------
        block_indices = {int(k.split('.')[1]) for k in sd if k.startswith('encoder_blocks.')}
        encoder_depth: int = len(block_indices)

        # ---- encoder_type ----------------------------------------------------
        # "linear" encoders use  neighbor_encoder.encoder.*
        # "conv"   encoders use  neighbor_encoder.first_conv.* / second_conv.*
        if any(k.startswith('neighbor_encoder.encoder.') for k in sd):
            encoder_type = 'linear'
        else:
            encoder_type = 'conv'

        # ---- attributes (inferred from neighbor encoder input dim) -----------
        # neighbor input = attribute_dim + 1 (geodesic distance)
        if encoder_type == 'linear':
            nb_input_dim = int(sd['neighbor_encoder.encoder.0.weight'].shape[1])
        else:
            nb_input_dim = int(sd['neighbor_encoder.first_conv.0.weight'].shape[1])
        attribute_dim = nb_input_dim - 1  # subtract geodesic distance channel

        # Map attribute_dim to the canonical attribute list used during training.
        _DIM_TO_ATTRS: Dict[int, List[str]] = {
            3:  ["xyz"],
            4:  ["xyz", "opacity"],
            6:  ["xyz", "scale"],
            7:  ["xyz", "opacity", "scale"],
            11: ["xyz", "opacity", "scale", "rotation"],
            14: ["xyz", "opacity", "scale", "rotation", "sh"],
        }
        # geodesic_center PE: a `geo_center_pos_embed` submodule means a
        # `geodesic_center` neighbor column is present (mesh track). The neighbor
        # input dim then includes it; map the REMAINING dims to the base attrs.
        has_geo_center = any(k.startswith('geo_center_pos_embed.') for k in sd)
        if has_geo_center:
            base_dim = attribute_dim - 1  # remove the geodesic_center channel
            base = {3: ["xyz"], 6: ["xyz", "normals"]}.get(base_dim, ["xyz"])
            attributes = base + ["geodesic_center"]
        else:
            attributes = _DIM_TO_ATTRS.get(attribute_dim, ["xyz", "opacity", "scale", "rotation", "sh"])
            if attribute_dim not in _DIM_TO_ATTRS:
                print(f"Warning: cannot map attribute_dim={attribute_dim} to a known attribute list; "
                      f"falling back to all attributes.")

        # ---- pool ------------------------------------------------------------
        # prediction_head.0.weight shape: [hidden, in_features]
        # in_features = N * embed_dim where N is pool multiplier
        head_in = int(sd['prediction_head.0.weight'].shape[1])
        pool_multiplier = head_in // embed_dim
        pool = {1: 'mean', 2: 'max', 3: 'max_mean'}.get(pool_multiplier, 'max')

        # ---- num_heads -------------------------------------------------------
        # A safe heuristic: largest power-of-2 that divides embed_dim and
        # keeps head_dim >= 16.
        num_heads = 8
        while num_heads > 1 and embed_dim // num_heads < 16:
            num_heads //= 2

        config = {
            'attributes': attributes,
            'max_neighbors': max_neighbors,
            'embed_dim': embed_dim,
            'encoder_depth': encoder_depth,
            'num_heads': num_heads,
            'encoder_type': encoder_type,
            'pool': pool,
            'point_attributes': None if has_point_encoder else [],
        }
        # pos_encoding_type / sort_by: 'geodesic_center' is the only variant
        # with a distinct submodule (geo_center_pos_embed) — everything else
        # is structurally ambiguous, since self.pos_embed is created
        # unconditionally regardless of pos_encoding_type ('index' and 'none'
        # have IDENTICAL state-dict shapes; they only differ in a forward()
        # branch). So only set these keys here when there is positive
        # evidence; otherwise leave them out and let the companion/train
        # config resolve them (load_model falls back to the model's own
        # 'index' default only when no config is available at all).
        if has_geo_center:
            config['pos_encoding_type'] = 'geodesic_center'
            config['sort_by'] = 'geodesic'
            # geo_pe_scale_learnable (2026-07-25) IS structural: a learnable
            # scale registers `geo_center_pos_embed._scale_raw` as a Parameter,
            # while a constant scale is a plain attribute absent from the state
            # dict. Infer it from the state dict so load_state_dict cannot fail
            # on an unexpected/missing key (the trained value is restored from
            # the checkpoint; only the flag has to match here).
            config['geo_pe_scale_learnable'] = \
                'geo_center_pos_embed._scale_raw' in sd
        print(f"Inferred config: {config}")
        return config

    # ------------------------------------------------------------------
    # DeepAccurateSolver checkpoints (2026-09-18, plan_deep_accurate_solver D25)
    # ------------------------------------------------------------------
    def _dataset_config_from_yaml(self) -> Optional[Dict[str, Any]]:
        """Load the dataset config referenced by the training YAML (``dataset.dataset_config``)."""
        import yaml as _yaml
        path = self.get_dataset_config_path()
        if not path:
            return None
        repo_root = Path(__file__).resolve().parents[2]
        for cand in (Path(path), repo_root / path):
            if cand.exists():
                return _yaml.safe_load(cand.read_text())
        return None

    def _infer_solver_config(self, sd: Dict[str, Any],
                             yaml_cfg: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        """Config for a DeepAccurateSolver checkpoint that carries no ``config``.

        Structural keys (``solver_stage_widths / _blocks_per_stage / _latent_dim /
        _head_dims`` and the input width) are read from the tensor shapes and are
        authoritative. ``residual`` / activation / slope / ``pool`` leave no
        state-dict footprint, so they come from the training YAML's
        ``solver_preset`` / ``solver_*`` keys (Model 1 when there is no YAML).
        Attributes live in the DATASET config the training YAML points to; they
        are resolved from there and VALIDATED against the checkpoint's input
        width (a mismatch raises instead of mis-feeding the model). Without any
        YAML the width map is ambiguous (``xyz`` and ``xyz+geodesic_center``
        both give 4) — ``xyz`` is assumed with a warning.
        """
        from models.deep_accurate_solver import (
            infer_solver_structure_from_state_dict, solver_input_dim)
        st = infer_solver_structure_from_state_dict(sd)
        cfg: Dict[str, Any] = dict(yaml_cfg or {})
        cfg['architecture'] = 'deep_solver'
        cfg['solver_stage_widths'] = list(st['stage_widths'])
        cfg['solver_blocks_per_stage'] = st['blocks_per_stage']
        cfg['solver_latent_dim'] = st['latent_dim']
        cfg['solver_head_dims'] = list(st['head_dims'])
        drop = bool(cfg.get('drop_geodesic_center', True))

        ds_cfg = self._dataset_config_from_yaml() if yaml_cfg is not None else None
        attrs = cfg.get('attributes')
        if attrs is None and ds_cfg is not None:
            attrs = [a for a in ds_cfg.get('attributes', ['xyz']) if not str(a).startswith('_')]
        if attrs is not None:
            expected = solver_input_dim(attrs, drop_geodesic_center=drop)
            if expected != st['input_dim']:
                raise ValueError(
                    f"DeepAccurateSolver checkpoint expects an input width of {st['input_dim']} "
                    f"but attributes {attrs} (drop_geodesic_center={drop}) give {expected}. "
                    f"Check --train_config and its dataset_config.")
        else:
            attrs = _SOLVER_DIM_TO_ATTRS.get(st['input_dim'] - 1)
            if attrs is None:
                raise ValueError(
                    f"Cannot infer attributes for a DeepAccurateSolver input width of "
                    f"{st['input_dim']}; pass train_config_path (its dataset_config "
                    f"holds the attribute list).")
            print(f"Warning: no training YAML — assuming attributes {attrs} from the "
                  f"solver input width {st['input_dim']}")
        cfg['attributes'] = list(attrs)
        cfg.setdefault('point_attributes', [])

        # max_neighbors is informational for a set model; take the MODEL cap
        # from the dataset config (model_ring_size_mapping ⇒ ring_size_mapping).
        if cfg.get('max_neighbors') is None and ds_cfg is not None:
            ring = (self._raw_yaml or {}).get('dataset', {}).get('ring')
            method = 'mahalanobis' if ds_cfg.get('use_mahalanobis', False) else 'euclidean'
            for key in ('model_ring_size_mapping', 'ring_size_mapping'):
                m = ds_cfg.get(key) or {}
                if ring is not None and method in m and ring in m[method]:
                    cfg['max_neighbors'] = int(m[method][ring])
                    break
        if cfg.get('max_neighbors') is None:
            cfg['max_neighbors'] = 32
        shown = {k: v for k, v in cfg.items()
                 if k.startswith('solver_') or k in ('attributes', 'max_neighbors')}
        print(f"Inferred DeepAccurateSolver config: {shown}")
        return cfg

    def _resolve_geo_pe_scale(self) -> None:
        """Resolve a preset-string ``geo_pe_scale`` in ``self.config`` to a float.

        Training YAMLs may carry ``model.geo_pe_scale: max_neighbors`` or
        ``: learnable`` (2026-07-25, sphere_iso track). The model constructor
        needs a number, so mirror the training-time resolution here using the
        SAME helper (``models.utils.resolve_geo_pe_scale``) and the dataset
        config referenced by the training YAML.

        For ``learnable`` the resolved number is only the INIT of a parameter
        that ``load_state_dict`` immediately overwrites with the trained value,
        so a missing dataset config degrades to 1.0 with a warning. For a
        constant scale the number is used as-is at inference and MUST be right,
        so an unresolvable preset raises instead of silently mispredicting.
        """
        import yaml as _yaml
        from models.utils import resolve_geo_pe_scale

        if self.config.get('architecture') == 'deep_solver':
            return  # DeepAccurateSolver has no geodesic PE (2026-09-18)
        raw = self.config.get('geo_pe_scale')
        if not isinstance(raw, str):
            return  # already numeric (or absent ⇒ constructor default 1.0)

        dataset_cfg_path = self.get_dataset_config_path()
        dataset_config, resolved_path = None, None
        if dataset_cfg_path:
            repo_root = Path(__file__).resolve().parents[2]
            for cand in (Path(dataset_cfg_path), repo_root / dataset_cfg_path):
                if cand.exists():
                    dataset_config = _yaml.safe_load(cand.read_text())
                    resolved_path = cand
                    break

        ring = (self._raw_yaml or {}).get('dataset', {}).get('ring')
        if dataset_config is None or ring is None:
            if raw == 'learnable' or self.config.get('geo_pe_scale_learnable'):
                print(f"Warning: geo_pe_scale={raw!r} but the dataset config "
                      f"({dataset_cfg_path}) / ring could not be resolved; "
                      f"using init 1.0 (the trained value is restored from the "
                      f"checkpoint, so this is safe for a learnable scale).")
                self.config['geo_pe_scale'] = 1.0
                self.config['geo_pe_scale_learnable'] = True
                return
            raise ValueError(
                f"geo_pe_scale={raw!r} needs the training dataset config to "
                f"resolve (patch_max_neighbors[ring]), but dataset_config="
                f"{dataset_cfg_path!r} / ring={ring!r} could not be loaded. "
                f"Pass the correct --train_config, or set a numeric "
                f"geo_pe_scale in the model YAML.")

        method = ('mahalanobis' if dataset_config.get('use_mahalanobis', False)
                  else 'euclidean')
        scale, learnable = resolve_geo_pe_scale(raw, dataset_config, ring, method)
        # The state-dict-inferred flag (if any) is authoritative for the
        # module's structure; the preset only supplies the numeric init.
        learnable = bool(self.config.get('geo_pe_scale_learnable', learnable))
        self.config['geo_pe_scale'] = scale
        self.config['geo_pe_scale_learnable'] = learnable
        print(f"Resolved geo_pe_scale={raw!r} -> {scale} "
              f"(learnable={learnable}) via {resolved_path}")

    def load_model(self, model_path: Union[str, Path]):
        """
        Load a model from a checkpoint file.

        Args:
            model_path: Path to the checkpoint file
        """
        from models.GaussianPatchTransformer import (
            GaussianPatchTransformer,
            create_gaussian_patch_transformer
        )
        
        model_path = Path(model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
        
        print(f"Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
        
        # Extract config from checkpoint
        if 'config' in checkpoint:
            self.config = checkpoint['config']
        elif 'model_config' in checkpoint:
            self.config = checkpoint['model_config']
        else:
            # No config saved — always infer structurally-critical parameters
            # (attributes, max_neighbors, embed_dim, encoder_type, pool, encoder_depth)
            # from the state dict, then overlay any values from a companion YAML.
            sd = checkpoint.get('model_state_dict', checkpoint)
            yaml_cfg = self._load_yaml_config(model_path)
            from models.deep_accurate_solver import is_deep_solver_state_dict
            if is_deep_solver_state_dict(sd):
                # DeepAccurateSolver checkpoint (2026-09-18, plan_deep_accurate_solver
                # D25): STRUCTURE (input width, stage widths, latent, head) from the
                # tensor shapes; the non-structural Table-4 flags and the attribute
                # list from the training YAML / its dataset config (validated
                # against the input width). No cls_token / encoder_blocks here, so
                # the transformer inference below must not run on it.
                self.config = self._infer_solver_config(sd, yaml_cfg)
            else:
                inferred = self._infer_config_from_state_dict(sd)
                if yaml_cfg is not None:
                    # YAML provides non-structural training settings; structural
                    # keys inferred from state-dict take precedence — EXCEPT
                    # pos_encoding_type/sort_by, which _infer_config_from_state_dict
                    # only includes when it has positive evidence (geo_center_pos_embed
                    # present). If it didn't include them, trust the YAML instead of
                    # silently defaulting to 'index' (see _infer_config_from_state_dict).
                    structural_keys = {'attributes', 'max_neighbors', 'embed_dim',
                                       'encoder_depth', 'encoder_type', 'pool',
                                       'num_heads', 'point_attributes',
                                       'geo_pe_scale_learnable'}
                    structural_keys |= inferred.keys() & {'pos_encoding_type', 'sort_by'}
                    merged = {**yaml_cfg, **{k: v for k, v in inferred.items()
                                             if k in structural_keys}}
                    # geo_center_mode: drop WITHOUT the geodesic PE (the `none` ablation,
                    # 2026-11-29): the encoder width then equals the attributes minus
                    # `geodesic_center`, so the inferred list lacks the column the input
                    # builder still feeds (it is dropped inside the model). Restore the
                    # dataset's attribute list, or every forward fails on a 5-vs-4 width.
                    if merged.get('geo_center_mode') == 'drop' \
                            and 'geodesic_center' not in (merged.get('attributes') or []):
                        dcfg = self._dataset_config_from_yaml() or {}
                        d_attrs = [x for x in dcfg.get('attributes', []) if not x.startswith('_')]
                        if 'geodesic_center' in d_attrs and \
                                [x for x in d_attrs if x != 'geodesic_center'] == merged.get('attributes'):
                            merged['attributes'] = d_attrs
                    # Opt-in aux columns of the h-embedding / FMM-correction models
                    # (2026-12-01, plan_haber_h_embedding_correction): they are
                    # selected INSIDE the model, so the encoder width does not reveal
                    # them — the dataset's attribute list is authoritative.
                    _dcfg = self._dataset_config_from_yaml() or {}
                    _d_attrs = [x for x in _dcfg.get('attributes', []) if not x.startswith('_')]
                    if any(x in _d_attrs for x in ('fmm', 'h_local', 'h_rel', 'src_euclid')):
                        merged['attributes'] = _d_attrs
                    self.config = merged
                else:
                    self.config = inferred

        # geo_pe_scale may be a PRESET STRING in the training YAML
        # ('max_neighbors' / 'learnable'); resolve it to a number before the
        # model constructor, which requires a float.
        self._resolve_geo_pe_scale()

        # Create model
        self.model = create_gaussian_patch_transformer(config=self.config)

        # Locate the state dict
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            # Assume checkpoint is just the state dict
            state_dict = checkpoint

        # Model compute precision (plan_sphere_iso_f64_k4_2026-07-31): the saved
        # WEIGHTS are authoritative — a float64-trained model must be doubled
        # BEFORE load_state_dict (copy_ would otherwise silently downcast the
        # trained weights to the float32 module). float32 checkpoints (incl.
        # boundary-cast mode: float64 data, float32 model) stay float32; the
        # predict() boundary cast handles float64 inputs.
        sd_dtype = next((v.dtype for v in state_dict.values()
                         if torch.is_tensor(v) and v.is_floating_point()),
                        torch.float32)
        if sd_dtype == torch.float64:
            self.model = self.model.double()
            print("Checkpoint weights are float64 -> model runs in float64")

        self.model.load_state_dict(state_dict)

        # Inference-only arithmetic override (step E-1, 2026-12-01): upcast AFTER
        # the weights are in place, so the float32-trained values are kept exactly.
        if getattr(self, "_arith_dtype", None) == "float64" \
                and next(self.model.parameters()).dtype != torch.float64:
            self.model = self.model.double()
            print("arith_dtype=float64 -> float32-trained weights run in float64 arithmetic")
        elif getattr(self, "_arith_dtype", None) == "float32" \
                and next(self.model.parameters()).dtype != torch.float32:
            raise ValueError("arith_dtype=float32 on a float64 checkpoint would "
                             "round the trained weights; not supported.")

        self.model.to(self.device)
        self.model.eval()
        
        self.model_path = model_path
        print(f"Model loaded successfully on {self.device}")
        self.print_model_info()
    
    def create_model(self, config: Dict[str, Any]):
        """
        Create a new model from configuration (for testing/debugging).
        
        Args:
            config: Model configuration dictionary
        """
        from models.GaussianPatchTransformer import create_gaussian_patch_transformer
        
        self.config = config
        self.model = create_gaussian_patch_transformer(config=config)
        self.model.to(self.device)
        self.model.eval()
        
        print(f"Model created on {self.device}")
    
    def predict(
        self,
        neighborhood: torch.Tensor,
        point_features: torch.Tensor,
        valid_mask: torch.Tensor,
        return_embeddings: bool = False
    ) -> Union[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Predict geodesic distances for a batch of points.
        
        Args:
            neighborhood: Neighbor features (batch, max_neighbors, entry_size)
            point_features: Point features (batch, point_feature_dim)
            valid_mask: Boolean mask (batch, max_neighbors)
            return_embeddings: Whether to return intermediate embeddings
            
        Returns:
            Predicted distances (batch, 1) or dict with predictions and embeddings
        """
        if self.model is None:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        # Move to device
        neighborhood = neighborhood.to(self.device)
        point_features = point_features.to(self.device)
        valid_mask = valid_mask.to(self.device)

        # Boundary cast (plan_sphere_iso_f64_k4_2026-07-31): inputs arrive in
        # the DATA dtype (float64 pipelines); the model computes in its own
        # precision and the prediction is cast back to the data dtype so
        # downstream denormalization stays at data precision. All casts are
        # no-ops in the default float32/float32 case.
        in_dtype = neighborhood.dtype
        model_dtype = next(self.model.parameters()).dtype
        if neighborhood.is_floating_point() and in_dtype != model_dtype:
            neighborhood = neighborhood.to(model_dtype)
            point_features = point_features.to(model_dtype)

        with torch.no_grad():
            output = self.model(
                neighborhood,
                point_features,
                valid_mask,
                return_embeddings=return_embeddings
            )

        if torch.is_tensor(output) and output.is_floating_point() \
                and output.dtype != in_dtype:
            output = output.to(in_dtype)
        return output
    
    def predict_single(
        self,
        neighborhood: torch.Tensor,
        point_features: torch.Tensor,
        valid_mask: torch.Tensor
    ) -> float:
        """
        Predict geodesic distance for a single point.
        
        Args:
            neighborhood: Neighbor features (max_neighbors, entry_size)
            point_features: Point features (point_feature_dim,)
            valid_mask: Boolean mask (max_neighbors,)
            
        Returns:
            Predicted geodesic distance (float)
        """
        # Add batch dimension
        neighborhood = neighborhood.unsqueeze(0)
        point_features = point_features.unsqueeze(0)
        valid_mask = valid_mask.unsqueeze(0)
        
        prediction = self.predict(neighborhood, point_features, valid_mask)
        return prediction[0, 0].item()
    
    def get_attributes(self) -> List[str]:
        """Get the list of attributes the model uses."""
        return self.config.get('attributes', ["xyz"])
    
    def get_max_neighbors(self) -> int:
        """Get the maximum number of neighbors the model expects."""
        return self.config.get('max_neighbors', 32)
    
    def get_point_attributes(self) -> Optional[List[str]]:
        """Get the point attributes the model uses."""
        return self.config.get('point_attributes', None)
    
    def get_transforms_config(self) -> Optional[list]:
        """Return the training transforms config from the companion YAML.

        Looks in ``dataset.transforms`` of the full training YAML that was
        loaded alongside the checkpoint.  Returns ``None`` if no YAML was
        found or if it does not contain transforms.
        """
        if self._raw_yaml is None:
            return None
        dataset_cfg = self._raw_yaml.get('dataset', {})
        return dataset_cfg.get('transforms', None)

    def get_dataset_config_path(self) -> Optional[str]:
        """Return the ``dataset.dataset_config`` path from the companion YAML.

        This is the path to the dataset config YAML used during training.
        Returns ``None`` if no companion YAML was loaded or the key is absent.
        """
        if self._raw_yaml is None:
            return None
        dataset_cfg = self._raw_yaml.get('dataset', {})
        return dataset_cfg.get('dataset_config', None)

    def get_ring(self) -> Optional[int]:
        """Return the ``dataset.ring`` value from the companion YAML."""
        if self._raw_yaml is None:
            return None
        dataset_cfg = self._raw_yaml.get('dataset', {})
        return dataset_cfg.get('ring', None)

    def print_model_info(self):
        """Print model information."""
        if self.model is not None:
            self.model.print_model_info()
    
    def save_checkpoint(
        self,
        save_path: Union[str, Path],
        epoch: int = 0,
        optimizer_state: Optional[Dict] = None,
        extra_info: Optional[Dict] = None
    ):
        """
        Save model checkpoint.
        
        Args:
            save_path: Path to save the checkpoint
            epoch: Current epoch number
            optimizer_state: Optimizer state dict
            extra_info: Additional information to save
        """
        if self.model is None:
            raise RuntimeError("No model to save")
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
        }
        
        if optimizer_state is not None:
            checkpoint['optimizer_state_dict'] = optimizer_state
        
        if extra_info is not None:
            checkpoint.update(extra_info)
        
        torch.save(checkpoint, save_path)
        print(f"Checkpoint saved to: {save_path}")


def load_model_from_checkpoint(
    checkpoint_path: Union[str, Path],
    device: Optional[str] = None
) -> ModelHandler:
    """
    Convenience function to load a model handler from a checkpoint.
    
    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to use
        
    Returns:
        Initialized ModelHandler with loaded model
    """
    return ModelHandler(model_path=checkpoint_path, device=device)


if __name__ == "__main__":
    """Test the model handler."""
    print("Testing ModelHandler...")
    
    # Create handler with a test model
    handler = ModelHandler()
    handler.create_model({
        'attributes': ["xyz", "opacity", "scale", "rotation", "sh"],
        'max_neighbors': 32,
        'embed_dim': 256,
        'encoder_depth': 4,
        'num_heads': 8,
    })
    
    # Test prediction
    from models.utils import get_attribute_dim
    
    attributes = handler.get_attributes()
    max_neighbors = handler.get_max_neighbors()
    
    neighbor_feature_dim = get_attribute_dim(attributes) + 1
    point_feature_dim = get_attribute_dim(attributes)
    
    batch_size = 4
    neighborhood = torch.randn(batch_size, max_neighbors, neighbor_feature_dim)
    point_features = torch.randn(batch_size, point_feature_dim)
    valid_mask = torch.ones(batch_size, max_neighbors, dtype=torch.bool)
    valid_mask[:, -5:] = False
    
    predictions = handler.predict(neighborhood, point_features, valid_mask)
    print(f"Predictions shape: {predictions.shape}")
    print(f"Sample predictions: {predictions[:, 0].tolist()}")
    
    print("\n✓ ModelHandler tests passed!")

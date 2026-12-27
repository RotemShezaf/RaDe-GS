#!/usr/bin/env python3
"""
Generate training examples from Gaussian splats for TOSCA shapes.

This script is the TOSCA-specific counterpart of create_gaussian_training_patches.py.
It shares the same overall pipeline and uses the same uniform source sampling
strategy via :func:`generate_training_examples` from
``DataSets.utils.training_patches_helpers``.

The only TOSCA-specific behaviour is the shape/texture extraction from the path
convention produced by ``create_synthetic_colmap_dataset_from_mesh_tosca.py``.

TOSCA PATH CONVENTION
---------------------
After running create_synthetic_colmap_dataset_from_mesh_tosca.py, Gaussian
outputs live under:
  {synth_data_base}/{texture}_texture/{shape}/{colmap_resolution}/light_{id}/

The shape name (e.g. ``cat0``, ``centaur1``) is extracted automatically from
each output path, or you may specify ``--shape`` explicitly for single-source
mode.

USAGE
-----
  # Single shape via command line
  python DataSets/create_tosca_training_patches.py \\
      --gaussian_output TrainData/TOSCA/SyntheticColmapData/colors_texture/cat0/high_res/light_0/output \\
      --output_dir TrainData/datasets/gaussian_patches/tosca_cat0_colors \\
      --num_iterations 1000

  # Multi-output via config (shape auto-detected from each path)
  python DataSets/create_tosca_training_patches.py \\
      --config DataSets/configs/tosca/tosca_cat0_colors.yaml

  # All shapes via combined config
  python DataSets/create_tosca_training_patches.py \\
      --config DataSets/configs/tosca/combined_tosca_all.yaml
"""

import os
import sys
import argparse
import json
import multiprocessing
import yaml
import numpy as np
from pathlib import Path
from typing import Dict, Tuple, Optional, List
from datetime import datetime

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
project_root = Path(__file__).resolve().parent.parent
script_dir = str(Path(__file__).resolve().parent)
if script_dir in sys.path:
    sys.path.remove(script_dir)
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from GenerateData.utils.load_utils import load_gaussian_data_cpu
from utils.misc import fps_gs
from DataSets.utils.config_utils import (
    load_config,
    get_data_sources,
    get_ring_size_mapping,
    resolve_geodesic_data_path,
    load_geodesic_distances,
    is_multi_source_config,
    is_gaussian_outputs_file,
    resolve_gaussian_outputs,
)
from DataSets.utils.training_patches_helpers import (
    compute_gaussian_normals,
    create_train_example,
    generate_training_examples,
    merge_config_with_args,
    compute_scale_stats,
    GaussianData,
    PatchConfig,
    load_sdf_values,
)
from GenerateData.utils.data_generation_utils import (
    get_all_points_nbrs_all_rings,
    mesh_topology_ring1,
    get_neighborhood_by_ring,
)
import trimesh


# ===========================================================================
# TOSCA path utilities
# ===========================================================================

def extract_tosca_shape_from_path(gaussian_output_path: Path) -> Optional[str]:
    """Infer the TOSCA shape name from a Gaussian output path.

    Looks for a path segment that is a known TOSCA shape directory name.
    The expected directory layout is::

        …/{texture}_texture/{shape}/{resolution}/light_{id}/output

    so the shape appears **two levels above** ``light_*/`` (or three above
    ``output/``).

    Falls back to the first segment that starts with a lowercase letter and
    does NOT end with ``_texture``.

    Args:
        gaussian_output_path: The Gaussian output directory.

    Returns:
        The shape name (e.g. ``cat0``), or *None* if it cannot be inferred.
    """
    parts = list(Path(gaussian_output_path).parts)

    # Heuristic 1: look for 'light_*' and take two levels up
    for i, part in enumerate(parts):
        if part.startswith("light_") and i >= 2:
            candidate = parts[i - 1]          # resolution (e.g. high_res)
            shape_candidate = parts[i - 2]    # shape (e.g. cat0)
            if not shape_candidate.endswith("_texture"):
                return shape_candidate

    # Heuristic 2: first lowercase segment before 'output' that is not a
    # resolution tag and not *_texture
    for i, part in enumerate(parts):
        if (part[0:1].islower()
            and not part.endswith("_texture")
            and part not in {"output", "high_res", "low_res", "med_res"}
            and not part.startswith("light_")):
            return part

    return None


# ===========================================================================
# parse_args
# ===========================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate TOSCA training patches from Gaussian splats",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config", type=str, default=None,
        help="Path to YAML config file. CLI args override config values.",
    )
    parser.add_argument(
        "--gaussian_output", type=str, default=None,
        help="Path to Gaussian output folder, or .txt listing multiple paths.",
    )
    parser.add_argument(
        "--shape", type=str, default=None,
        help="TOSCA shape name (e.g. cat0). Auto-inferred from path if not given.",
    )
    parser.add_argument(
        "--iteration", type=int, default=None,
        help="Training iteration to use (default: highest available).",
    )
    parser.add_argument(
        "--geodesic_data", type=str, default=None,
        help="Explicit path to precomputed geodesic NPZ. "
             "If not set, auto-detected from "
             "{gaussian_output}/geodesic_distance/gt_geodesic.npz",
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Directory to save training examples.",
    )
    parser.add_argument("--num_iterations", type=int, default=1000)
    parser.add_argument("--num_sources", type=int, default=1)
    parser.add_argument("--num_train_points", type=int, default=100)
    parser.add_argument("--use_mahalanobis", action="store_true")
    parser.add_argument("--use_r1_min_val", action="store_true")
    parser.add_argument("--n_neighbors", type=int, default=22)
    parser.add_argument("--adaptive_target_ring", type=int, default=None,
                        help="Ring level to optimize with adaptive kNN")
    parser.add_argument("--adaptive_target_neighbors", type=int, default=None,
                        help="Desired ring-k neighbor count for adaptive kNN")
    parser.add_argument("--adaptive_k_boost", type=int, default=20,
                        help="Maximum boosted k for deficient points in adaptive kNN mode")
    parser.add_argument("--adaptive_max_mean_cut", type=float, default=5.0,
                        help="Stop adaptive binary search when mean cut <= this value")
    parser.add_argument("--adaptive_max_steps", type=int, default=5,
                        help="Maximum binary-search steps in adaptive kNN mode")
    parser.add_argument("--symmetrize_neighbors", action="store_true",
                        help="Make the ring-1 neighbor graph undirected (add reverse edges). "
                             "Default off. Point-cloud input only; mesh topology is already symmetric.")
    parser.add_argument("--mahalanobis_candidate_factor", type=int, default=8,
                        help="Euclidean candidate-pool multiplier for two-stage Mahalanobis "
                             "neighbor selection (pool = factor × n_neighbors). Used with --use_mahalanobis.")
    parser.add_argument("--use_recursive_knn", action="store_true",
                        help="Use the paper's recursive KNN_{i,k} (Eq 15, arXiv:2602.22275v1 §5.3): "
                             "ring-1 = KNN with the small fixed --recursive_k (Euclidean or Mahalanobis), "
                             "higher rings via the recursive union. Precedence over adaptive kNN. Default off.")
    parser.add_argument("--recursive_k", type=int, default=6,
                        help="Fixed small ring-1 k for recursive KNN (paper value: 6).")
    parser.add_argument("--recursive_levels", type=int, default=3,
                        help="Recursion-depth cap/default for recursive KNN (paper value: 3). "
                             "The --rings list drives the actual depths; informational.")
    parser.add_argument("--rings", type=int, nargs="+", default=[2, 3])
    parser.add_argument(
        "--attributes", type=str, nargs="+", default=["xyz"],
        choices=["xyz", "scale", "opacity", "rotation", "sh",
                 "normals", "euclidean_distances", "sdf"],
    )
    parser.add_argument(
        "--add_normals", action="store_true",
        help="[DEPRECATED] Use --attributes normals instead.",
    )
    parser.add_argument(
        "--add_euclidean_distance", action="store_true",
        help="[DEPRECATED] Use --attributes euclidean_distances instead.",
    )
    parser.add_argument("--nn_mean", type=float, default=1.0)
    parser.add_argument("--normalize_per_patch", action="store_true")
    parser.add_argument(
        "--mask_attributes", type=str, nargs="+", default=[],
        choices=["xyz", "opacity", "rotation", "scale", "sh",
                 "normals", "euclidean_distances", "geodesic_distance", "sdf"],
    )
    parser.add_argument("--mask_constant", type=float, default=-10.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--uniform_wavefront_sampling",
        action="store_true",
        help=(
            "Sample training points uniformly across geodesic-distance strata "
            "(equal count per distance bucket). Ensures every wavefront distance "
            "is equally represented regardless of point density."
        ),
    )
    parser.add_argument(
        "--add_reverse_ring1_neighbors",
        action="store_true",
        help=(
            "When a training point has no valid ring-k neighbors (geodesic ≤ p_u), "
            "inject its inverse ring-1 neighbors whose geodesic ≤ p_u as valid "
            "neighbors instead of discarding the example."
        ),
    )
    parser.add_argument(
        "--truncate_ring_priority",
        action="store_true",
        help=(
            "When truncating valid neighbors over the ring_size_mapping cap, remove "
            "OUTER-ring (higher BFS hop) neighbors first, then farthest-Euclidean, "
            "always keeping the geo-min (min_input) neighbor. Default: closest-Euclidean."
        ),
    )
    parser.add_argument(
        "--use_geodesic_neighbors", action="store_true",
        help=(
            "MESH track, opt-in: rank/cull ring neighbors by GEODESIC-from-center "
            "(local_geodesic FMM) instead of Euclidean, and emit a 'geodesic_center' "
            "column (must be listed in --attributes). Default off ⇒ unchanged."
        ),
    )
    parser.add_argument(
        "--geodesic_margin", type=int, default=2,
        help="Extra BFS rings propagated by the local_geodesic FMM as the accuracy "
             "buffer (ring=R ⇒ propagate to R+margin). Default 2.",
    )
    parser.add_argument(
        "--geodesic_n_threads", type=int, default=-1,
        help="OpenMP threads for the local_geodesic solver (-1 = all cores).",
    )
    parser.add_argument(
        "--geodesic_method", type=str, default="fmm",
        choices=["fmm", "vtp", "mmp"],
        help="Geodesic-from-center solver: 'fmm' (approximate, fast; default), "
             "'mmp' (EXACT, bias-free, recommended for exact runs), or 'vtp' "
             "(exact where defined; may leave a few boundary targets +inf). "
             "See plans/plan_pipeline_bias_fixes_2026-07-14.md.",
    )
    parser.add_argument(
        "--num_output_workers", type=int, default=1,
        help="Parallel workers for processing multiple Gaussian outputs.",
    )
    parser.add_argument(
        "--fps_target", type=int, default=0,
        help="FPS downsample the Gaussian cloud to this many points before "
             "computing neighborhoods and generating patches. 0 = no downsampling.",
    )
    parser.add_argument(
        "--fps_downsample_pct",
        type=float,
        default=None,
        help="Percentage of Gaussians to retain via FPS (0-100). "
             "E.g. 90 keeps 90%% of Gaussians. Overrides --fps_target when set. "
             "Original Gaussian source indices are saved alongside the output.",
    )
    parser.add_argument(
        "--fps_attributes", type=str, nargs="+", default=["xyz"],
        choices=["xyz", "scale", "opacity", "rotation", "sh", "normals"],
        help="Attributes to use for FPS distance metric (default: xyz only).",
    )
    parser.add_argument(
        "--bad_mask_path",
        type=str,
        default="auto",
        help=(
            "Path to gt_geodesic_bad_mask.npz, 'auto' (default) to auto-detect "
            "next to the geodesic file, or 'none' to disable. Bad Gaussians are "
            "excluded from training targets and treated as inf when they appear "
            "as neighbors."
        ),
    )
    parser.add_argument(
        "--sdf_ply_filename",
        type=str,
        default="centers_sdf.ply",
        help=(
            "Filename of the SDF PLY file inside point_cloud/iteration_*/. "
            "Default: centers_sdf.ply. Use centers_sdf_mode_a_k2_rec.ply for "
            "the canonical TOSCA SDF variant."
        ),
    )
    parser.add_argument(
        "--input_type", choices=["point_cloud", "mesh"], default="point_cloud",
        help=(
            "point_cloud (default): Gaussian centers + Euclidean/Mahalanobis KNN. "
            "mesh: operate on multi-level mesh vertices with MESH-TOPOLOGY rings "
            "(ring-1 = 1-ring neighbors); xyz-only by default (normals optional)."
        ),
    )
    parser.add_argument(
        "--mesh_root", type=str, default="TrainData/TOSCA/mesh_multilevel",
        help="Root holding <shape>/level_<N>_v<count>/ for input_type=mesh.",
    )

    return parser.parse_args()


# ===========================================================================
# save_metadata
# ===========================================================================

def save_metadata(
    output_dir: Path,
    args: argparse.Namespace,
    num_gaussians: int,
    scale_stats: Dict,
    examples_info: Dict,
    surface_name: Optional[str] = None,
    texture: Optional[str] = None,
) -> None:
    """Save JSON + README metadata for a TOSCA training-patch run."""
    metadata = {
        'creation_info': {
            'timestamp': datetime.now().isoformat(),
            'script': 'create_tosca_training_patches.py',
            'description': 'TOSCA training examples for geodesic distance '
                           'learning on Gaussian splats',
        },
        'surface': {
            'name': surface_name if surface_name else 'Unknown',
            'type': 'TOSCA Gaussian Splatting Reconstruction',
            'texture': texture if texture else 'Not specified',
        },
        'gaussian_data': {
            'source_folder': str(getattr(args, 'gaussian_output', 'Unknown')),
            'iteration': (args.iteration
                          if hasattr(args, 'iteration') and args.iteration
                          else 'auto (highest)'),
            'num_gaussians': num_gaussians,
            'scale_statistics': scale_stats,
        },
        'generation_parameters': {
            'num_iterations': args.num_iterations,
            'num_sources_per_iteration': args.num_sources,
            'num_train_points_per_iteration': args.num_train_points,
            'rings': args.rings,
            'seed': args.seed,
        },
        'neighborhood': {
            'method': 'Mahalanobis' if args.use_mahalanobis else 'Euclidean',
            'n_neighbors_ring1': args.n_neighbors,
            'adaptive_target_ring': getattr(args, 'adaptive_target_ring', None),
            'adaptive_target_neighbors': getattr(args, 'adaptive_target_neighbors', None),
            'adaptive_k_boost': getattr(args, 'adaptive_k_boost', 20),
            'adaptive_max_mean_cut': getattr(args, 'adaptive_max_mean_cut', 5.0),
            'adaptive_max_steps': getattr(args, 'adaptive_max_steps', 5),
        },
        'features': {
            'attributes': args.attributes,
            'use_r1_min_val': args.use_r1_min_val,
            'nn_mean': getattr(args, 'nn_mean', 1.0),
            'mask_constant': args.mask_constant,
            'normalize_per_patch': getattr(args, 'normalize_per_patch', False),
        },
        'fps': {
            'fps_target': getattr(args, 'fps_target', 0),
            'fps_attributes': getattr(args, 'fps_attributes', ['xyz']),
        },
        'output_files': examples_info,
    }

    metadata_path = output_dir / 'generation_metadata.json'
    with open(metadata_path, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"\nMetadata saved to: {metadata_path}")

    readme_path = output_dir / 'README.txt'
    with open(readme_path, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("TOSCA GAUSSIAN TRAINING EXAMPLES METADATA\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Generated: {metadata['creation_info']['timestamp']}\n")
        f.write(f"Script:    {metadata['creation_info']['script']}\n\n")
        f.write("SURFACE INFORMATION:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Name: {metadata['surface']['name']}\n")
        f.write(f"  Type: {metadata['surface']['type']}\n")
        f.write(f"  Texture: {metadata['surface']['texture']}\n\n")
        f.write("GAUSSIAN DATA:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Source: {metadata['gaussian_data']['source_folder']}\n")
        f.write(f"  Iteration: {metadata['gaussian_data']['iteration']}\n")
        f.write(f"  Number of Gaussians: "
                f"{metadata['gaussian_data']['num_gaussians']:,}\n")
        f.write(f"  Mean scale: {scale_stats['mean']:.6f}\n")
        f.write(f"  Scale range: "
                f"[{scale_stats['min']:.6f}, {scale_stats['max']:.6f}]\n\n")
        f.write("GENERATION PARAMETERS:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Iterations: {args.num_iterations}\n")
        f.write(f"  Sources per iteration: {args.num_sources}\n")
        f.write(f"  Train points per iteration: {args.num_train_points}\n")
        f.write(f"  Rings: {args.rings}\n")
        f.write(f"  Random seed: {args.seed}\n\n")
        f.write("NEIGHBORHOOD COMPUTATION:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Method: "
                f"{'Mahalanobis' if args.use_mahalanobis else 'Euclidean'}\n")
        f.write(f"  Ring-1 neighbors: {args.n_neighbors}\n\n")
        f.write("FEATURES:\n")
        f.write("-" * 40 + "\n")
        f.write(f"  Attributes: {args.attributes}\n")
        f.write(f"  Use R1 min val: {args.use_r1_min_val}\n")
        f.write(f"  NN mean: {getattr(args, 'nn_mean', 1.0)}\n\n")
        fps_target = getattr(args, 'fps_target', 0)
        if fps_target and fps_target > 0:
            f.write("FPS DOWNSAMPLING:\n")
            f.write("-" * 40 + "\n")
            f.write(f"  Target points: {fps_target}\n")
            f.write(f"  FPS attributes: "
                    f"{getattr(args, 'fps_attributes', ['xyz'])}\n\n")
        f.write("OUTPUT FILES:\n")
        f.write("-" * 40 + "\n")
        for ring_key, info in examples_info.items():
            f.write(f"  {ring_key}:\n")
            f.write(f"    File:     {info['filename']}\n")
            f.write(f"    Examples: {info['num_examples']:,}\n")
            f.write(f"    Shape:    {info['shape']}\n")
            f.write(f"    Size:     {info['size_mb']:.2f} MB\n")
            ofs = info.get('outlier_filtering', {})
            if ofs and ofs.get('total_patches', 0) > 0:
                pct = ofs.get('outlier_patch_fraction', 0) * 100
                f.write(f"    Outlier filtering:\n")
                f.write(f"      Patches with outliers: "
                        f"{ofs['patches_with_outliers']:,} / {ofs['total_patches']:,}"
                        f" ({pct:.1f}%)\n")
                f.write(f"      Neighbors removed:     {ofs['total_neighbors_removed']:,}\n")
            f.write("\n")
    print(f"README saved to: {readme_path}")


# ===========================================================================
# process_single_gaussian_output
# ===========================================================================

def process_single_gaussian_output(
    gaussian_output: Path,
    args: argparse.Namespace,
    geodesic_data_path: Optional[str] = None,
    iteration: Optional[int] = None,
) -> Tuple:
    """Load data from a single Gaussian output and compute neighborhoods.

    Returns all the data needed for generating training examples.

    Args:
        gaussian_output: Path to Gaussian splatting output folder.
        args:            Parsed CLI arguments.
        geodesic_data_path: Optional explicit geodesic data path.
        iteration:       Specific iteration to load.

    Returns:
        Tuple of (geodesic_data, positions, scales, rotations, opacities,
                  normals, sh_features, ring_nbrs_dict, ring1_nbrs,
                  normalization_factor, per_point_dist,
                  shape, texture, scale_stats, sdfs, bad_gaussian_indices)
    """
    # Load Gaussian data (CPU mode – no CUDA required)
    print(f"\nLoading Gaussian data from: {gaussian_output}")
    load_sh = "sh" in args.attributes
    gaussian_data = load_gaussian_data_cpu(
        gaussian_output, iteration, load_sh_features=load_sh
    )

    positions  = gaussian_data.get_xyz()
    scales     = gaussian_data.get_scaling()
    rotations  = gaussian_data.get_rotation()
    opacities  = gaussian_data.get_opacity()

    # Infer shape name from path, then fall back to args.shape
    shape = extract_tosca_shape_from_path(gaussian_output)
    if shape is None:
        shape = getattr(args, 'shape', None)
    if shape is None:
        raise ValueError(
            f"Cannot infer TOSCA shape from path: {gaussian_output}. "
            f"Please specify --shape explicitly."
        )

    # Infer texture from path segment ending in '_texture'
    texture = None
    for part in Path(gaussian_output).parts:
        if part.endswith("_texture"):
            texture = part
            break

    print(f"  Shape:    {shape}")
    print(f"  Texture:  {texture or 'Not specified'}")
    print(f"  Gaussians: {len(positions)}")

    # Optional: normals
    normals = None
    if "normals" in args.attributes:
        print("  Computing normals...")
        normals = compute_gaussian_normals(scales, rotations)

    # Optional: SH features
    sh_features = None
    if "sh" in args.attributes:
        sh_features = gaussian_data.get_features()
        if sh_features is not None:
            sh_features = sh_features.reshape(sh_features.shape[0], -1)

    # Optional: SDF
    sdfs = None
    if "sdf" in args.attributes:
        print("  Loading SDF values...")
        _sdf_filename = getattr(args, 'sdf_ply_filename', 'centers_sdf.ply') or 'centers_sdf.ply'
        sdfs = load_sdf_values(gaussian_output, iteration, filename=_sdf_filename)
        if len(sdfs) != len(positions):
            raise ValueError(
                f"SDF count ({len(sdfs)}) does not match Gaussian count "
                f"({len(positions)}) for {gaussian_output}"
            )

    # Load geodesic distances
    geodesic_path = resolve_geodesic_data_path(gaussian_output, geodesic_data_path)
    geodesic_data = load_geodesic_distances(geodesic_path)

    # Load bad-Gaussian mask (triangle-inequality violators from compute_bad_mask.py)
    bad_mask_arg = getattr(args, 'bad_mask_path', 'auto')
    bad_gaussian_indices: Optional[np.ndarray] = None
    if bad_mask_arg and bad_mask_arg.lower() != 'none':
        if bad_mask_arg.lower() == 'auto':
            _bad_mask_path = Path(geodesic_path).parent / "gt_geodesic_bad_mask.npz"
        else:
            _bad_mask_path = Path(bad_mask_arg)
        if _bad_mask_path.exists():
            _bm = np.load(str(_bad_mask_path))
            bad_gaussian_indices = _bm["bad_gaussian_indices"].astype(np.int64)
            print(f"  Bad-Gaussian mask: {len(bad_gaussian_indices)} Gaussians flagged "
                  f"(thresh={float(_bm['violation_threshold']):.2f})")
        elif bad_mask_arg.lower() != 'auto':
            raise FileNotFoundError(f"Bad-Gaussian mask not found: {_bad_mask_path}")

    # Filter non-main-component Gaussians (e.g. gorilla teeth) that have all-inf
    # geodesic distances. Sources are on the main component, so non-main-component
    # Gaussians always receive inf and would produce invalid training examples.
    _geo_dists = geodesic_data['geodesic_distances']  # shape (S, G)
    _keep = ~np.all(np.isinf(_geo_dists), axis=0)    # True → keep, shape (G,)
    _n_drop = int((~_keep).sum())
    if _n_drop > 0:
        print(f"  [component filter] removing {_n_drop} Gaussians with all-inf "
              f"geodesic distances (non-main mesh component)")
        _ki = np.where(_keep)[0]
        positions  = positions[_ki]
        scales     = scales[_ki]
        rotations  = rotations[_ki]
        opacities  = opacities[_ki]
        if normals     is not None: normals     = normals[_ki]
        if sh_features is not None: sh_features = sh_features[_ki]
        if sdfs        is not None: sdfs        = sdfs[_ki]
        if bad_gaussian_indices is not None and len(bad_gaussian_indices) > 0:
            _ki_map = {int(old): new for new, old in enumerate(_ki)}
            bad_gaussian_indices = np.array(
                [_ki_map[b] for b in bad_gaussian_indices if b in _ki_map],
                dtype=np.int64,
            )
        geodesic_data = {
            'gaussian_positions':      geodesic_data['gaussian_positions'][_ki],
            'source_indices':          geodesic_data.get('source_indices'),
            'source_positions':        geodesic_data.get('source_positions'),
            'geodesic_distances':      _geo_dists[:, _ki],
            'source_gaussian_indices': geodesic_data.get('source_gaussian_indices'),
        }

    # ── Optional FPS downsampling ───────────────────────────────────
    fps_target = getattr(args, 'fps_target', 0) or 0
    fps_downsample_pct = getattr(args, 'fps_downsample_pct', None)
    if fps_downsample_pct is not None:
        if not (0 < fps_downsample_pct <= 100):
            raise ValueError(
                f"fps_downsample_pct must be in (0, 100], got {fps_downsample_pct}"
            )
        fps_target = max(1, int(np.ceil(len(positions) * fps_downsample_pct / 100.0)))
    if fps_target > 0 and fps_target < len(positions):
        fps_attrs = getattr(args, 'fps_attributes', ['xyz'])
        # Protect source Gaussian indices so they are never dropped by FPS
        src_gauss_idx = geodesic_data.get('source_gaussian_indices')
        protected = src_gauss_idx if src_gauss_idx is not None else None
        n_protected = len(protected) if protected is not None else 0
        print(f"\nFPS downsampling: {len(positions)} -> {fps_target} "
              f"(attrs={fps_attrs}, {n_protected} source points protected)")
        fps_idx = fps_gs(
            positions, fps_target, attributes=fps_attrs,
            scales=scales, rotations=rotations, opacities=opacities,
            sh_features=sh_features, normals=normals,
            protected_indices=protected,
            device='cuda',
        )
        # Remap geodesic data to the FPS subset (all sources guaranteed present)
        old_to_new = {int(old): new for new, old in enumerate(fps_idx)}
        geo_dists = geodesic_data['geodesic_distances'][:, fps_idx]
        if src_gauss_idx is not None:
            new_src_gauss = np.array(
                [old_to_new[int(s)] for s in src_gauss_idx]
            )
        else:
            new_src_gauss = None
        geodesic_data = {
            'gaussian_positions': positions[fps_idx],
            'source_indices': geodesic_data.get('source_indices'),
            'source_positions': geodesic_data.get('source_positions'),
            'geodesic_distances': geo_dists,
            'source_gaussian_indices': new_src_gauss,
        }
        # Slice arrays
        positions  = positions[fps_idx]
        scales     = scales[fps_idx]
        rotations  = rotations[fps_idx]
        opacities  = opacities[fps_idx]
        if normals is not None:
            normals = normals[fps_idx]
        if sh_features is not None:
            sh_features = sh_features[fps_idx]
        if sdfs is not None:
            sdfs = sdfs[fps_idx]
        if bad_gaussian_indices is not None and len(bad_gaussian_indices) > 0:
            fps_set = set(int(x) for x in fps_idx)
            bad_gaussian_indices = np.array(
                [old_to_new[b] for b in bad_gaussian_indices if b in fps_set],
                dtype=np.int64,
            )
        print(f"  After FPS: {len(positions)} Gaussians, "
              f"{len(geo_dists)} GT sources (all kept)")
        # Save original Gaussian source indices for traceability
        fps_save_path = Path(gaussian_output) / "fps_gaussian_source_indices.npz"
        np.savez(str(fps_save_path), fps_gaussian_source_indices=fps_idx)
        print(f"  FPS source indices saved to: {fps_save_path}")
    elif fps_target > 0:
        print(f"  FPS target {fps_target} >= cloud size "
              f"{len(positions)}, skipping")

    scale_stats = {
        'mean': float(scales.mean()),
        'min':  float(scales.min()),
        'max':  float(scales.max()),
        'std':  float(scales.std()),
    }

    # Compute KNN neighborhoods
    print("\nComputing neighborhood rings...")
    print(f"  Method: {'Mahalanobis' if args.use_mahalanobis else 'Euclidean'}")
    if getattr(args, 'use_recursive_knn', False):
        print(f"  Recursive KNN: KNN_{{i,k}} (Eq 15), recursive_k={getattr(args, 'recursive_k', 6)}, "
              f"rings={getattr(args, 'rings', [2, 3])} (recursive_levels={getattr(args, 'recursive_levels', 3)})")
    elif getattr(args, 'adaptive_target_ring', None) is not None:
        print(f"  Adaptive kNN: target ring-{args.adaptive_target_ring} ≥ {args.adaptive_target_neighbors}, k_boost={args.adaptive_k_boost}")
    ring1_nbrs, ring2_nbrs, ring3_nbrs, ring4_nbrs, \
    mean_dist, per_point_dist = get_all_points_nbrs_all_rings(
        positions,
        use_mahalanobis=args.use_mahalanobis,
        gaussian_scales=scales   if args.use_mahalanobis else None,
        gaussian_rotations=rotations if args.use_mahalanobis else None,
        n_neighbors_ring1=args.n_neighbors,
        adaptive_target_ring=getattr(args, 'adaptive_target_ring', None),
        adaptive_target_neighbors=getattr(args, 'adaptive_target_neighbors', None),
        adaptive_k_boost=getattr(args, 'adaptive_k_boost', 20),
        adaptive_max_mean_cut=getattr(args, 'adaptive_max_mean_cut', 5.0),
        adaptive_max_steps=getattr(args, 'adaptive_max_steps', 5),
        symmetrize=getattr(args, 'symmetrize_neighbors', False),
        candidate_factor=getattr(args, 'mahalanobis_candidate_factor', 8),
        use_recursive_knn=getattr(args, 'use_recursive_knn', False),
        recursive_k=getattr(args, 'recursive_k', 6),
        recursive_levels=getattr(args, 'recursive_levels', 3),
    )
    ring_nbrs_dict = {
        1: ring1_nbrs, 2: ring2_nbrs,
        3: ring3_nbrs, 4: ring4_nbrs,
    }

    return (geodesic_data, positions, scales, rotations, opacities, normals,
            sh_features, ring_nbrs_dict, ring1_nbrs, mean_dist, per_point_dist,
            shape, texture, scale_stats, sdfs, bad_gaussian_indices)


# ===========================================================================
# MESH input path (input_type == "mesh")
# ===========================================================================

def resolve_mesh_level_dirs(entry, mesh_root) -> List[Path]:
    """Resolve a mesh dataset entry to concrete ``level_<N>_v<count>`` dirs.

    ``entry`` may be a ``.txt`` list (lines ``<shape>/level_<N>``), a single
    ``<shape>/level_<N>`` token, or an absolute level dir. ``level_<N>`` without
    the ``_v<count>`` suffix is resolved by globbing ``level_<N>_v*``.
    """
    mesh_root = Path(mesh_root)
    raw: List[str] = []
    p = Path(str(entry))
    if p.suffix == ".txt" and p.exists():
        for line in p.read_text().splitlines():
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            raw.append(s.split()[0])
    else:
        raw.append(str(entry))

    dirs: List[Path] = []
    for r in raw:
        rp = Path(r)
        if rp.is_absolute() and rp.is_dir():
            dirs.append(rp)
            continue
        cand = mesh_root / r
        if cand.is_dir():
            dirs.append(cand)
            continue
        # resolve "<shape>/level_<N>" -> "<shape>/level_<N>_v*"
        parent, name = cand.parent, cand.name
        matches = sorted(parent.glob(name + "_v*")) if parent.is_dir() else []
        if matches:
            dirs.append(matches[0])
        else:
            print(f"  [warn] mesh level dir not found for entry: {r!r} (root={mesh_root})")
    return dirs


def process_single_mesh_level(level_dir: Path, args: argparse.Namespace) -> Tuple:
    """Load one mesh level and build the same tuple as
    :func:`process_single_gaussian_output`, but using MESH-TOPOLOGY rings and
    xyz(+optional normals) only — no Gaussian attributes, no KNN.
    """
    level_dir = Path(level_dir)
    m = trimesh.load(str(level_dir / "mesh.ply"), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    positions = np.asarray(m.vertices, dtype=np.float64)
    faces = np.asarray(m.faces, dtype=np.int64)
    V = len(positions)

    shape = level_dir.parent.name            # <shape>/level_<N>_v<count>
    texture = "mesh"
    print(f"\nLoading mesh level: {level_dir}")
    print(f"  Shape: {shape}  vertices: {V:,}  faces: {len(faces):,}")

    # Reject Gaussian-only attributes in mesh mode.
    bad_attrs = [a for a in args.attributes
                 if a in ("scale", "opacity", "rotation", "sh", "sdf")]
    if bad_attrs:
        raise ValueError(
            f"input_type=mesh supports only xyz / normals / euclidean_distances / "
            f"geodesic_center; got Gaussian-only attributes {bad_attrs}.")

    normals = None
    if "normals" in args.attributes:
        npz = np.load(level_dir / "normals.npz")
        normals = npz["normals"].astype(np.float64)
        if len(normals) != V:
            raise ValueError(f"normals count {len(normals)} != vertices {V} in {level_dir}")

    gz = np.load(level_dir / "gt_geodesic.npz")
    dvert = gz["dvert"].astype(np.float64)                 # (S, V)
    src_loc = gz["source_vertex_indices"].astype(np.int64)  # (S,) local to this level
    src_pos = (gz["source_positions"].astype(np.float64)
               if "source_positions" in gz.files else positions[src_loc])
    if dvert.shape[1] != V:
        raise ValueError(
            f"geodesic dvert has {dvert.shape[1]} cols but mesh has {V} vertices "
            f"in {level_dir} — mesh/geodesic mismatch.")
    geodesic_data = {
        "geodesic_distances": dvert,
        "source_gaussian_indices": src_loc,
        "source_indices": src_loc,
        "source_positions": src_pos,
        "gaussian_positions": positions,
    }
    # Opt-in 'fmm' attribute (correction formulation u = u_FMM + h*u_C,
    # plan_haber_h_embedding_correction_2026-12-01): one global FMM solve per stored
    # source, cached as <level_dir>/fmm_dvert.npz.
    if "fmm" in args.attributes:
        from DataSets.utils.fmm_utils import load_or_compute_fmm_dvert
        geodesic_data["fmm_distances"] = load_or_compute_fmm_dvert(
            level_dir, positions, faces, src_loc)

    # Opt-in 'src_euclid' attribute (additive factorization u = |x - x0| + u1,
    # plan_experiment_run_E1_E3_2026-12-17): Euclidean distance from every vertex
    # to each stored source (one row per source).
    if "src_euclid" in args.attributes:
        _sp = np.asarray(positions, dtype=np.float64)
        geodesic_data["src_euclid_distances"] = np.linalg.norm(
            _sp[None, :, :] - _sp[np.asarray(src_loc)][:, None, :], axis=2)

    # Stage-1 normalization scale = mean incident-edge length per vertex.
    from GenerateData.utils.data_generation_utils import mean_edge_length_per_vertex
    per_point_dist = mean_edge_length_per_vertex(positions, faces)
    normalization_factor = float(per_point_dist.mean())

    # Mesh-topology rings: ring-1 = 1-ring, ring-k = k-hop BFS.
    # ring1_nbrs (pure topology) is always built — it drives r1_min / inverse-ring1.
    ring1_nbrs = mesh_topology_ring1(faces, V)
    ring_nbrs_dict: Dict[int, Dict] = {1: ring1_nbrs}
    use_geo = bool(getattr(args, "use_geodesic_neighbors", False))
    geo_center_dict: Optional[Dict[int, Dict]] = {} if use_geo else None
    if use_geo:
        if "geodesic_center" not in args.attributes:
            raise ValueError(
                "use_geodesic_neighbors=True requires 'geodesic_center' in attributes "
                f"(got {args.attributes}).")
        from GenerateData.utils.data_generation_utils import compute_mesh_geodesic_neighbors
        margin = int(getattr(args, "geodesic_margin", 2))
        nthreads = int(getattr(args, "geodesic_n_threads", -1))
        gmethod = str(getattr(args, "geodesic_method", "fmm"))
        print(f"  Building GEODESIC mesh rings (local_geodesic method={gmethod}, margin={margin})...")
        for r in sorted(set(args.rings)):
            rn, gc = compute_mesh_geodesic_neighbors(
                positions, faces, V, ring=r, margin=margin, n_threads=nthreads,
                method=gmethod)
            ring_nbrs_dict[r] = rn
            geo_center_dict[r] = gc
    else:
        print("  Building mesh-topology rings (ring-1 = 1-ring neighbors)...")
        for r in sorted(set(args.rings)):
            if r == 1:
                continue
            ring_nbrs_dict[r] = {i: get_neighborhood_by_ring(i, r, ring1_nbrs)
                                 for i in range(V)}

    scale_stats = {"mean": 0.0, "min": 0.0, "max": 0.0, "std": 0.0}
    return (geodesic_data, positions, None, None, None, normals,
            None, ring_nbrs_dict, ring1_nbrs, normalization_factor, per_point_dist,
            shape, texture, scale_stats, None, None, geo_center_dict)


# ===========================================================================
# Worker for parallel multi-output processing
# ===========================================================================

def _process_output_worker(worker_args):
    """Multiprocessing worker: process one Gaussian output end-to-end."""
    (gout_path_str, args, geodesic_data_path, iteration,
     rings, gout_idx, total_outputs) = worker_args

    gout_path = Path(gout_path_str)
    print(f"\n--- [Worker {gout_idx+1}/{total_outputs}] {gout_path} ---")

    (geodesic_data, positions, scales, rotations, opacities, normals,
     sh_features, ring_nbrs_dict, ring1_nbrs, normalization_factor,
     per_point_dist, shape, texture, scale_stats, sdfs, bad_gaussian_indices) = \
        process_single_gaussian_output(
            gout_path, args, geodesic_data_path, iteration
        )

    gdata = GaussianData(
        positions=positions, scales=scales, rotations=rotations,
        opacities=opacities, normals=normals, sh_features=sh_features,
        per_point_nn_distances=per_point_dist,
        sdfs=sdfs,
    )
    examples_per_ring = {}
    outlier_stats_per_ring = {}
    for ring in rings:
        print(f"\n  Ring {ring} (output {gout_idx+1}/{total_outputs}):")
        ring_stats: Dict = {}
        pcfg = PatchConfig(
            ring=ring, normalization_factor=normalization_factor,
            nn_mean=args.nn_mean, attributes=args.attributes,
            use_mahalanobis=args.use_mahalanobis, use_r1_min_val=args.use_r1_min_val,
            mask_attributes=args.mask_attributes, mask_constant=args.mask_constant,
            # Task 3: patch_max_neighbors (opt-in) is the SAVED/absolute cap; it takes
            # precedence over ring_size_mapping for the on-disk width (the load-time
            # geo-cap then reduces to model_ring_size_mapping). Absent ⇒ unchanged.
            ring_size_mapping=(getattr(args, 'patch_max_neighbors', None)
                               or getattr(args, 'ring_size_mapping', None)),
            normalize_per_patch=args.normalize_per_patch,
            disable_outlier_filtering=getattr(args, 'disable_outlier_filtering', False),
            uniform_wavefront_sampling=getattr(args, 'uniform_wavefront_sampling', False),
            add_reverse_ring1_neighbors=getattr(args, 'add_reverse_ring1_neighbors', False),
            truncate_ring_priority=getattr(args, 'truncate_ring_priority', False),
        )
        examples = generate_training_examples(
            geodesic_data, ring_nbrs_dict, ring1_nbrs,
            args.num_iterations, args.num_sources, args.num_train_points,
            gaussian_data=gdata, patch_config=pcfg,
            seed=args.seed + ring + gout_idx * 1000,
            num_workers=1,  # sequential – avoid nested pools
            _stats_out=ring_stats,
            bad_gaussian_indices=bad_gaussian_indices,
        )
        examples_per_ring[ring] = examples
        outlier_stats_per_ring[ring] = ring_stats
        print(f"    Generated {len(examples)} examples")

    print(f"\n--- [Worker {gout_idx+1}/{total_outputs}] Done: {shape} ---")

    return {
        'gout_idx':      gout_idx,
        'shape':         shape,
        'texture':       texture,
        'num_positions': len(positions),
        'scale_stats':   scale_stats,
        'examples_per_ring': examples_per_ring,
        'outlier_stats_per_ring': outlier_stats_per_ring,
    }


# ===========================================================================
# process_single_source
# ===========================================================================

def process_single_source(
    source: Dict,
    args: argparse.Namespace,
    config: Optional[Dict] = None,
) -> Dict:
    """Process one data source and produce training patches.

    Args:
        source: Source dict (gaussian_output, output_dir, …).
        args:   Parsed command-line / config args.
        config: Full config dict (optional).

    Returns:
        Result summary dictionary.
    """
    print("\n" + "=" * 80)
    print(f"Processing source: {source['name']}")
    print("=" * 80)

    gaussian_output_raw = source['gaussian_output']
    output_dir          = Path(source['output_dir'])
    iteration           = source.get('iteration') or args.iteration
    geodesic_data_path  = source.get('geodesic_data')

    output_dir.mkdir(parents=True, exist_ok=True)

    input_type = getattr(args, 'input_type', 'point_cloud')
    if input_type == 'mesh':
        mesh_root = getattr(args, 'mesh_root', 'TrainData/TOSCA/mesh_multilevel')
        gaussian_output_paths = resolve_mesh_level_dirs(gaussian_output_raw, mesh_root)
        if not gaussian_output_paths:
            raise ValueError(
                f"No mesh level dirs resolved from {gaussian_output_raw} "
                f"(mesh_root={mesh_root}). Run create_mesh_levels + "
                f"compute_mesh_geodesic first.")
        # mesh patch generation is light → run sequentially (skip parallel worker)
        args.num_output_workers = 1
    else:
        gaussian_output_paths = resolve_gaussian_outputs(gaussian_output_raw)
    is_multi_output = len(gaussian_output_paths) > 1

    if is_multi_output:
        print(f"\nMulti-output mode: {len(gaussian_output_paths)} Gaussian outputs")
        for i, p in enumerate(gaussian_output_paths):
            print(f"  [{i+1}] {p}")

    all_examples_per_ring = {ring: [] for ring in args.rings}
    all_outlier_stats_per_ring: Dict = {ring: [] for ring in args.rings}
    all_shapes:   List[Optional[str]] = []
    all_textures: List[Optional[str]] = []
    total_gaussians = 0
    combined_scale_stats: Dict[str, List[float]] = {
        'mean': [], 'min': [], 'max': [], 'std': [],
    }

    num_output_workers = max(1, min(
        getattr(args, 'num_output_workers', 1) or 1,
        len(gaussian_output_paths),
    ))

    if num_output_workers > 1 and len(gaussian_output_paths) > 1:
        # ---- parallel -------------------------------------------------------
        print(f"\nParallel processing: {num_output_workers} workers, "
              f"{len(gaussian_output_paths)} outputs")
        worker_args = [
            (str(p), args, geodesic_data_path, iteration,
             args.rings, idx, len(gaussian_output_paths))
            for idx, p in enumerate(gaussian_output_paths)
        ]
        with multiprocessing.Pool(num_output_workers) as pool:
            for result in pool.imap_unordered(
                _process_output_worker, worker_args
            ):
                idx = result['gout_idx']
                all_shapes.append(result['shape'])
                all_textures.append(result['texture'])
                total_gaussians += result['num_positions']
                for k in combined_scale_stats:
                    combined_scale_stats[k].append(result['scale_stats'][k])
                for ring in args.rings:
                    all_examples_per_ring[ring].append(
                        result['examples_per_ring'][ring]
                    )
                    all_outlier_stats_per_ring[ring].append(
                        result.get('outlier_stats_per_ring', {}).get(ring, {})
                    )
                print(f"  Completed [{idx+1}/{len(gaussian_output_paths)}]")
    else:
        # ---- sequential -----------------------------------------------------
        for gout_idx, gout_path_str in enumerate(gaussian_output_paths):
            gout_path = Path(gout_path_str)
            if is_multi_output:
                print(f"\n--- Output [{gout_idx+1}/"
                      f"{len(gaussian_output_paths)}]: {gout_path} ---")

            if input_type == 'mesh':
                (geodesic_data, positions, scales, rotations, opacities, normals,
                 sh_features, ring_nbrs_dict, ring1_nbrs, normalization_factor,
                 per_point_dist, shape, texture, scale_stats, sdfs,
                 bad_gaussian_indices, geo_center_dict) = \
                    process_single_mesh_level(gout_path, args)
            else:
                (geodesic_data, positions, scales, rotations, opacities, normals,
                 sh_features, ring_nbrs_dict, ring1_nbrs, normalization_factor,
                 per_point_dist, shape, texture, scale_stats, sdfs,
                 bad_gaussian_indices) = \
                    process_single_gaussian_output(
                        gout_path, args, geodesic_data_path, iteration
                    )
                geo_center_dict = None

            all_shapes.append(shape)
            all_textures.append(texture)
            total_gaussians += len(positions)
            for k in combined_scale_stats:
                combined_scale_stats[k].append(scale_stats[k])

            gdata = GaussianData(
                positions=positions, scales=scales, rotations=rotations,
                opacities=opacities, normals=normals, sh_features=sh_features,
                per_point_nn_distances=per_point_dist,
                sdfs=sdfs,
            )
            for ring in args.rings:
                print(f"\n  Ring {ring}:")
                ring_stats: Dict = {}
                pcfg = PatchConfig(
                    ring=ring, normalization_factor=normalization_factor,
                    nn_mean=args.nn_mean, attributes=args.attributes,
                    use_mahalanobis=args.use_mahalanobis, use_r1_min_val=args.use_r1_min_val,
                    mask_attributes=args.mask_attributes, mask_constant=args.mask_constant,
                    # Task 3: patch_max_neighbors (opt-in) is the SAVED/absolute cap; it takes
            # precedence over ring_size_mapping for the on-disk width (the load-time
            # geo-cap then reduces to model_ring_size_mapping). Absent ⇒ unchanged.
            ring_size_mapping=(getattr(args, 'patch_max_neighbors', None)
                               or getattr(args, 'ring_size_mapping', None)),
                    normalize_per_patch=args.normalize_per_patch,
                    disable_outlier_filtering=getattr(args, 'disable_outlier_filtering', False),
                    uniform_wavefront_sampling=getattr(args, 'uniform_wavefront_sampling', False),
                    add_reverse_ring1_neighbors=getattr(args, 'add_reverse_ring1_neighbors', False),
                    truncate_ring_priority=getattr(args, 'truncate_ring_priority', False),
                    use_geodesic_neighbors=getattr(args, 'use_geodesic_neighbors', False),
                )
                examples = generate_training_examples(
                    geodesic_data, ring_nbrs_dict, ring1_nbrs,
                    args.num_iterations, args.num_sources, args.num_train_points,
                    gaussian_data=gdata, patch_config=pcfg,
                    seed=args.seed + ring + gout_idx * 1000,
                    _stats_out=ring_stats,
                    bad_gaussian_indices=bad_gaussian_indices,
                    geo_center_dict=geo_center_dict,
                )
                all_examples_per_ring[ring].append(examples)
                all_outlier_stats_per_ring[ring].append(ring_stats)
                print(f"    Generated {len(examples)} examples")

    # Aggregate scale statistics
    final_scale_stats = {
        'mean': float(np.mean(combined_scale_stats['mean'])),
        'min':  float(np.min(combined_scale_stats['min'])),
        'max':  float(np.max(combined_scale_stats['max'])),
        'std':  float(np.mean(combined_scale_stats['std'])),
    }

    # Save combined examples for each ring
    examples_info: Dict = {}
    for ring in args.rings:
        print(f"\n--- Ring {ring} (combined) ---")
        combined = np.vstack(all_examples_per_ring[ring])
        # Opt-in on-disk dtype ('dtype' config key). Absent ⇒ save as generated
        # (float64, the historical behavior).
        save_dtype = getattr(args, 'dtype', None)
        if save_dtype is not None and combined.dtype != np.dtype(save_dtype):
            combined = combined.astype(save_dtype, copy=False)
        out_name = f"gaussian_examples_ring{ring}_n{len(combined)}.npy"
        out_path = output_dir / out_name
        np.save(out_path, combined)
        if is_multi_output:
            per_counts = [len(ex) for ex in all_examples_per_ring[ring]]
            print(f"  Combined {len(combined)} examples "
                  f"from {len(gaussian_output_paths)} outputs "
                  f"(per-output: {per_counts})")
        else:
            print(f"  Saved {len(combined)} examples")
        print(f"  Saved to: {out_path}")
        ring_outlier_stats = all_outlier_stats_per_ring.get(ring, [])
        agg_outlier: Dict = {
            'patches_with_outliers': sum(s.get('patches_with_outliers', 0) for s in ring_outlier_stats),
            'total_neighbors_removed': sum(s.get('total_neighbors_removed', 0) for s in ring_outlier_stats),
            'total_patches': sum(s.get('total_patches', 0) for s in ring_outlier_stats),
        }
        if agg_outlier['total_patches'] > 0:
            agg_outlier['outlier_patch_fraction'] = round(
                agg_outlier['patches_with_outliers'] / agg_outlier['total_patches'], 4
            )
        examples_info[f"ring_{ring}"] = {
            'filename':     out_name,
            'num_examples': len(combined),
            'shape':        str(combined.shape),
            'size_mb':      combined.nbytes / 1e6,
            'attributes':   args.attributes,
            'outlier_filtering': agg_outlier,
        }
        if is_multi_output:
            examples_info[f"ring_{ring}"]['per_output_counts'] = [
                len(ex) for ex in all_examples_per_ring[ring]
            ]

    # Determine final shape/texture labels for metadata
    unique_shapes = list(filter(None, set(all_shapes)))
    if is_multi_output:
        final_shape   = f"TOSCA Combined ({', '.join(unique_shapes)})"
        final_texture = ', '.join(filter(None, set(all_textures))) or None
    else:
        final_shape   = all_shapes[0] if all_shapes else None
        final_texture = all_textures[0] if all_textures else None

    save_metadata(
        output_dir, args, total_gaussians, final_scale_stats, examples_info,
        final_shape, final_texture,
    )

    # Save source config YAML for dataset loading
    source_config = {
        'output_dir':       str(output_dir),
        'gaussian_output':  str(gaussian_output_raw),
        'gaussian_output_paths': ([str(p) for p in gaussian_output_paths]
                                  if is_multi_output else None),
        'geodesic_data':    (str(geodesic_data_path)
                             if geodesic_data_path else None),
        'attributes':       args.attributes,
        'rings':            args.rings,
        'use_mahalanobis':  args.use_mahalanobis,
        'use_r1_min_val':   args.use_r1_min_val,
        'ring_size_mapping': getattr(args, 'ring_size_mapping', None),
        'mask_constant':    args.mask_constant,
        'shape':            final_shape,
        'texture':          final_texture,
        'num_gaussian_outputs': len(gaussian_output_paths),
        'input_type':       getattr(args, 'input_type', 'point_cloud'),
        'mesh_root':        getattr(args, 'mesh_root', None),
        'use_geodesic_neighbors': bool(getattr(args, 'use_geodesic_neighbors', False)),
        'geodesic_margin':  int(getattr(args, 'geodesic_margin', 2)),
        'geodesic_method':  str(getattr(args, 'geodesic_method', 'fmm')),
        # Task 3: saved-vs-model neighbour caps (opt-in; None ⇒ single-cap behavior)
        'patch_max_neighbors':     getattr(args, 'patch_max_neighbors', None),
        'model_ring_size_mapping': getattr(args, 'model_ring_size_mapping', None),
        'cap_drop_policy':         getattr(args, 'cap_drop_policy', 'farthest'),
        # Pipeline float precision (opt-in; None ⇒ float32 loader default)
        'dtype':                   getattr(args, 'dtype', None),
        'proportional_power':      getattr(args, 'proportional_power', None),
        # geo-PE factor at Stage-2 normalization (load-time, D6; None ⇒ 1.0)
        'geo_center_norm_scale':   getattr(args, 'geo_center_norm_scale', None),
    }
    config_path = output_dir / 'config.yaml'
    with open(config_path, 'w') as f:
        yaml.dump(source_config, f, default_flow_style=False)
    print(f"\nSource config saved to: {config_path}")

    return {
        'name':                 source['name'],
        'output_dir':           str(output_dir),
        'num_gaussians':        total_gaussians,
        'num_gaussian_outputs': len(gaussian_output_paths),
        'examples_info':        examples_info,
        'shape':                final_shape,
        'texture':              final_texture,
    }


# ===========================================================================
# main
# ===========================================================================

def main() -> None:
    args = parse_args()

    # Load config
    config = None
    if args.config:
        config_path = Path(args.config)
        if not config_path.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        print(f"Loading config: {config_path}")
        config = load_config(config_path)
        args = merge_config_with_args(config, args)

    np.random.seed(args.seed)

    # Handle deprecated arguments
    if args.add_normals and "normals" not in args.attributes:
        print("Warning: --add_normals is deprecated. "
              "Use --attributes normals instead.")
        args.attributes.append("normals")
    if args.add_euclidean_distance and "euclidean_distances" not in args.attributes:
        print("Warning: --add_euclidean_distance is deprecated. "
              "Use --attributes euclidean_distances instead.")
        args.attributes.append("euclidean_distances")

    print("=" * 80)
    print("TOSCA Gaussian Training Patch Generation")
    print("=" * 80)
    print(f"Attributes: {', '.join(args.attributes)}")
    print(f"Rings:      {args.rings}")

    if config and is_multi_source_config(config):
        # ---- Multi-source mode ----------------------------------------------
        sources = get_data_sources(config)
        print(f"\nMulti-source mode: {len(sources)} sources")

        all_results = []
        for source in sources:
            result = process_single_source(source, args, config)
            all_results.append(result)

        base_output_dir = Path(
            config.get('output_dir', 'TrainData/datasets/gaussian_patches')
        )
        base_output_dir.mkdir(parents=True, exist_ok=True)

        summary = {
            'multi_source': True,
            'num_sources':  len(sources),
            'sources':      all_results,
            'shared_config': {
                'attributes':     args.attributes,
                'rings':          args.rings,
                'use_mahalanobis': args.use_mahalanobis,
                'use_r1_min_val': args.use_r1_min_val,
            },
        }
        summary_path = base_output_dir / 'multi_source_summary.json'
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"\n{'=' * 80}")
        print("Multi-source generation complete!")
        print(f"Summary: {summary_path}")
        print(f"{'=' * 80}")

    else:
        # ---- Single-source mode ---------------------------------------------
        if args.gaussian_output is None:
            raise ValueError(
                "--gaussian_output is required (via CLI or config file)"
            )
        if args.output_dir is None:
            raise ValueError(
                "--output_dir is required (via CLI or config file)"
            )

        source = {
            'name':            'default',
            'gaussian_output': args.gaussian_output,
            'output_dir':      args.output_dir,
            'geodesic_data':   args.geodesic_data,
            'iteration':       args.iteration,
        }
        process_single_source(source, args, config)

        print(f"\n{'=' * 80}")
        print("Training patch generation complete!")
        print(f"{'=' * 80}")


if __name__ == "__main__":
    main()

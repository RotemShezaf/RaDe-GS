#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Debug evaluation: run Fast Marching propagation on the FULL scene (no FPS)
and stop after the first N points are visited.  Compare predicted distances
against ground-truth geodesic distances.

This script is designed for debugging the propagation algorithm by inspecting
the first few thousand visited points in detail, without FPS downsampling
artifacts.

Usage (from project root, geo_splat env):
    python geodesic_propagation/run_eval_propagation.py --max_visited 2000
"""
import argparse
import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

# ── Project root on sys.path ────────────────────────────────────────
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)
_script_dir = str(Path(__file__).resolve().parent)
if _script_dir in sys.path:
    sys.path.remove(_script_dir)
os.chdir(PROJECT_ROOT)

from GenerateData.utils.load_utils import load_gaussian_data_cpu
from utils.misc import fps_gs
from geodesic_propagation.input_builder import GaussianInputBuilder
from geodesic_propagation.utils.model_handler import ModelHandler
from geodesic_propagation.fast_marching import FastMarchingPropagator
from geodesic_propagation.utils.output_path import build_eval_output_dir


# ═════════════════════════════════════════════════════════════════════
# Helpers
# ═════════════════════════════════════════════════════════════════════

def p(msg=""):
    print(msg, flush=True)


def banner(title: str):
    p(f"\n{'=' * 74}")
    p(f"  {title}")
    p("=" * 74)


def stat(label, arr, indent=4):
    prefix = " " * indent
    if isinstance(arr, torch.Tensor):
        arr = arr.detach().cpu().numpy()
    arr = np.asarray(arr).flatten()
    finite = arr[np.isfinite(arr)]
    if len(finite) == 0:
        p(f"{prefix}{label}: ALL non-finite ({len(arr)} elts)")
        return
    p(f"{prefix}{label}: "
      f"min={finite.min():.6f}  max={finite.max():.6f}  "
      f"mean={finite.mean():.6f}  median={np.median(finite):.6f}  "
      f"std={finite.std():.6f}  [{len(finite)}/{len(arr)}]")


# ═════════════════════════════════════════════════════════════════════
# CLI
# ═════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="Debug: run FM propagation on full scene, stop after N visited",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # ----- Paths -----
    parser.add_argument(
        "--model_path", type=str,
        default=None,
        help="Path to model checkpoint (.pth). If omitted, resolved from train_config.",
    )
    parser.add_argument(
        "--train_config", type=str,
        default="models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml",
        help="Path to the training config YAML",
    )
    parser.add_argument(
        "--dataset_config", type=str,
        default=None,
        help="Path to the dataset config YAML. If omitted, resolved from train_config.",
    )
    parser.add_argument(
        "--gaussian_dir", type=str,
        default="TrainData/Polynomial/SyntheticColmapData/blue_texture/Paraboloid/level_04/light_4/output",
        help="Path to the Gaussian splat output directory",
    )
    parser.add_argument(
        "--gt_subpath", type=str,
        default="geodesic_distance/gt_geodesic.npz",
        help="Relative path (inside gaussian_dir) to the GT geodesic .npz. "
             "For input_type=mesh this auto-switches to 'gt_geodesic.npz' "
             "unless explicitly overridden.",
    )
    parser.add_argument(
        "--input_type", type=str, default=None, choices=[None, "point_cloud", "mesh"],
        help="Scene input type. If omitted, read from the dataset config "
             "('point_cloud' default; 'mesh' for the mesh-vertex track).",
    )
    parser.add_argument(
        "--mesh_filename", type=str, default="mesh.ply",
        help="Mesh PLY filename inside gaussian_dir (input_type=mesh only).",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default="geodesic_propagation/eval_propagation_debug",
        help="Directory for CSV and plot output",
    )
    parser.add_argument(
        "--skip_existing", action="store_true",
        help="Skip this evaluation if a COMPLETE result already exists in the "
             "computed output_dir. Completion is keyed off the final result "
             "artifact (propagation_debug.npz, written last) — NOT the log file "
             "or the folder, so an interrupted run (no .npz) is re-run, not skipped.",
    )

    # ----- Neighborhood -----
    parser.add_argument("--ring", type=int, default=3, help="Ring level for neighborhoods")
    parser.add_argument("--n_neighbors", type=int, default=10, help="Ring-1 neighbor count (kNN k)")
    parser.add_argument("--use_mahalanobis", action="store_true", help="Use Mahalanobis distance for kNN")

    # ----- Propagation -----
    parser.add_argument("--max_visited", type=int, default=None,
                        help="Stop propagation after this many points are visited "
                             "(default: None = propagate all Gaussians)")
    parser.add_argument("--source_row", type=int, default=None,
                        help="Which GT source row to use (single-source mode). "
                             "If omitted, uses num_sources from dataset config.")
    parser.add_argument("--num_sources", type=int, default=None,
                        help="Override num_sources from dataset config")
    parser.add_argument("--batch_size", type=int, default=64,
                        help="Batch size for FM batch propagation")
    parser.add_argument("--refine_passes", type=int, default=0,
                        help="Number of post-FM iterative refinement passes (0 = disabled)")
    parser.add_argument("--refine_interval", type=int, default=0,
                        help="Run a refinement pass every N visited points during propagation "
                             "(0 = disabled, only post-FM refinement)")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda/cpu). Auto-detect if omitted.")
    parser.add_argument("--n_bins", type=int, default=15,
                        help="Number of bins for distance-based error analysis")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--fps_downsample_pct",
        type=float,
        default=None,
        help="Percentage of Gaussians to retain via FPS before evaluation (0-100). "
             "E.g. 90 keeps 90%% of Gaussians. "
             "Original Gaussian source indices are saved to output_dir/fps_gaussian_source_indices.npz.",
    )
    parser.add_argument(
        "--fps_target",
        type=int,
        default=None,
        help="Absolute target Gaussian count for FPS downsampling (mutually exclusive with --fps_downsample_pct). "
             "E.g. 10000 keeps the 10k FPS-selected Gaussians. "
             "Same output side-effects as --fps_downsample_pct.",
    )
    parser.add_argument("--gt_order", action="store_true",
                        help="(diagnostic) Pop wavefront in GT distance order instead of predicted order")
    parser.add_argument("--refine_ring1", action="store_true",
                        help="After Euclidean seeding of ring-1 source neighbors, run one model "
                             "refinement pass on them to replace Euclidean estimates with model "
                             "predictions (parametric: model may still underpredict with 1 neighbor)")
    parser.add_argument(
        "--seed_mode",
        choices=["all_visited", "1nn", "none"],
        default="none",
        help="How to seed ring-1 source neighbors: "
             "'all_visited' (legacy) marks all of them VISITED with Euclidean; "
             "'1nn' pre-visits only the closest one and puts the rest on the "
             "wavefront with Euclidean estimates (lets FM pop them in order); "
             "'none' (default) puts all of them on the wavefront with Euclidean estimates."
    )
    parser.add_argument(
        "--single_pop", action="store_true",
        help="Pop exactly one wavefront point per iteration (textbook FMM). "
             "Default uses pop_all_min which pops tied-minimum entries together."
    )
    parser.add_argument(
        "--no_floor", action="store_true",
        help="Paper-faithful FM (arXiv:2602.22275v1 Algorithm 1): accept the local "
             "solver's prediction as-is — no Euclidean-to-source floor, no global "
             "max-visited floor, no clamp to the min visited-neighbour distance. "
             "Works with any architecture (transformer or deep_solver). The eval "
             "output dir gets a '_nofloor' suffix so runs never clobber each other. "
             "See plans/plan_deep_accurate_solver_2026-09-18.md (D26).",
    )
    parser.add_argument(
        "--arith_dtype", type=str, default=None, choices=["float32", "float64"],
        help="Inference-only arithmetic override: 'float64' runs a float32-trained "
             "checkpoint with the SAME weights in float64 arithmetic (needs a "
             "dtype: float64 dataset config, otherwise the data path stays float32). "
             "Output dir gets a '_f64arith' suffix. Default: the checkpoint decides. "
             "See plans/plan_haber_h_embedding_correction_2026-12-01.md (E-1).",
    )
    parser.add_argument(
        "--out_suffix", type=str, default="",
        help="Extra suffix of the output dir, for protocol variants that have no "
             "suffix of their own (e.g. '--seed_mode all_visited --out_suffix _seeded').",
    )
    parser.add_argument(
        "--oracle_inputs", action="store_true",
        help="(diagnostic) ONE-STEP test: accept points in GT order and feed every "
             "prediction the EXACT distances of its visited neighbours; the saved "
             "'distances' are the single-update predictions (no accumulation). "
             "Output dir gets a '_onestep' suffix. Plan_haber_h_embedding_correction "
             "(2026-12-07).",
    )
    parser.add_argument(
        "--oracle_radius", type=float, default=None,
        help="(diagnostic) EXACT START: a normal propagation in which every point whose "
             "exact distance to the source is <= this radius enters the state with its "
             "exact value. Output dir gets an '_exact<radius>' suffix. "
             "plan_experiment_run_E1_E3 (2026-12-19).",
    )
    parser.add_argument(
        "--h_override", type=float, default=None,
        help="Control for h-embedding models: freeze the EMBEDDED mesh size at this "
             "value (e.g. the finest trained h) instead of the local edge length. "
             "Output dir gets a '_hfix' suffix. Plan_haber_h_embedding_correction (E-7).",
    )
    parser.add_argument(
        "--disable_inv_r1", action="store_true",
        help="(diagnostic) Force-disable the inverse-ring-1 injection at "
             "inference even if dataset config has add_reverse_ring1_neighbors=true."
    )
    parser.add_argument(
        "--sdf_filename", type=str, default=None,
        help="SDF PLY filename to load (e.g. centers_sdf_mode_a_k2_rec.ply). "
             "Auto-resolved from dataset config sdf_ply_filename if 'sdf' in attributes.",
    )

    # ----- Boost (model-predicted geodesic-from-center PE) -----
    parser.add_argument(
        "--boost", action="store_true",
        help="Replace the MMP geodesic-from-center table (neighbor sort + cull "
             "+ geodesic_center PE) with MODEL predictions: one mini FM "
             "propagation per vertex (center = source, stop when all its "
             "ring-R neighbors are visited), run lockstep so model forwards "
             "form large GPU batches. MMP is still computed first (it feeds "
             "the boost-stage model calls) and is the fallback for any "
             "neighbor the mini propagation misses. Requires input_type=mesh "
             "+ use_geodesic_neighbors. Output dir gets a '_boost' suffix. "
             "See plans/plan_boost_geo_center_2026-08-01.md.",
    )
    parser.add_argument(
        "--boost_batch_size", type=int, default=1024,
        help="Max patches per model forward pass during the boost stage "
             "(independent of --batch_size; boost patches are embarrassingly "
             "parallel so large batches are safe).",
    )
    parser.add_argument(
        "--boost_chunk", type=int, default=8192,
        help="Number of mini propagations (centers) in flight simultaneously "
             "during the boost stage (bounds per-center state memory).",
    )
    parser.add_argument(
        "--geo_threads", type=int, default=-1,
        help="OpenMP threads for the C++ geodesic-from-center solver "
             "(compute_ring_geodesics); -1 = all cores.",
    )

    return parser.parse_args()


# ═════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════

def main():
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    gaussian_dir = Path(args.gaussian_dir)
    gt_path = gaussian_dir / args.gt_subpath
    train_config_path = Path(args.train_config)

    # ── Auto-resolve model_path and dataset_config from train_config ──
    import yaml as _yaml
    with open(train_config_path) as _f:
        _train_cfg_raw = _yaml.safe_load(_f)

    if args.model_path is None:
        save_dir = _train_cfg_raw.get("infrastructure", {}).get("save_dir", "")
        args.model_path = str(Path(save_dir) / "best_model.pth")
        p(f"    [auto-resolve] model_path = {args.model_path}")
    if args.dataset_config is None:
        args.dataset_config = _train_cfg_raw.get("dataset", {}).get("dataset_config", "")
        p(f"    [auto-resolve] dataset_config = {args.dataset_config}")

    # ── Resolve input_type (mesh-vertex track vs Gaussian point-cloud) ──
    _ds_cfg_for_type = _yaml.safe_load(open(args.dataset_config))
    input_type = args.input_type or _ds_cfg_for_type.get("input_type", "point_cloud")
    is_mesh = input_type == "mesh"
    if is_mesh:
        # Mesh GT lives directly in the level dir (not under geodesic_distance/).
        if args.gt_subpath == "geodesic_distance/gt_geodesic.npz":
            args.gt_subpath = "gt_geodesic.npz"
        gt_path = gaussian_dir / args.gt_subpath
        p(f"    [input_type] mesh  (gt_subpath = {args.gt_subpath})")

    # ── Build structured output directory from model + gaussian paths ──
    output_dir = build_eval_output_dir(
        args.output_dir, args.model_path, args.gaussian_dir
    )
    if args.fps_target is not None:
        output_dir = output_dir.parent / f"{output_dir.name}_fps_{args.fps_target}"
    elif args.fps_downsample_pct is not None:
        output_dir = output_dir.parent / f"{output_dir.name}_fps_pct{args.fps_downsample_pct:.0f}"
    if args.boost:
        # Separate output tree so boost runs never clobber normal results.
        output_dir = output_dir.parent / f"{output_dir.name}_boost"
        if not is_mesh or not _ds_cfg_for_type.get("use_geodesic_neighbors", False):
            raise SystemExit(
                "--boost requires input_type=mesh AND use_geodesic_neighbors=true "
                "in the dataset config (it replaces the geodesic-from-center table)."
            )

    if args.no_floor:
        # Paper-faithful FM (no floors on the model output) — separate output
        # tree from the default runs (2026-09-18, plan_deep_accurate_solver D26).
        output_dir = output_dir.parent / f"{output_dir.name}_nofloor"

    if args.arith_dtype == "float64":
        # Same weights, float64 arithmetic (E-1, 2026-12-01) — separate output tree.
        if str(_ds_cfg_for_type.get("dtype", "float32")) != "float64":
            raise SystemExit(
                "--arith_dtype float64 needs a dataset config with dtype: float64 "
                "(the data path would stay float32 and the test would be void)."
            )
        output_dir = output_dir.parent / f"{output_dir.name}_f64arith"
    if args.h_override is not None:
        output_dir = output_dir.parent / f"{output_dir.name}_hfix"
    if args.oracle_inputs:
        output_dir = output_dir.parent / f"{output_dir.name}_onestep"
    if args.oracle_radius is not None:
        output_dir = output_dir.parent / f"{output_dir.name}_exact{args.oracle_radius:g}"
    if args.out_suffix:
        output_dir = output_dir.parent / f"{output_dir.name}{args.out_suffix}"

    # ── Skip-existing: bail out early if a COMPLETE result already exists ──
    # Keyed off the final result artifact (propagation_debug.npz, written last),
    # NOT the folder or the log file. An interrupted run leaves the folder/log
    # behind but no .npz, so it is correctly re-run rather than skipped. This
    # check runs before any GPU work, so a skipped job barely touches its slot.
    result_npz = output_dir / "propagation_debug.npz"
    if args.skip_existing and result_npz.exists():
        p(f"    [skip_existing] complete result already exists -> {result_npz}")
        p(f"    Skipping evaluation for {args.gaussian_dir}")
        return

    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = Path(args.model_path)
    dataset_config_path = Path(args.dataset_config)

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    # ── 1. Config echo ─────────────────────────────────────────────
    banner("1. Configuration")
    for k, v in vars(args).items():
        p(f"    {k:20s} = {v}")
    p(f"    {'device':20s} = {device}")

    # ── 2. Load scene data (mesh vertices OR Gaussian point cloud) ──
    faces = None
    t0 = time.perf_counter()
    if is_mesh:
        banner("2. Load mesh data")
        import trimesh
        mesh_path = gaussian_dir / args.mesh_filename
        m = trimesh.load(str(mesh_path), process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(tuple(m.geometry.values()))
        positions = np.asarray(m.vertices, dtype=np.float64)
        faces = np.asarray(m.faces, dtype=np.int64)
        scales = rotations = opacities = None
        N = len(positions)
        t_load = time.perf_counter() - t0
        p(f"    {N:,} vertices, {len(faces):,} faces loaded from {mesh_path} [{t_load:.2f}s]")
        stat("positions", positions)
    else:
        banner("2. Load Gaussian data")
        gdata = load_gaussian_data_cpu(gaussian_dir, iteration=None, load_sh_features=False)
        positions = gdata.get_xyz()
        scales = gdata.get_scaling()
        rotations = gdata.get_rotation()
        opacities = gdata.get_opacity()
        N = len(positions)
        t_load = time.perf_counter() - t0
        p(f"    {N:,} Gaussians loaded [{t_load:.2f}s]")
        stat("positions", positions)

    # ── 2b. Auto-resolve sdf_filename from dataset config ────────────
    sdf_filename = args.sdf_filename
    _ds_cfg_raw = _yaml.safe_load(open(dataset_config_path))
    if sdf_filename is None:
        _attrs = _ds_cfg_raw.get("attributes", [])
        if "sdf" in _attrs:
            sdf_filename = _ds_cfg_raw.get("sdf_ply_filename", "centers_sdf_mode_a_k2_rec.ply")
            p(f"    [auto-resolve] sdf_filename = {sdf_filename}")

    sdfs = None
    bad_sdf_mask = np.zeros(N, dtype=bool)
    if sdf_filename is not None:
        from DataSets.utils.training_patches_helpers import load_sdf_values
        sdfs = load_sdf_values(gaussian_dir, iteration=None, filename=sdf_filename)
        p(f"    SDF loaded: shape={sdfs.shape}")
        stat("sdf values", sdfs)
        bad_sdf_mask = ~np.isfinite(np.asarray(sdfs).reshape(-1))
        n_bad = int(bad_sdf_mask.sum())
        p(f"    bad SDF (inf/nan) points: {n_bad}/{N} ({100*n_bad/N:.2f}%) — will be excluded from report")

    # ── 3. Load GT geodesic ────────────────────────────────────────
    banner("3. Load GT geodesic distances")
    gt_data = np.load(gt_path, allow_pickle=True)
    if is_mesh:
        # Mesh-vertex GT uses different key names.
        gt_all_dists = gt_data["dvert"]                       # (S, V)
        gt_source_indices = gt_data["source_vertex_indices"]  # (S,)
    else:
        gt_all_dists = gt_data["geodesic_distances"]
        gt_source_indices = gt_data["source_gaussian_indices"]
    p(f"    {len(gt_source_indices)} GT sources available")

    # ── 3a. Load bad-Gaussian mask (triangle-inequality violators) ─
    bad_gaussian_mask = np.zeros(N, dtype=bool)
    bad_mask_path = Path(gt_path).parent / "gt_geodesic_bad_mask.npz"
    if bad_mask_path.exists():
        _bm = np.load(str(bad_mask_path))
        bad_gaussian_indices_raw = _bm["bad_gaussian_indices"].astype(np.intp)
        bad_gaussian_mask[bad_gaussian_indices_raw] = True
        n_bad_g = int(bad_gaussian_mask.sum())
        thresh = float(_bm.get("violation_threshold", float("nan")))
        p(f"    bad-Gaussian mask: {n_bad_g}/{N} points flagged "
          f"(thresh={thresh:.2f}) — will be blocked from FM and excluded from report")
    else:
        p("    bad-Gaussian mask: not found (skipping)")

    # ── 3b. FPS downsampling ───────────────────────────────────────
    if args.fps_downsample_pct is not None and args.fps_target is not None:
        raise ValueError("--fps_downsample_pct and --fps_target are mutually exclusive")
    if args.fps_downsample_pct is not None or args.fps_target is not None:
        if args.fps_target is not None:
            if args.fps_target <= 0:
                raise ValueError(f"--fps_target must be > 0, got {args.fps_target}")
            n_keep = min(N, int(args.fps_target))
            banner(f"3b. FPS downsampling: {N} -> {n_keep} Gaussians "
                   f"(target={args.fps_target})")
        else:
            if not (0 < args.fps_downsample_pct <= 100):
                raise ValueError(
                    f"--fps_downsample_pct must be in (0, 100], got {args.fps_downsample_pct}"
                )
            n_keep = max(1, int(np.ceil(N * args.fps_downsample_pct / 100.0)))
            banner(f"3b. FPS downsampling: {N} -> {n_keep} Gaussians "
                   f"({args.fps_downsample_pct:.1f}% retained)")
        fps_idx = fps_gs(
            positions, n_keep, attributes=["xyz"],
            scales=scales, rotations=rotations, opacities=opacities,
            protected_indices=gt_source_indices.tolist(),
            device=str(device),
        )
        old_to_new = {int(old): new for new, old in enumerate(fps_idx)}
        gt_all_dists = gt_all_dists[:, fps_idx]
        gt_source_indices = np.array([old_to_new[int(s)] for s in gt_source_indices], dtype=np.intp)
        positions  = positions[fps_idx]
        scales     = scales[fps_idx]
        rotations  = rotations[fps_idx]
        opacities  = opacities[fps_idx]
        if sdfs is not None:
            sdfs = sdfs[fps_idx]
        bad_sdf_mask = bad_sdf_mask[fps_idx]
        bad_gaussian_mask = bad_gaussian_mask[fps_idx]
        N = len(positions)
        fps_save_path = output_dir / "fps_gaussian_source_indices.npz"
        np.savez(str(fps_save_path), fps_gaussian_source_indices=fps_idx)
        p(f"    FPS source indices saved to: {fps_save_path}")
        p(f"    After FPS: {N} Gaussians")

    # Read num_sources from dataset config (matches training patch generation)
    config = _yaml.safe_load(open(dataset_config_path))
    num_sources_cfg = int(config.get("num_sources", 1))

    if args.source_row is not None:
        # Legacy single-source mode
        selected_rows = [args.source_row]
        p(f"    Single-source mode: source_row={args.source_row}")
    else:
        num_sources = args.num_sources if args.num_sources is not None else num_sources_cfg
        if num_sources > len(gt_source_indices):
            num_sources = len(gt_source_indices)
        selected_rows = np.random.choice(
            len(gt_source_indices), num_sources, replace=False
        ).tolist()
        p(f"    Multi-source mode: num_sources={num_sources} "
          f"(from {'--num_sources' if args.num_sources else 'dataset config'})")
        p(f"    Selected source rows: {selected_rows}")

    # GT field: elementwise min across selected sources
    selected_dists = gt_all_dists[selected_rows].astype(np.float64)
    gt_dists = selected_dists[0] if len(selected_rows) == 1 else selected_dists.min(axis=0)
    source_gaussian_idxs = gt_source_indices[selected_rows].tolist()
    p(f"    Source Gaussian indices: {source_gaussian_idxs}")
    stat("GT geodesic", gt_dists)

    # ── 4. Load model ──────────────────────────────────────────────
    banner("4. Load model")
    train_cfg = _train_cfg_raw

    model_handler = ModelHandler(
        model_path=str(model_path), device=str(device),
        train_config_path=str(train_config_path),
        arith_dtype=args.arith_dtype,
    )
    transforms_cfg = train_cfg.get("dataset", {}).get("transforms", None)
    p(f"    Model loaded on {device}")

    # ── 5. Build input builder + propagator ────────────────────────
    banner("5. Build GaussianInputBuilder + FastMarchingPropagator")
    t0 = time.perf_counter()

    ib = GaussianInputBuilder(
        positions=positions,
        dataset_config=str(dataset_config_path),
        ring=args.ring,
        scales=scales,
        rotations=rotations,
        opacities=opacities,
        sdfs=sdfs,
        faces=faces,
        input_type=input_type,
        device=str(device),
        transforms_config=transforms_cfg,
        geo_threads=args.geo_threads,
    )

    if args.disable_inv_r1:
        # Diagnostic: turn off inv-ring-1 injection at inference.
        ib._patch_config.add_reverse_ring1_neighbors = False
        ib.inverse_ring1_neighbors = None
        p("    [diagnostic] inverse-ring-1 injection DISABLED")

    # ── 5b. Boost: model-predicted geodesic-from-center table ──────────
    # Replaces the MMP geo_center (sort + cull + PE) with mini-FM model
    # predictions; MMP feeds the boost-stage patches and is the fallback.
    # See plans/plan_boost_geo_center_2026-08-01.md.
    t_geo_mmp = float(getattr(ib, "geo_center_seconds", 0.0))
    t_boost = 0.0
    if args.boost and "src_euclid" in (ib.dataset.attributes if hasattr(ib, "dataset") else []):
        # the boost stage runs one mini-propagation per vertex, each with its own
        # source; the additive factorization has no Euclidean term for those
        raise SystemExit("--boost is not supported with the 'src_euclid' attribute "
                         "(additive factorization)")
    if args.boost:
        banner("5b. Boost: model-predicted geodesic-from-center "
               f"(lockstep mini-props, batch={args.boost_batch_size}, "
               f"chunk={args.boost_chunk})")
        from geodesic_propagation.parallel_propagation import (
            LockstepMiniPropagator, resort_neighbors_by_geo, bfs_ring_depths,
        )
        if ib.geo_center is None:
            raise SystemExit("--boost: the input builder has no geo_center table "
                             "(use_geodesic_neighbors must be enabled).")
        t0 = time.perf_counter()
        lockstep = LockstepMiniPropagator(
            model_handler=model_handler,
            input_builder=ib,
            ring1_neighbors=ib.ring1_neighbors,
            ring_neighbors=ib.ring_neighbors,
            verbose=True,
        )
        boosted, boost_stats = lockstep.boost_geo_center(
            batch_size=args.boost_batch_size,
            chunk_size=args.boost_chunk,
        )
        t_boost = time.perf_counter() - t0
        p(f"    Boost stage time: {t_boost:.2f}s "
          f"({boost_stats['predictions']:,} model predictions)")
        p(f"    model_wins={boost_stats['model_wins']:,}  "
          f"floor_wins={boost_stats['floor_wins']:,}  "
          f"build_skips={boost_stats['build_skips']:,}")
        p(f"    MMP fallback targets: {boost_stats['fallback_targets']:,}  "
          f"cap_hit_centers={boost_stats['cap_hit_centers']}  "
          f"empty_wavefront_centers={boost_stats['empty_wavefront_centers']}")

        # ---- Diagnostics (computed in the PRE-resort alignment) ----------
        mmp_gc = ib.geo_center
        # Unit-sphere detection => analytic great-circle reference available.
        _norms = np.linalg.norm(np.asarray(positions, dtype=np.float64), axis=1)
        is_unit_sphere = bool(np.abs(_norms - 1.0).max() < 1e-6)
        p(f"    analytic sphere check: {'ON' if is_unit_sphere else 'off'} "
          f"(max | ||v||-1 | = {np.abs(_norms - 1.0).max():.2e})")

        _sum_bm = _sum_bias = 0.0
        _cnt_bm = 0
        _sum_ba = _sum_ma = 0.0
        _cnt_a = 0
        pos64 = np.asarray(positions, dtype=np.float64)
        for c in range(N):
            bv = boosted[c]
            mv = np.asarray(mmp_gc[c], dtype=np.float64)
            fin = np.isfinite(bv) & np.isfinite(mv)
            if fin.any():
                d = bv[fin] - mv[fin]
                _sum_bm += float(np.abs(d).sum())
                _sum_bias += float(d.sum())
                _cnt_bm += int(fin.sum())
                if is_unit_sphere:
                    nbrs_c = ib.ring_neighbors[c][fin]
                    ana = np.arccos(np.clip(pos64[nbrs_c] @ pos64[c], -1.0, 1.0))
                    _sum_ba += float(np.abs(bv[fin] - ana).sum())
                    _sum_ma += float(np.abs(mv[fin] - ana).sum())
                    _cnt_a += len(ana)
        if _cnt_bm > 0:
            p(f"    boost vs MMP (all {_cnt_bm:,} finite pairs): "
              f"MAE={_sum_bm / _cnt_bm:.6f}  bias={_sum_bias / _cnt_bm:+.6f}")
        if is_unit_sphere and _cnt_a > 0:
            p(f"    vs ANALYTIC arccos ({_cnt_a:,} pairs): "
              f"MAE(mmp)={_sum_ma / _cnt_a:.6f}  MAE(boost)={_sum_ba / _cnt_a:.6f} "
              f"{'<- boost better' if _sum_ba < _sum_ma else '<- MMP better'}")

        # Per-ring split on a sampled subset of centers (BFS depth labels).
        rng = np.random.default_rng(args.seed)
        sample = rng.choice(N, size=min(2000, N), replace=False)
        ring_acc = {r: [0, 0.0, 0.0, 0.0]  # count, |b-m|, |m-ana|, |b-ana|
                    for r in range(1, args.ring + 1)}
        for c in sample:
            c = int(c)
            depths = bfs_ring_depths(c, ib.ring1_neighbors, args.ring)
            bv = boosted[c]
            mv = np.asarray(mmp_gc[c], dtype=np.float64)
            nbrs_c = ib.ring_neighbors[c]
            if is_unit_sphere:
                ana_all = np.arccos(np.clip(pos64[nbrs_c] @ pos64[c], -1.0, 1.0))
            for j, n in enumerate(nbrs_c):
                r = depths.get(int(n))
                if r is None or not (np.isfinite(bv[j]) and np.isfinite(mv[j])):
                    continue
                acc = ring_acc[r]
                acc[0] += 1
                acc[1] += abs(bv[j] - mv[j])
                if is_unit_sphere:
                    acc[2] += abs(mv[j] - ana_all[j])
                    acc[3] += abs(bv[j] - ana_all[j])
        p(f"    per-ring (sample of {len(sample)} centers):")
        hdr_b = (f"      {'ring':>4s} {'count':>9s} {'MAE(b-m)':>10s}"
                 + (f" {'MAE(mmp-ana)':>13s} {'MAE(boost-ana)':>15s}" if is_unit_sphere else ""))
        p(hdr_b)
        for r in range(1, args.ring + 1):
            cnt, s_bm, s_ma, s_ba = ring_acc[r]
            if cnt == 0:
                continue
            line = f"      {r:>4d} {cnt:>9,d} {s_bm / cnt:>10.6f}"
            if is_unit_sphere:
                line += f" {s_ma / cnt:>13.6f} {s_ba / cnt:>15.6f}"
            p(line)

        # ---- Swap: merged table (MMP fallback) + re-sort + re-cull -------
        merged = {
            c: np.where(np.isfinite(boosted[c]),
                        boosted[c],
                        np.asarray(mmp_gc[c], dtype=np.float64))
            for c in range(N)
        }
        from_model = {c: np.isfinite(boosted[c]) for c in range(N)}
        new_rn, new_gc, (new_mmp, new_from_model) = resort_neighbors_by_geo(
            ib.ring_neighbors, merged,
            extras=[{c: np.asarray(mmp_gc[c], dtype=np.float64) for c in range(N)},
                    from_model],
        )
        ib.ring_neighbors = new_rn
        ib.geo_center = new_gc
        p("    geo_center table REPLACED (boosted, MMP fallback) and "
          "neighbors re-sorted by boosted geodesic-from-center")

        # ---- Save the boosted table (CSR layout, post-resort order) ------
        counts = np.array([len(new_rn[c]) for c in range(N)], dtype=np.int64)
        indptr = np.zeros(N + 1, dtype=np.int64)
        np.cumsum(counts, out=indptr[1:])
        boosted_npz = output_dir / "boosted_geo_center.npz"
        np.savez(
            boosted_npz,
            indptr=indptr,
            neighbor_indices=np.concatenate([new_rn[c] for c in range(N)])
            if N else np.array([], dtype=np.int64),
            boosted=np.concatenate([new_gc[c] for c in range(N)])
            if N else np.array([]),
            mmp=np.concatenate([new_mmp[c] for c in range(N)])
            if N else np.array([]),
            from_model=np.concatenate([new_from_model[c] for c in range(N)])
            if N else np.array([], dtype=bool),
            stats=np.array([boost_stats], dtype=object),
        )
        p(f"    boosted table saved -> {boosted_npz}")

    ring1_nbrs = ib.ring1_neighbors
    ring_neighbors = ib.ring_neighbors

    p(f"    mean_nn_dist   = {ib.normalization_factor:.8f}")
    p(f"    attributes     = {ib.attributes}")
    p(f"    max_neighbors  = {ib.max_neighbors}")
    p(f"    mask_constant  = {ib.mask_constant}")
    p(f"    nn_mean        = {ib.nn_mean}")

    sizes = np.array([len(ring_neighbors[i]) for i in range(N)])
    stat(f"ring-{args.ring} neighborhood sizes", sizes)

    propagator = FastMarchingPropagator(
        model_handler=model_handler,
        input_builder=ib,
        ring1_neighbors=ring1_nbrs,
        ring_neighbors=ring_neighbors,
        ring=args.ring,
        verbose=True,
        use_floors=not args.no_floor,   # --no_floor ⇒ paper Algorithm 1 (D26)
    )
    if args.no_floor:
        p("    [--no_floor] FM floors DISABLED: raw model output accepted "
          "(no Euclidean / max-visited / min_input clamp)")
    t_build = time.perf_counter() - t0
    p(f"    Propagator built [{t_build:.2f}s]")

    # ── 6. Run FM propagation (stop at max_visited) ────────────────
    banner(f"6. Fast Marching propagation (max_visited={args.max_visited}, "
           f"refine_passes={args.refine_passes}, refine_interval={args.refine_interval}, "
           f"refine_ring1={args.refine_ring1}, seed_mode={args.seed_mode}, "
           f"no_floor={args.no_floor})")
    t0 = time.perf_counter()
    source_indices = [int(s) for s in source_gaussian_idxs]
    blocked = np.where(bad_gaussian_mask)[0] if bad_gaussian_mask.any() else None
    # Correction formulation (dataset attribute 'fmm', 2026-12-01): one GLOBAL FMM
    # solve from the propagation source(s) — the same solver as in patch generation.
    if "fmm" in (ib.dataset.attributes if hasattr(ib, "dataset") else []):
        if not is_mesh:
            raise SystemExit("the 'fmm' attribute is only supported for input_type=mesh")
        from DataSets.utils.fmm_utils import compute_fmm_rows
        _t = time.perf_counter()
        _fmm = compute_fmm_rows(positions, faces, source_indices).min(axis=0)
        ib.set_fmm_distances(_fmm)
        _fin = np.isfinite(gt_dists)
        p(f"    [fmm] global FMM from {len(source_indices)} source(s) "
          f"[{time.perf_counter() - _t:.2f}s]; FMM MAE vs GT = "
          f"{float(np.abs(_fmm[_fin] - gt_dists[_fin]).mean()):.3e}")
    # Additive factorization (dataset attribute 'src_euclid', 2026-12-17): the
    # Euclidean distance of every point to THE source. One x0 only.
    if "src_euclid" in (ib.dataset.attributes if hasattr(ib, "dataset") else []):
        if len(source_indices) != 1:
            raise SystemExit("the 'src_euclid' attribute (additive factorization) needs "
                             f"exactly one propagation source, got {len(source_indices)}")
        ib.set_src_euclid_distances(positions[source_indices[0]])
        p(f"    [src_euclid] Euclidean distance to source {source_indices[0]} set "
          f"(max {float(ib.src_euclid_distances.max()):.4f})")
    if args.h_override is not None:
        if getattr(model_handler.model, "h_embed", None) is None:
            raise SystemExit("--h_override needs a model with an h-embedding")
        model_handler.model.h_override = float(args.h_override)
        p(f"    [h_override] the embedded mesh size is frozen at {args.h_override:g}")
    distances = propagator.propagate_batch(
        source_indices,
        batch_size=args.batch_size,
        max_visited=args.max_visited,
        refine_passes=args.refine_passes,
        refine_interval=args.refine_interval,
        gt_distances=gt_dists if (args.gt_order or args.oracle_inputs) else None,
        refine_ring1=args.refine_ring1,
        seed_mode=args.seed_mode,
        single_pop=args.single_pop,
        blocked_indices=blocked,
        oracle_inputs=args.oracle_inputs,
        oracle_radius=args.oracle_radius,
        oracle_values=gt_dists if args.oracle_radius is not None else None,
    )
    t_prop = time.perf_counter() - t0

    # Verify bad-Gaussian points were never visited (they were blocked from FM).
    if bad_gaussian_mask.any():
        n_bad_visited = int((bad_gaussian_mask & np.isfinite(distances)).sum())
        if n_bad_visited > 0:
            p(f"    WARNING: {n_bad_visited} blocked bad-Gaussian points were visited — "
              f"forcing to inf")
            distances[bad_gaussian_mask] = np.inf
        p(f"    bad-Gaussian blocked: {int(bad_gaussian_mask.sum())} points remain inf "
          f"(excluded from report)")

    # Force-overwrite bad-SDF points to inf — they were unreliable inputs and
    # must not enter the report (neighbors with bad SDF were already treated as invalid).
    if bad_sdf_mask.any():
        n_visited_bad = int((bad_sdf_mask & np.isfinite(distances)).sum())
        distances[bad_sdf_mask] = np.inf
        p(f"    bad-SDF overwrite: marked {int(bad_sdf_mask.sum())} points as inf "
          f"({n_visited_bad} of them had been visited)")

    visited_mask = np.isfinite(distances)
    visited_count = int(visited_mask.sum())
    finite = distances[visited_mask]
    p(f"    Visited: {visited_count:,}/{N:,} ({100 * visited_count / N:.1f}%)")
    if len(finite) > 0:
        p(f"    Predicted distance range: [{finite.min():.6f}, {finite.max():.6f}]")
    p(f"    Propagation time: {t_prop:.2f}s")

    mf = propagator.get_model_floor_stats()
    p(f"    model_wins={mf['model_wins']}, floor_wins={mf['floor_wins']}, "
      f"euclidean_fallback={mf['euclidean_fallback']}")

    # ── 7. Normalization diagnostic ──────────────────────────────────
    banner("7. Normalization diagnostic: FM-input vs GT-input for sample points")

    # Pick 5 sample points spread across the GT range
    valid_diag = visited_mask & np.isfinite(gt_dists) & (gt_dists > 0)
    for si in source_indices:
        valid_diag[si] = False
    valid_diag_idx = np.where(valid_diag)[0]
    sorted_idx = valid_diag_idx[np.argsort(gt_dists[valid_diag_idx])]
    sample_positions = [0, len(sorted_idx)//4, len(sorted_idx)//2,
                        3*len(sorted_idx)//4, len(sorted_idx)-1]
    sample_pids = [int(sorted_idx[sp]) for sp in sample_positions]

    for pid in sample_pids:
        p(f"\n  --- Point {pid} (GT={gt_dists[pid]:.6f}, FM={distances[pid]:.6f}) ---")
        nbrs = ring_neighbors.get(pid, np.array([], dtype=np.int64))

        # ---- FM side: normalization diagnostics only (no model re-run) ----
        # The actual FM prediction is already in distances[pid].
        # Use the at-prediction-time visited approximation: a neighbor was
        # visited before pid iff its FM distance <= pid's FM distance.
        pid_fm_dist = float(distances[pid])
        fm_vis = np.isfinite(distances) & (distances <= pid_fm_dist)
        fm_visited_nbrs = nbrs[fm_vis[nbrs]]
        fm_visited_dists = distances[fm_visited_nbrs]
        p(f"    FM input: {len(fm_visited_nbrs)}/{len(nbrs)} visited neighbors "
          f"(at-prediction-time approximation)")
        if len(fm_visited_dists) > 0:
            p(f"    FM visited dists: min={fm_visited_dists.min():.8f}, "
              f"max={fm_visited_dists.max():.8f}, mean={fm_visited_dists.mean():.8f}")

        result_fm = ib.build_input(
            point_idx=pid,
            all_neighbor_indices=nbrs,
            neighbor_distances=distances,
            ring1_neighbor_indices=ring1_nbrs.get(pid, None),
            visited_mask=fm_vis,
        )
        if result_fm is not None:
            _nb_fm, _pf_fm, vm_fm, bi_fm = result_fm
            p(f"    FM build_info: min_input={bi_fm['min_input']:.8f}, "
              f"cur_norm={bi_fm['current_normalization']:.8f}, "
              f"max_dist={bi_fm['max_dist']:.8f}")
            p(f"    FM valid entries: {vm_fm.sum().item()}/{_nb_fm.shape[0]}")
            geo_col = _nb_fm[:, -1].cpu().numpy()
            valid_geo = geo_col[vm_fm.cpu().numpy().astype(bool)]
            if len(valid_geo) > 0:
                p(f"    FM geo feature (valid): min={valid_geo.min():.4f}, "
                  f"max={valid_geo.max():.4f}, mean={valid_geo.mean():.4f}")
            # Use actual FM prediction directly — no model re-run needed.
            p(f"    FM actual prediction = {distances[pid]:.8f}")

        # ---- Build input using GT distances → run model to get GT-context prediction ----
        gt_vis = gt_dists <= gt_dists[pid]
        gt_visited_nbrs = nbrs[gt_vis[nbrs]]
        gt_visited_dists = gt_dists[gt_visited_nbrs]
        p(f"    GT input: {len(gt_visited_nbrs)}/{len(nbrs)} visited neighbors")
        if len(gt_visited_dists) > 0:
            p(f"    GT visited dists: min={gt_visited_dists.min():.8f}, "
              f"max={gt_visited_dists.max():.8f}, mean={gt_visited_dists.mean():.8f}")

        result_gt = ib.build_input(
            point_idx=pid,
            all_neighbor_indices=nbrs,
            neighbor_distances=gt_dists,
            ring1_neighbor_indices=ring1_nbrs.get(pid, None),
            visited_mask=gt_vis,
        )
        if result_gt is not None:
            nb_gt, pf_gt, vm_gt, bi_gt = result_gt
            p(f"    GT build_info: min_input={bi_gt['min_input']:.8f}, "
              f"cur_norm={bi_gt['current_normalization']:.8f}, "
              f"max_dist={bi_gt['max_dist']:.8f}")
            p(f"    GT valid entries: {vm_gt.sum().item()}/{nb_gt.shape[0]}")
            geo_col_gt = nb_gt[:, -1].cpu().numpy()
            valid_geo_gt = geo_col_gt[vm_gt.cpu().numpy().astype(bool)]
            if len(valid_geo_gt) > 0:
                p(f"    GT geo feature (valid): min={valid_geo_gt.min():.4f}, "
                  f"max={valid_geo_gt.max():.4f}, mean={valid_geo_gt.mean():.4f}")
            with torch.no_grad():
                pred_gt = model_handler.predict(
                    nb_gt.unsqueeze(0), pf_gt.unsqueeze(0), vm_gt.unsqueeze(0))
            raw_gt = pred_gt[0, 0].item()
            denorm_gt = ib.denormalize_result(raw_gt, bi_gt)
            p(f"    GT raw_pred={raw_gt:.6f}, denorm={denorm_gt:.8f}")
            p(f"    GT target (actual GT dist)={gt_dists[pid]:.8f}")

    # ── 8. Compare with GT ─────────────────────────────────────────
    banner("8. Compare with GT (continued)")
    valid = visited_mask & np.isfinite(gt_dists) & (gt_dists > 0)
    for si in source_indices:
        valid[si] = False  # exclude sources
    valid_idx = np.where(valid)[0]

    if len(valid_idx) == 0:
        p("    No valid comparison points!")
        return

    pred_v = distances[valid_idx].astype(np.float64)
    gt_v = gt_dists[valid_idx]
    abs_err = np.abs(pred_v - gt_v)
    rel_err = abs_err / np.maximum(gt_v, 1e-10)
    signed_err = pred_v - gt_v

    p(f"    {len(valid_idx)} valid comparison points")

    # ── 8. Per-point diagnostics: visited neighbors ────────────────
    banner("9. Visited-neighbor diagnostics for evaluated points")

    n_visited_nbrs_arr = np.zeros(len(valid_idx), dtype=np.int32)
    n_ring_nbrs_arr = np.zeros(len(valid_idx), dtype=np.int32)
    for i, pid in enumerate(valid_idx):
        nbrs = ring_neighbors.get(pid, np.array([], dtype=np.int64))
        n_ring_nbrs_arr[i] = len(nbrs)
        if len(nbrs) > 0:
            n_visited_nbrs_arr[i] = int(propagator.visited_mask[nbrs].sum())

    stat("visited neighbors per point", n_visited_nbrs_arr)
    stat("total ring-k neighbors per point", n_ring_nbrs_arr)
    frac = n_visited_nbrs_arr / np.maximum(n_ring_nbrs_arr, 1)
    stat("fraction visited", frac)

    # ── 9. Save CSV ───────────────────────────────────────────────
    banner("10. Save CSV")
    csv_path = output_dir / "propagation_debug.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "point_idx", "gt_dist", "pred_dist", "abs_err", "rel_err",
            "signed_err", "n_visited_nbrs", "n_ring_nbrs",
        ])
        for i, pid in enumerate(valid_idx):
            writer.writerow([
                pid, gt_v[i], pred_v[i], abs_err[i], rel_err[i],
                signed_err[i], n_visited_nbrs_arr[i], n_ring_nbrs_arr[i],
            ])
    p(f"    Saved {len(valid_idx)} rows -> {csv_path}")

    # ── 10. Binned by GT distance ─────────────────────────────────
    banner("11. Accuracy binned by GT distance")
    bin_edges = np.linspace(gt_v.min(), gt_v.max() + 1e-10, args.n_bins + 1)
    hdr = (f"{'bin_range':>24s}  {'count':>6s}  {'MAE':>10s}  {'medAE':>10s}  "
           f"{'meanRE':>10s}  {'mean_pred':>10s}  {'mean_GT':>10s}  "
           f"{'bias':>10s}  {'avg_vis_nbrs':>12s}")
    p(f"  {hdr}")
    p(f"  {'-' * len(hdr)}")

    for b in range(args.n_bins):
        lo, hi = bin_edges[b], bin_edges[b + 1]
        mask = (gt_v >= lo) & (gt_v < hi)
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mae_b = abs_err[mask].mean()
        med_ae = np.median(abs_err[mask])
        mean_re = rel_err[mask].mean()
        mean_pred = pred_v[mask].mean()
        mean_gt = gt_v[mask].mean()
        bias = signed_err[mask].mean()
        avg_vis = n_visited_nbrs_arr[mask].mean()
        p(f"  [{lo:10.4f}, {hi:10.4f})  {cnt:>6}  {mae_b:>10.6f}  {med_ae:>10.6f}  "
          f"{mean_re:>9.4%}  {mean_pred:>10.6f}  {mean_gt:>10.6f}  "
          f"{bias:>+10.6f}  {avg_vis:>12.1f}")

    # ── 11. Binned by #visited neighbors ───────────────────────────
    banner("12. Accuracy binned by number of visited neighbors")
    nbr_bins = sorted(set(n_visited_nbrs_arr))
    hdr2 = (f"{'n_vis_nbrs':>10s}  {'count':>6s}  {'MAE':>10s}  {'meanRE':>10s}  "
            f"{'mean_pred':>10s}  {'mean_GT':>10s}  {'bias':>10s}")
    p(f"  {hdr2}")
    p(f"  {'-' * len(hdr2)}")

    for nv in nbr_bins:
        mask = n_visited_nbrs_arr == nv
        cnt = int(mask.sum())
        if cnt == 0:
            continue
        mae_b = abs_err[mask].mean()
        mean_re = rel_err[mask].mean()
        mean_pred = pred_v[mask].mean()
        mean_gt = gt_v[mask].mean()
        bias = signed_err[mask].mean()
        p(f"  {int(nv):>10}  {cnt:>6}  {mae_b:>10.6f}  {mean_re:>9.4%}  "
          f"{mean_pred:>10.6f}  {mean_gt:>10.6f}  {bias:>+10.6f}")

    # ── 12. Overall summary ───────────────────────────────────────
    banner("13. Overall summary")
    mae = abs_err.mean()
    rmse = np.sqrt(np.mean((pred_v - gt_v) ** 2))
    corr = float(np.corrcoef(gt_v, pred_v)[0, 1]) if len(gt_v) > 2 else float("nan")
    ss_res = np.sum((pred_v - gt_v) ** 2)
    ss_tot = np.sum((gt_v - gt_v.mean()) ** 2)
    r2 = 1.0 - ss_res / max(ss_tot, 1e-10)

    p(f"    Points evaluated   = {len(valid_idx)}")
    p(f"    MAE                = {mae:.8f}")
    p(f"    RMSE               = {rmse:.8f}")
    p(f"    Median AE          = {np.median(abs_err):.8f}")
    p(f"    Mean relative err  = {rel_err.mean():.4%}")
    p(f"    Max  absolute err  = {abs_err.max():.8f}")
    p(f"    P90  absolute err  = {np.percentile(abs_err, 90):.8f}")
    p(f"    P95  absolute err  = {np.percentile(abs_err, 95):.8f}")
    p(f"    P99  absolute err  = {np.percentile(abs_err, 99):.8f}")
    p(f"    Mean bias (pred-GT)= {signed_err.mean():+.8f}")
    p(f"    Mean pred          = {pred_v.mean():.8f}")
    p(f"    Mean GT            = {gt_v.mean():.8f}")
    p(f"    Pearson corr       = {corr:.6f}")
    p(f"    R² score           = {r2:.6f}")
    n_zero = int(np.sum(pred_v == 0.0))
    p(f"    Preds == 0         = {n_zero}/{len(valid_idx)}")
    n_neg = int(np.sum(pred_v < 0.0))
    p(f"    Preds < 0          = {n_neg}")

    # ── 13. GT distance range for visited points ───────────────────
    banner("14. GT distance coverage")
    gt_visited = gt_dists[visited_mask & (gt_dists > 0)]
    gt_all_positive = gt_dists[gt_dists > 0]
    p(f"    GT range (visited):     [{gt_visited.min():.6f}, {gt_visited.max():.6f}]")
    p(f"    GT range (all points):  [{gt_all_positive.min():.6f}, {gt_all_positive.max():.6f}]")
    p(f"    Coverage: visited covers {100 * gt_visited.max() / gt_all_positive.max():.1f}% "
      f"of max GT distance")

    # ── 14. Plots ─────────────────────────────────────────────────
    banner("15. Save plots")
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        model_name = Path(args.model_path).parent.name
        fig, axes = plt.subplots(2, 2, figsize=(14, 11))
        fig.suptitle(
            f"FM Propagation Debug: {model_name}\n"
            f"Scene: {gaussian_dir.name} | N={N:,} | visited={visited_count} | "
            f"MAE={mae:.6f} | R²={r2:.4f}",
            fontsize=13,
        )

        # (0,0) pred vs GT scatter
        ax = axes[0, 0]
        sc = ax.scatter(gt_v, pred_v, s=4, alpha=0.3, c=n_visited_nbrs_arr,
                        cmap="viridis", vmin=0, vmax=max(n_visited_nbrs_arr.max(), 1))
        lim = [min(gt_v.min(), pred_v.min()) * 0.95, max(gt_v.max(), pred_v.max()) * 1.05]
        ax.plot(lim, lim, "k--", linewidth=0.8, label="y=x")
        ax.set_title("Predicted vs GT (color = #visited nbrs)")
        ax.set_xlabel("GT distance")
        ax.set_ylabel("FM predicted distance")
        ax.legend(fontsize=8)
        plt.colorbar(sc, ax=ax, label="#vis nbrs")

        # (0,1) abs error vs #visited neighbors
        ax = axes[0, 1]
        ax.scatter(n_visited_nbrs_arr, abs_err, s=4, alpha=0.3, c="coral")
        ax.set_title("Absolute error vs #visited neighbors")
        ax.set_xlabel("#visited neighbors")
        ax.set_ylabel("|pred - GT|")

        # (1,0) signed error vs GT distance
        ax = axes[1, 0]
        ax.scatter(gt_v, signed_err, s=4, alpha=0.3, c="darkred")
        ax.axhline(0, color="gray", linewidth=0.5)
        ax.set_title("Signed error (pred - GT) vs GT distance")
        ax.set_xlabel("GT distance")
        ax.set_ylabel("pred - GT")

        # (1,1) abs error histogram
        ax = axes[1, 1]
        ax.hist(abs_err, bins=80, color="coral", edgecolor="black", alpha=0.8)
        ax.axvline(mae, color="red", linestyle="--", label=f"MAE={mae:.4f}")
        ax.axvline(np.median(abs_err), color="green", linestyle=":",
                   label=f"med={np.median(abs_err):.4f}")
        ax.set_title("Absolute error distribution")
        ax.set_xlabel("|pred - GT|")
        ax.legend(fontsize=8)

        plt.tight_layout()
        plot_path = output_dir / "propagation_debug_plots.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        p(f"    Saved plots -> {plot_path}")
    except ImportError:
        p("    matplotlib not available - skipping plots")

    # ── 15. Save NPZ ──────────────────────────────────────────────
    npz_path = output_dir / "propagation_debug.npz"
    np.savez(
        npz_path,
        distances=distances,
        gt_dists=gt_dists,
        visited_mask=visited_mask,
        source_indices=np.array(source_indices),
        bad_sdf_mask=bad_sdf_mask,
        bad_gaussian_mask=bad_gaussian_mask,
    )
    p(f"    Results saved to {npz_path}")

    # ── 16. Timing summary ────────────────────────────────────────
    banner("17. Timing summary")
    p(f"    Load data:          {t_load:7.2f}s")
    p(f"    Build propagator:   {t_build - t_boost:7.2f}s"
      + (f"  (of which geo-center solver: {t_geo_mmp:.2f}s)" if t_geo_mmp else ""))
    if args.boost:
        p(f"    Boost stage:        {t_boost:7.2f}s")
    p(f"    FM Propagation:     {t_prop:7.2f}s")
    p(f"    Throughput: {visited_count / max(t_prop, 0.01):,.0f} points/s")

    p(f"\n{'=' * 74}")
    p("  Evaluation complete.")
    p(f"{'=' * 74}\n")


if __name__ == "__main__":
    main()

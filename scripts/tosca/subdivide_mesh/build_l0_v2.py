#!/usr/bin/env python3
"""build_l0_v2.py — per-shape CLI for the cascade_ladder_rf_v2 mesh-vertex builder
(plan_cascade_ladder_rf_v2_2026-07-08). Isotropic-remesh L0 + no-lock decimation +
FPS-on-coarsest sources + full halving ladder + fresh staged VTP.

Examples
--------
    # experiment (POC dir, does NOT touch the live dataset)
    python scripts/tosca/subdivide_mesh/build_l0_v2.py --shape cat0 \
        --out_root TrainData/TOSCA/mesh_multilevel_v2_poc

    # no-remesh baseline variant (for the remesh-vs-butterfly comparison)
    python scripts/tosca/subdivide_mesh/build_l0_v2.py --shape cat0 --no_remesh \
        --out_root TrainData/TOSCA/mesh_multilevel_v2_poc_norem
"""
from __future__ import annotations
import argparse, json, sys, os, traceback
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)


def main() -> int:
    from GenerateData.tosca_mesh.build_l0_v2_lib import build_shape_v2, load_augmentation_l0
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--in_root", default="TrainData/TOSCA/mesh_multilevel")
    ap.add_argument("--augment", action="store_true",
                    help="AUGMENTATION shape: build L0 from processed/<shape> low-res PLY "
                         "(butterfly to ~2M) instead of loading an existing butterfly L0")
    ap.add_argument("--processed", default="TrainData/TOSCA/processed")
    ap.add_argument("--aug_target", type=int, default=2_000_000)
    ap.add_argument("--aug_omega", type=float, default=0.4)
    ap.add_argument("--out_root", default="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2")
    ap.add_argument("--no_remesh", action="store_true", help="skip L0 isotropic remesh (baseline)")
    ap.add_argument("--densify_small", type=float, default=0.175)
    ap.add_argument("--densify_large", type=float, default=0.06)
    ap.add_argument("--densify_cutoff", type=int, default=2_000_000)
    ap.add_argument("--remesh_iters", type=int, default=3)
    ap.add_argument("--num_sources", type=int, default=64)
    ap.add_argument("--current_sources", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--method", choices=["vtp", "fmm", "gdist"], default="vtp")
    ap.add_argument("--transfer", choices=["bary", "index"], default="bary")
    ap.add_argument("--cleanup", action="store_true",
                    help="enable D0-driven shortcut cleanup (default OFF: remeshed L0 + "
                         "gentle cascade already yield 0 shortcuts; validator verifies)")
    ap.add_argument("--ratio_floor", type=float, default=20.0)
    ap.add_argument("--max_boundary_frac", type=float, default=0.04)
    ap.add_argument("--skip_existing", action="store_true",
                    help="skip if out manifest_decl0_v2.json exists & ok")
    args = ap.parse_args()

    man_p = Path(args.out_root) / args.shape / "manifest_decl0_v2.json"
    if args.skip_existing and man_p.exists():
        try:
            if json.loads(man_p.read_text()).get("ok"):
                print(f"[skip] {args.shape}: already ok"); return 0
        except Exception:
            pass
    aug_l0 = {}
    if args.augment:
        V0a, F0a, aug_st = load_augmentation_l0(
            args.shape, args.processed, target=args.aug_target, omega=args.aug_omega)
        print(f"[augment] {args.shape}: L0 butterfly {aug_st['chosen_verts']:,} verts "
              f"(steps={aug_st['steps']}, in_band={aug_st['in_band']})")
        aug_l0 = {"l0_V": V0a, "l0_F": F0a}
    try:
        man = build_shape_v2(
            args.shape, args.in_root, args.out_root, remesh=not args.no_remesh, **aug_l0,
            densify_small=args.densify_small, densify_large=args.densify_large,
            densify_cutoff=args.densify_cutoff, remesh_iters=args.remesh_iters,
            num_sources=args.num_sources, current_sources=args.current_sources,
            seed=args.seed, method=args.method, transfer=args.transfer,
            cleanup=args.cleanup, ratio_floor=args.ratio_floor,
            guard_ratio=args.ratio_floor, max_boundary_frac=args.max_boundary_frac,
            verbose=True)
        return 0 if man["ok"] else 1
    except Exception as e:
        print(f"[ERROR] {args.shape}: {e}"); traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

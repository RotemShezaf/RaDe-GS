#!/usr/bin/env python3
"""rebuild_levels_decimate_l0.py — rebuild the non-L0 mesh levels of TOSCA
mesh-multilevel shapes by DECIMATING the existing L0 directly (subset-QEM), fixing
the level-decimation SHORTCUT-edge topology problem. Reuses the stored L0 geodesic
(D0) — NO VTP, L0 untouched. Writes mesh.ply / normals.npz / source_map.npz /
gt_geodesic.npz / bary_map.npz per level + manifest_decl0.json.

See GenerateData/tosca_mesh/decimate_l0_lib.py and
plans/plan_mesh_topology_fix_2026-06-25.md.

Examples
--------
    # one shape to a separate POC out_root (does NOT touch the live dataset)
    python scripts/tosca/subdivide_mesh/rebuild_levels_decimate_l0.py \
        --shape cat7 --out_root TrainData/TOSCA/mesh_multilevel_decl0_poc

    # in-place over a list (backs up old non-L0 levels to <shape>/_prebuild_decl0/)
    python scripts/tosca/subdivide_mesh/rebuild_levels_decimate_l0.py \
        --shapes_list <list.txt>
"""
from __future__ import annotations
import argparse, sys, os, json, traceback
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)


def read_shapes(path) -> list:
    out, seen = [], set()
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        name = s.split()[0].split("/")[0]
        if name not in seen:
            seen.add(name); out.append(name)
    return out


def main():
    from GenerateData.tosca_mesh.decimate_l0_lib import (
        rebuild_shape, DEFAULT_DECL0_TARGETS, DEFAULT_DECL0_TARGETS_V2)
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape", type=str)
    g.add_argument("--shapes_list", type=str)
    ap.add_argument("--in_root", default="TrainData/TOSCA/mesh_multilevel")
    ap.add_argument("--out_root", default="TrainData/TOSCA/mesh_multilevel",
                    help="default = in_root (in-place, backs up old levels). Use a "
                         "separate dir for a non-destructive POC.")
    ap.add_argument("--method", choices=["subset", "quadric_proj", "clean_butterfly"],
                    default="subset",
                    help="subset = exact L0 vertex subset (decimate_subset_qem); "
                         "quadric_proj = off-vertex quadric decimation + project to L0; "
                         "clean_butterfly = Fix1: clean the ORIGINAL butterfly levels "
                         "(delete bad + fill-with-L0/midpoint-fallback), no decimation")
    ap.add_argument("--curvature", action="store_true",
                    help="Fix2: curvature-aware + anti-sliver subset decimation "
                         "(ModRoundness/ModAspectRatio + high-curvature protection)")
    ap.add_argument("--min_roundness", type=float, default=0.15,
                    help="Fix2 anti-sliver: ModRoundness min (0..1); higher = fewer slivers")
    ap.add_argument("--protect_curv_n", type=int, default=0,
                    help="Fix2: lock the top-N highest-curvature L0 verts (0=off)")
    ap.add_argument("--cascade", action="store_true",
                    help="CASCADE: decimate each level from the previous finer level (not from "
                         "L0 directly) — far fewer slivers + ~30x faster; stays exact L0 subset")
    ap.add_argument("--scheme", choices=["v1", "cascade_ladder_rf"], default="v1",
                    help="cascade_ladder_rf (2026-06-27): 7-level V2 targets {217600..3400} + "
                         "in-memory ladder + per-(shape,level) ratio_floor + 4%% boundary. "
                         "Implies --cascade --ladder --perlevel_ratio and V2 --targets.")
    ap.add_argument("--ladder", action="store_true",
                    help="V2: insert per-shape in-memory cascade parents between L0 and the "
                         "finest used level (k=log2(|L0|/l1_anchor) -> 0/1/2); NOT saved")
    ap.add_argument("--perlevel_ratio", action="store_true",
                    help="V2: per-(shape,level) ratio_floor/ratio_mult/guard from the fold-free "
                         "butterfly reference (clamp floor to [8,20])")
    ap.add_argument("--max_boundary_frac", type=float, default=0.04,
                    help="V2: accept up to this fraction of NEW boundary verts per level "
                         "(maximize fold removal, tolerate small open necks)")
    ap.add_argument("--l1_anchor", type=int, default=217_600,
                    help="V2: finest used level count, the ladder's lower anchor")
    ap.add_argument("--targets", type=int, nargs="+", default=None)
    ap.add_argument("--no_cleanup", action="store_true",
                    help="disable Idea-B delete-bad+fill-with-L0 residual pass")
    ap.add_argument("--no_edge_flip", action="store_true")
    ap.add_argument("--ratio_mult", type=float, default=8.0)
    ap.add_argument("--ratio_floor", type=float, default=5.0)
    ap.add_argument("--no_backup", action="store_true")
    ap.add_argument("--skip_existing", action="store_true",
                    help="skip a shape whose out manifest_decl0.json already exists & ok")
    args = ap.parse_args()

    # --scheme cascade_ladder_rf is a convenience bundle (2026-06-27).
    if args.scheme == "cascade_ladder_rf":
        args.cascade = True
        args.ladder = True
        args.perlevel_ratio = True
        if args.method == "subset" and args.targets is None:
            args.targets = list(DEFAULT_DECL0_TARGETS_V2)
    if args.targets is None:
        args.targets = (list(DEFAULT_DECL0_TARGETS_V2) if args.ladder
                        else list(DEFAULT_DECL0_TARGETS))

    shapes = [args.shape] if args.shape else read_shapes(args.shapes_list)
    n_ok = n_fail = n_skip = 0
    for s in shapes:
        man_p = Path(args.out_root) / s / "manifest_decl0.json"
        if args.skip_existing and man_p.exists():
            try:
                if json.loads(man_p.read_text()).get("ok"):
                    print(f"[skip] {s}: already ok"); n_skip += 1; continue
            except Exception:
                pass
        try:
            if args.method == "clean_butterfly":
                from GenerateData.tosca_mesh.decimate_l0_lib import clean_butterfly_shape
                man = clean_butterfly_shape(
                    s, args.in_root, args.out_root, ratio_mult=args.ratio_mult,
                    ratio_floor=args.ratio_floor, verbose=True)
            else:
                man = rebuild_shape(
                    s, args.in_root, args.out_root, method=args.method,
                    targets=tuple(args.targets), cleanup=not args.no_cleanup,
                    edge_flip=not args.no_edge_flip, ratio_mult=args.ratio_mult,
                    ratio_floor=args.ratio_floor, backup=not args.no_backup,
                    curvature=args.curvature, min_roundness=args.min_roundness,
                    protect_curv_n=args.protect_curv_n, cascade=args.cascade,
                    ladder=args.ladder, perlevel_ratio=args.perlevel_ratio,
                    max_boundary_frac=args.max_boundary_frac, l1_anchor=args.l1_anchor,
                    verbose=True)
            n_ok += 1 if man["ok"] else 0
            n_fail += 0 if man["ok"] else 1
            if not man["ok"]:
                print(f"[WARN] {s}: manifest ok=False "
                      f"(total_shortcut_gt20={man['total_shortcut_gt20']})")
        except Exception as e:
            n_fail += 1
            print(f"[ERROR] {s}: {e}"); traceback.print_exc()
    print(f"\n[summary] ok={n_ok} fail={n_fail} skip={n_skip} / {len(shapes)}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

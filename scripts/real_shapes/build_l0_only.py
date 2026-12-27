#!/usr/bin/env python3
"""build_l0_only.py — build ONLY the fine reference mesh (level 0) of one shape, with the same
steps as the TOSCA `cascade_ladder_rf_v2` builder (`build_shape_v2`, augmentation path):

    low-resolution mesh  -> butterfly subdivision (omega 0.4)  -> CGAL isotropic remesh
    -> <out_root>/<shape>/level_0_v<N>/{mesh.ply, mesh.orig.ply}

Nothing else is written. The ladder, the 64 sources and the exact distances are then made by
`scripts/tosca/subdivide_mesh/build_l0_v2_parallel.py` (stage / vtp / finalize), which reads
this level 0. `--target` is the number of level-0 vertices wanted after the remesh (TOSCA: about
2M); the densify fraction of the remesh is derived from it.

    python scripts/real_shapes/build_l0_only.py --shape faust0 \
        --processed TrainData/FAUST_r/processed \
        --out_root TrainData/FAUST_r/mesh_multilevel_subset_cascade_ladder_rf_v2
"""
from __future__ import annotations
import argparse, json, os, shutil, sys, time, traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--processed", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--target", type=int, default=2_000_000, help="level-0 vertices after the remesh")
    ap.add_argument("--omega", type=float, default=0.4)
    ap.add_argument("--remesh_iters", type=int, default=3)
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()
    sout = Path(args.out_root) / args.shape
    done = sout / "_l0_build.json"
    if args.skip_existing and done.exists() and json.loads(done.read_text()).get("ok"):
        print(f"[skip] {args.shape}: level 0 exists"); return 0
    try:
        from GenerateData.tosca_mesh.build_l0_v2_lib import load_augmentation_l0
        from GenerateData.tosca_mesh.mesh_levels_lib import remesh_l0_isotropic, save_mesh
        from GenerateData.tosca_mesh.project_levels_onto_L0 import geometric_vertex_normals
        t0 = time.time()
        Vb, Fb, bst = load_augmentation_l0(args.shape, args.processed, target=args.target, omega=args.omega)
        dfrac = max(args.target / len(Vb) - 1.0, 0.0)
        print(f"[l0] {args.shape}: butterfly V={len(Vb):,} (steps {bst['steps']}); remesh densify {dfrac:.3f}", flush=True)
        V0, F0, rst = remesh_l0_isotropic(Vb, Fb, densify_frac=dfrac, iters=args.remesh_iters, verbose=True)
        sout.mkdir(parents=True, exist_ok=True)
        l0 = sout / f"level_0_v{len(V0)}"
        for stale in sout.glob("level_0_v*"):
            if stale != l0 and stale.is_dir():
                shutil.rmtree(stale)
        l0.mkdir(exist_ok=True)
        save_mesh(l0 / "mesh.ply", V0, F0, normals=geometric_vertex_normals(V0, F0))
        save_mesh(l0 / "mesh.orig.ply", Vb, Fb)
        rec = {"shape": args.shape, "ok": True, "l0_dir": l0.name, "l0_verts": int(len(V0)),
               "butterfly": bst, "densify_frac": dfrac, "remesh_stats": rst,
               "target": args.target, "build_s": round(time.time() - t0, 1)}
        done.write_text(json.dumps(rec, indent=1, default=float))
        print(f"[l0] {args.shape}: DONE level_0 V={len(V0):,} in {rec['build_s']} s", flush=True)
        return 0
    except Exception as e:
        print(f"[ERROR] {args.shape}: {e}"); traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

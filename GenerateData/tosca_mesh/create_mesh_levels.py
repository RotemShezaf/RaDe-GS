"""CLI: build the multi-level mesh hierarchy for one or more TOSCA shapes.

Examples
--------
Single shape::

    python -m GenerateData.tosca_mesh.create_mesh_levels --shape cat0 --validate

A list of shapes (one name per line; ``#`` comments allowed)::

    python -m GenerateData.tosca_mesh.create_mesh_levels \
        --shapes_list DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh_shapes.txt

Outputs ``TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>_v<count>/`` with
``mesh.ply``, ``normals.npz``, ``level_map.npz`` + a per-shape ``manifest.json``
(and ``mesh_validation.json`` when ``--validate``).

This is a *thin* driver over ``mesh_levels_lib.process_shape`` /
``mesh_validation.validate_shape``.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh import mesh_validation as mv


def _read_shapes_list(path) -> list:
    out = []
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        # accept either a bare shape name or a "<shape>/..." path; take field 0
        out.append(s.split()[0].split("/")[0])
    # de-dup preserving order
    seen, uniq = set(), []
    for s in out:
        if s not in seen:
            seen.add(s)
            uniq.append(s)
    return uniq


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Build multi-level TOSCA meshes (nested subsets).")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape", type=str, help="Single TOSCA shape name, e.g. cat0")
    g.add_argument("--shapes_list", type=str, help="Text file of shape names (one per line)")
    p.add_argument("--data_root", type=str, default="TrainData/TOSCA",
                   help="TOSCA base dir (expects processed/<shape>/mesh_*.ply)")
    p.add_argument("--out_root", type=str, default="TrainData/TOSCA/mesh_multilevel",
                   help="Output root for <shape>/level_<N>_v<count>/")
    p.add_argument("--builder", choices=["butterfly", "remesh"], default="butterfly",
                   help="Level builder. 'butterfly' (ACTIVE, default): butterfly "
                        "subdivision + source-only pinning, high family (fine) + low "
                        "family (coarse). 'remesh' (legacy): CGAL remesh + protected "
                        "isotropic remesh.")
    p.add_argument("--omega", type=float, default=0.4,
                   help="Butterfly tension ω for the HIGH family; 0=interpolating, "
                        ">0=smoother+approximating (default 0.4)")
    p.add_argument("--low_omega", type=float, default=0.5,
                   help="Butterfly tension ω for the LOW family (separate from high; "
                        "swept-best balance of low->high similarity + smoothness; default 0.5)")
    p.add_argument("--high_steps", type=int, default=3,
                   help="Butterfly steps for the high family (fine levels; default 3 "
                        "-> 28k,112k,446k,1.78M; with --high_skip 2 the 446k is dropped "
                        "and L0=1.78M is the geodesic reference)")
    p.add_argument("--low_steps", type=int, default=3,
                   help="Butterfly steps for the low family in high+low shapes "
                        "(coarse levels filling BOTH high gaps; default 3 -> 3.4k,13.6k,54k,218k)")
    p.add_argument("--low_only_omega", type=float, default=0.6,
                   help="ω for low-res-only shapes (extra smoothing; default 0.6)")
    p.add_argument("--low_only_steps", type=int, default=5,
                   help="Butterfly steps for LOW-ONLY shapes (no high mesh): the low "
                        "base is subdivided this many times to build the full "
                        "hierarchy incl. the fine geodesic L0 (default 5 -> ~3.48M >1M).")
    p.add_argument("--num_sources", type=int, default=64,
                   help="Number of FPS source vertices pinned in every level (default 64)")
    p.add_argument("--high_skip", type=int, nargs="*", default=[2],
                   help="High-family butterfly step indices to DROP from the saved "
                        "levels (still subdivided through). Default [2] drops the 446k "
                        "level so high family = 28k,112k,1.78M (L0).")
    p.add_argument("--low_skip", type=int, nargs="*", default=[],
                   help="Low-family butterfly step indices to drop from saved levels.")
    p.add_argument("--base_target", type=int, default=mll.DEFAULT_BASE_TARGET,
                   help="Target vertex count for level 0 (default 2,000,000)")
    p.add_argument("--max_verts", type=int, default=mll.DEFAULT_MAX_VERTS,
                   help="Hard cap on level-0 vertices (default 3,300,000)")
    p.add_argument("--targets", type=int, nargs="+", default=list(mll.DEFAULT_TARGETS),
                   help="Vertex-count targets for levels 1..N")
    p.add_argument("--subdiv_scheme", choices=["auto", "butterfly", "sqrt3"], default="auto",
                   help="Subdivision scheme when a base must be built (default auto). Butterfly "
                        "is fine for normal meshes (boundary refines, as expected). Problematic "
                        "(non-manifold/fragmented) meshes auto-switch to sqrt3 + a repair remesh.")
    p.add_argument("--subdiv_steps", type=int, default=None,
                   help="Explicit subdivision steps (overrides target/scheme estimation)")
    p.add_argument("--prefer", choices=["auto", "high", "low"], default="auto",
                   help="Prefer high-res or low-res raw base mesh (default auto)")
    p.add_argument("--remesh_iters", type=int, default=3,
                   help="CGAL isotropic_remeshing iterations (default 3)")
    p.add_argument("--tolerance", type=float, default=0.02,
                   help="Allowed relative deviation from each vertex-count target")
    p.add_argument("--no_keep_largest", action="store_true",
                   help="Disable largest-connected-component cleanup (keep tiny "
                        "decimation island triangles). Default: cleanup ON.")
    p.add_argument("--validate", action="store_true",
                   help="Run the sliver + nesting validation pass after building")
    p.add_argument("--project_onL0", action="store_true",
                   help="PREPROCESS: after building, CASCADE-PROJECT every non-L0 level "
                        "onto the L0 surface (per-chain subdivide+project; see "
                        "project_levels_onto_L0.py). Overwrites each level's "
                        "mesh.ply/normals.npz in place (originals backed up once to "
                        "mesh.orig.ply/normals.orig.npz). L0 is never modified.")
    p.add_argument("--project_onL0_only", action="store_true",
                   help="PREPROCESS-ONLY: skip building; run the on-L0 cascade projection "
                        "on the EXISTING mesh_multilevel/<shape>/ tree(s). Idempotent "
                        "(reads the backup original as input).")
    p.add_argument("--project_K", type=int, default=48,
                   help="Candidate L0 faces for the normal-consistent re-projection "
                        "of opposite-sheet vertices (default 48)")
    p.add_argument("--project_mode", choices=["edge_flip", "snap_only"], default="edge_flip",
                   help="on-L0 projection mode: 'snap_only' (keep F, winding preserved) "
                        "or 'edge_flip' (repair folds by edge-flips; can break winding). "
                        "Default edge_flip.")
    p.add_argument("--overwrite", action="store_true", help="Rebuild even if manifest exists")
    p.add_argument("--dry_run", action="store_true", help="List planned work and exit")
    p.add_argument("--quiet", action="store_true")
    return p


def main(argv=None) -> int:
    args = build_argparser().parse_args(argv)
    verbose = not args.quiet
    shapes = [args.shape] if args.shape else _read_shapes_list(args.shapes_list)

    if args.project_onL0 and args.project_onL0_only:
        print("[ERROR] use either --project_onL0 (build then project) OR "
              "--project_onL0_only (project existing), not both.")
        return 2

    if args.dry_run:
        mode = ("project-only (no build)" if args.project_onL0_only
                else ("build + project-onL0" if args.project_onL0 else "build"))
        print(f"[dry-run] mode={mode}")
        print(f"[dry-run] {len(shapes)} shape(s): {shapes}")
        print(f"[dry-run] data_root={args.data_root} out_root={args.out_root}")
        print(f"[dry-run] base_target={args.base_target:,} cap={args.max_verts:,} "
              f"targets={args.targets} scheme={args.subdiv_scheme} steps={args.subdiv_steps}")
        for s in shapes:
            try:
                cands = mll.list_shape_meshes(s, args.data_root)
                names = ", ".join(f"{c['path'].name}({c['n_verts']:,})" for c in cands) or "<none>"
                print(f"  {s}: {names}")
            except Exception as e:  # pragma: no cover
                print(f"  {s}: ERROR {e}")
        return 0

    n_ok, n_fail = 0, 0
    for s in shapes:
        try:
            if not args.project_onL0_only:
                mll.process_shape(
                    s, args.data_root, args.out_root,
                    base_target=args.base_target, max_verts=args.max_verts,
                    targets=tuple(args.targets), scheme=args.subdiv_scheme,
                    steps=args.subdiv_steps, prefer=args.prefer,
                    remesh_iters=args.remesh_iters, tol=args.tolerance,
                    keep_largest=not args.no_keep_largest,
                    builder=args.builder, omega=args.omega, low_omega=args.low_omega,
                    high_steps=args.high_steps, low_steps=args.low_steps,
                    low_only_omega=args.low_only_omega, low_only_steps=args.low_only_steps,
                    num_sources=args.num_sources,
                    high_skip=tuple(args.high_skip), low_skip=tuple(args.low_skip),
                    overwrite=args.overwrite, verbose=verbose)
                if args.validate:
                    rep = mv.validate_shape(Path(args.out_root) / s, verbose=verbose)
                    if not rep["ok"]:
                        print(f"[WARN] {s}: validation flagged issues "
                              f"(surface_ok={rep['surface_ok']} "
                              f"sources_exact_ok={rep['sources_exact_ok']})")
            if args.project_onL0 or args.project_onL0_only:
                # Cascade-project every non-L0 level onto the L0 surface (preprocess).
                from GenerateData.tosca_mesh.project_levels_onto_L0 import (
                    project_shape_onto_L0)
                project_shape_onto_L0(Path(args.out_root) / s, K=args.project_K,
                                      mode=args.project_mode, verbose=verbose)
            n_ok += 1
        except Exception as e:
            n_fail += 1
            print(f"[ERROR] {s}: {e}")
            traceback.print_exc()
    print(f"\n[summary] ok={n_ok} fail={n_fail} / {len(shapes)}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

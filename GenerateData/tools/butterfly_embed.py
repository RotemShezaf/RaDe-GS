#!/usr/bin/env python3
"""Butterfly-subdivision Gaussian embedding (``--embed_method butterfly``).

Alternative to the CGAL isotropic protected-remesh in ``protected_remesh_embedded.py``.
Produces a SCHEMA-IDENTICAL ``geodesic_mesh_data.npz`` (vertices f64, faces i32,
gaussian_vertex_indices i64, main_component_vertex_mask bool) + ``geodesic_mesh.ply``
so the dispatch / validation / geodesic stages are unchanged.

Algorithm (see plans/plan_butterfly_embed_tosca_2026-06-24.md):
  base = processed/<shape>/mesh_<res>_*.ply (un-subdivided, ~28k V)
  max_steps = butterfly steps of the GT mesh (3, or 4 for wolf), from the sweep path.
  L0       = butterfly_subdivide(base, max_steps,             omega=0)   # GT surface
  embed_lvl= butterfly_subdivide(base, max_steps-embed_before, omega=0)  # e.g. butterfly_2
  1. Embed the Gaussian centres into embed_lvl with the EXISTING embed
     (embed_gaussians_in_mesh) → (V_e, F_e, gaussian_vertex_indices).
  2. Final `embed_before` butterfly steps with the Gaussian indices PINNED
     (_butterfly_family_pinned) → originals (incl. Gaussians) byte-exact.
  3. Project the NEW (post-embed) midpoints onto the L0 surface (CGAL barycentric).
     embed_lvl verts ⊂ L0 and Gaussians are surface-projected, so only the new
     midpoints (mostly near Gaussians) move.
  4. Save + stats (slivers / holes / CC / Hausdorff-vs-L0 / Gaussian-pin integrity).

ω=0 (classical interpolatory butterfly) matches the GT construction
(create_synthetic_colmap_dataset_from_mesh_tosca.py default butterfly_omega=0.0) and
preserves input vertices as LEADING rows, so the embed_lvl/Gaussian indices stay valid
through the final subdivision.
"""
from __future__ import annotations
import argparse, json, re, sys, time
from pathlib import Path
import numpy as np

_PR = Path(__file__).resolve().parent.parent.parent
if str(_PR) not in sys.path:
    sys.path.insert(0, str(_PR))

from GenerateData.utils.mesh_subdivision import butterfly_subdivide
from GenerateData.tosca_mesh.mesh_levels_lib import _butterfly_family_pinned
from GenerateData.compute_gaussian_geodesic_distances_tosca import embed_gaussians_in_mesh
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal,
)
from GenerateData.utils.load_utils import load_gaussian_data_cpu
# reuse the isotropic tool's stat helpers so reports are comparable
from GenerateData.tools.protected_remesh_embedded import (
    sliver_stats, hausdorff_report, _count_boundary_holes, fmt,
)
import trimesh

_SUBDIV_RE = re.compile(r"subdivide_butterfly_(\d+)")


def _resolve_context(in_dir: Path):
    """From .../ncc_3d_texture/<shape>/<subdiv>/light_0/<sweep>/geodesic_distance/embedded_mesh
    derive (shape, max_steps, base_mesh_path, sweep_output_dir)."""
    parts = in_dir.resolve().parts
    i = parts.index("ncc_3d_texture")
    shape = parts[i + 1]
    subdiv = parts[i + 2]
    m = _SUBDIV_RE.search(subdiv)
    if not m:
        raise ValueError(f"cannot parse butterfly steps from '{subdiv}'")
    max_steps = int(m.group(1))
    sweep_dir = Path(*parts[: i + 5])          # .../light_0/<sweep>
    data_root = _PR / "TrainData/TOSCA/processed"
    shape_dir = data_root / shape
    cands = sorted(p for p in shape_dir.glob("mesh_high_res_*.ply") if "_subdivide_" not in p.name)
    if not cands:
        raise FileNotFoundError(f"no base mesh under {shape_dir} (mesh_high_res_*.ply)")
    return shape, max_steps, cands[0], sweep_dir


def _project_to_surface(query: np.ndarray, V0: np.ndarray, F0: np.ndarray) -> np.ndarray:
    """Closest on-surface point on (V0,F0) for each query vertex (CGAL barycentric)."""
    fv, bary = find_closest_mesh_faces_barycentric_cgal(
        gaussian_centers=query.astype(np.float64),
        mesh_vertices=V0.astype(np.float64), mesh_faces=F0, return_distances=False,
    )
    return (bary[:, 0:1] * V0[fv[:, 0]] + bary[:, 1:2] * V0[fv[:, 1]]
            + bary[:, 2:3] * V0[fv[:, 2]])


def run_butterfly_embed(in_dir: Path, out_dir: Path, embed_before: int = 1,
                        omega: float = 0.0, max_vertices: int | None = None,
                        project: bool = True, hausdorff_samples: int = 200_000,
                        verbose: bool = True) -> dict:
    t_all = time.time()
    shape, detected_steps, base_path, sweep_dir = _resolve_context(in_dir)

    bm = trimesh.load(str(base_path), process=False)
    bV = np.asarray(bm.vertices, np.float64); bF = np.asarray(bm.faces, np.int64)
    print(f"[butterfly] shape={shape} detected_steps={detected_steps} base={base_path.name} "
          f"V={len(bV):,} F={len(bF):,}")

    g = load_gaussian_data_cpu(sweep_dir)
    gpos = np.asarray(g.get_xyz(), np.float64)
    print(f"[gaussians] {len(gpos):,} centres from {sweep_dir}")

    # Auto-cap the max butterfly level to the vertex budget (V≈base·4^k; final adds
    # ~4^embed_before·n_gauss).  butterfly_N for N>3 (e.g. wolf) blows the 3.3M cap, so
    # pick the largest feasible level — same target resolution as the isotropic remesh.
    max_steps = detected_steps
    if max_vertices is not None:
        budget = max_vertices - (4 ** embed_before) * len(gpos)
        while max_steps > embed_before and len(bV) * (4 ** max_steps) > budget:
            max_steps -= 1
        if max_steps < detected_steps:
            print(f"[budget] capped max level {detected_steps}→{max_steps} "
                  f"(est V={len(bV)*4**detected_steps:,} > budget {budget:,})")
    embed_steps = max_steps - embed_before
    if embed_steps < 0:
        raise ValueError(f"embed_before={embed_before} > max_steps={max_steps}")
    print(f"[levels] max_steps={max_steps} embed_before={embed_before} (embed at level {embed_steps})")

    print(f"[L0] butterfly_subdivide(base, {max_steps}, omega=0) ...")
    L0_V, L0_F = butterfly_subdivide(bV, bF, max_steps, omega=0.0)
    L0_V = np.asarray(L0_V, np.float64); L0_F = np.asarray(L0_F, np.int64)
    print(f"  L0  V={len(L0_V):,} F={len(L0_F):,}")

    if embed_steps == 0:
        eV, eF = bV, bF
    else:
        eV, eF = butterfly_subdivide(bV, bF, embed_steps, omega=0.0)
        eV = np.asarray(eV, np.float64); eF = np.asarray(eF, np.int64)
    print(f"[embed-level] V={len(eV):,} F={len(eF):,}")

    print("[embed] embed_gaussians_in_mesh (existing pipeline embed) ...")
    V_e, F_e, gauss_idx = embed_gaussians_in_mesh(
        eV, eF, gpos, use_curvature_projection=True, verbose=verbose, backend="cgal")
    V_e = np.asarray(V_e, np.float64); F_e = np.asarray(F_e, np.int64)
    gauss_idx = np.asarray(gauss_idx, np.int64)
    n_embed_verts = len(V_e)
    gpin = V_e[gauss_idx].copy()
    print(f"  embedded mesh V={n_embed_verts:,} F={len(F_e):,} gaussians={len(gauss_idx):,}")

    print(f"[final-subdiv] {embed_before} butterfly step(s), Gaussian indices PINNED ...")
    fam = _butterfly_family_pinned(V_e, F_e, embed_before, omega, gauss_idx, gpin)
    V_out, F_out = fam[-1]
    V_out = np.asarray(V_out, np.float64); F_out = np.asarray(F_out, np.int64)
    print(f"  V={len(V_out):,} F={len(F_out):,}")
    if max_vertices is not None and len(V_out) > max_vertices:
        raise SystemExit(f"[fatal] V_out={len(V_out):,} > max_vertices={max_vertices:,}")

    # project ONLY the new (post-embed) midpoints back onto L0; originals (incl.
    # Gaussians, which are leading rows) already lie on L0.
    if project and len(V_out) > n_embed_verts:
        new_idx = np.arange(n_embed_verts, len(V_out))
        print(f"[project] {len(new_idx):,} new midpoints → L0 surface (CGAL) ...")
        t0 = time.time()
        V_out[new_idx] = _project_to_surface(V_out[new_idx], L0_V, L0_F)
        print(f"  done in {time.time()-t0:.1f}s")
    # re-pin Gaussians byte-exact (defensive; they are not in new_idx)
    V_out[gauss_idx] = gpin

    # Gaussian-pin integrity (hard correctness check)
    pin_err = float(np.abs(V_out[gauss_idx] - gpin).max()) if len(gauss_idx) else 0.0

    tm = trimesh.Trimesh(vertices=V_out, faces=F_out, process=False)
    comps = trimesh.graph.connected_components(tm.edges_unique)
    main_mask = np.zeros(len(V_out), bool)
    main_mask[max(comps, key=len)] = True

    s_in = sliver_stats(V_e, F_e, "EMBED-LEVEL")
    s_out = sliver_stats(V_out, F_out, "BUTTERFLY")
    haus = hausdorff_report(L0_V, L0_F, V_out, sample=hausdorff_samples,
                            target_edge=float(np.median(tm.edges_unique_length)))

    out_dir.mkdir(parents=True, exist_ok=True)
    trimesh.Trimesh(vertices=V_out, faces=F_out, process=False).export(out_dir / "geodesic_mesh.ply")
    np.savez_compressed(out_dir / "geodesic_mesh_data.npz",
                        vertices=V_out.astype(np.float64), faces=F_out.astype(np.int32),
                        gaussian_vertex_indices=gauss_idx, main_component_vertex_mask=main_mask)
    stats = {
        "method": "butterfly", "shape": shape, "embed_before": embed_before,
        "omega": omega, "max_steps": max_steps, "detected_steps": detected_steps,
        "before": s_in, "after": s_out,
        "V_in_embed": int(n_embed_verts), "V_out": int(len(V_out)), "F_out": int(len(F_out)),
        "n_gaussians": int(len(gauss_idx)),
        "n_components": int(len(comps)),
        "n_gaussians_in_main_component": int(main_mask[gauss_idx].sum()),
        "num_holes": int(_count_boundary_holes(F_out)),
        "num_holes_L0": int(_count_boundary_holes(L0_F)),
        "gaussian_pin_max_err": pin_err,
        "hausdorff": haus,
        "elapsed_s": round(time.time() - t_all, 1),
    }
    (out_dir / "butterfly_embed_stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[done] V_out={len(V_out):,} pin_err={pin_err:.2e} "
          f"haus/diag={haus['max']/haus['diag']:.2e} holes={stats['num_holes']}(L0={stats['num_holes_L0']}) "
          f"in {stats['elapsed_s']}s")
    if pin_err > 0:
        print(f"  WARNING: gaussian_pin_max_err={pin_err:.3e} (expected 0) — Gaussians moved!", file=sys.stderr)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dir", type=Path, required=True,
                    help="existing embedded_mesh dir (used only to resolve shape/steps/sweep)")
    ap.add_argument("--out_dir", type=Path, required=True)
    ap.add_argument("--embed_before", type=int, default=1, choices=[1, 2])
    ap.add_argument("--omega", type=float, default=0.0)
    ap.add_argument("--max_vertices", type=int, default=None)
    ap.add_argument("--no_project", action="store_true")
    ap.add_argument("--hausdorff_samples", type=int, default=200_000)
    args = ap.parse_args()
    run_butterfly_embed(args.in_dir, args.out_dir, embed_before=args.embed_before,
                        omega=args.omega, max_vertices=args.max_vertices,
                        project=not args.no_project, hausdorff_samples=args.hausdorff_samples)


if __name__ == "__main__":
    sys.exit(main())

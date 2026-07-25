#!/usr/bin/env python3
"""
Compute GT geodesic distances on the reconstructed (embedded) mesh for a
single TOSCA output directory.

MOTIVATION
----------
The existing gt_geodesic.npz was computed on the GT TOSCA mesh.  This script
re-computes geodesic distances on the *reconstructed* mesh stored in
  geodesic_distance/embedded_mesh/geodesic_mesh_data.npz
using the SAME sources as the existing gt_geodesic.npz (source_positions).

PROJECTION
----------
Each source position (from gt_geodesic.npz) is projected onto the main
connected component of the reconstructed mesh via CGAL AABB tree.  If the
largest barycentric coordinate of the projection exceeds --snap_threshold
(default 0.97), the source is snapped to that vertex.  Otherwise the vertex
with the highest barycentric weight is used (nearest-vertex approximation,
accurate on dense meshes).

PARALLELISM
-----------
With --n_jobs N, sources are processed in parallel across N worker processes
using joblib loky (spawn-based, fork-safe).  Each worker receives a copy of
the mesh and computes one source independently.  Recommended: set N ≤ number
of allocated CPUs.  For MMP on 2M-vertex meshes each source takes ~20-60 min;
for FMM it takes seconds.

OUTPUT
------
  {gaussian_output}/geodesic_distance/gt_partial_recon/sources_batch_N_S_E.npz
  {gaussian_output}/geodesic_distance/gt_geodesic_recon.npz   (after merge)

USAGE
-----
  # All sources, sequential:
  python GenerateData/compute_gt_geodesic_recon_mesh.py \\
      --gaussian_output /path/to/sweep_uXX

  # All sources, parallel (16 workers):
  python GenerateData/compute_gt_geodesic_recon_mesh.py \\
      --gaussian_output /path/to/sweep_uXX --n_jobs 16

  # Fast approximation with FMM:
  python GenerateData/compute_gt_geodesic_recon_mesh.py \\
      --gaussian_output /path/to/sweep_uXX --geodesic_method fmm --n_jobs 16

  # Single source (for manual SLURM array dispatch):
  python GenerateData/compute_gt_geodesic_recon_mesh.py \\
      --gaussian_output /path/to/sweep_uXX --source_idx 0

  # Merge existing partials only:
  python GenerateData/compute_gt_geodesic_recon_mesh.py \\
      --gaussian_output /path/to/sweep_uXX --merge_only
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

project_root = Path(__file__).resolve().parent.parent
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))


# ---------------------------------------------------------------------------
# Main-component mesh extraction
# ---------------------------------------------------------------------------

def extract_main_component(
    vertices: np.ndarray,
    faces: np.ndarray,
    main_component_vertex_mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (mc_vertices, mc_faces, old_to_new_vi).

    old_to_new_vi[i] == -1 for vertices outside the main component.
    """
    mc_vi = np.where(main_component_vertex_mask)[0]
    old_to_new = np.full(len(vertices), -1, dtype=np.int64)
    old_to_new[mc_vi] = np.arange(len(mc_vi), dtype=np.int64)

    mc_vertices = vertices[mc_vi]
    mc_face_mask = main_component_vertex_mask[faces].all(axis=1)
    mc_faces = old_to_new[faces[mc_face_mask]].astype(np.int32)

    print(f"  Main component: {len(mc_vi):,} / {len(vertices):,} vertices, "
          f"{mc_face_mask.sum():,} / {len(faces):,} faces")
    return mc_vertices, mc_faces, old_to_new


# ---------------------------------------------------------------------------
# CGAL closest-face projection + barycentric coordinates
# ---------------------------------------------------------------------------

def _bary_from_proj(
    points: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
) -> np.ndarray:
    """Return (N, 3) clamped+normalised barycentric coords."""
    AB, AC, AP = B - A, C - A, points - A
    d00 = (AB * AB).sum(1);  d01 = (AB * AC).sum(1);  d11 = (AC * AC).sum(1)
    d20 = (AP * AB).sum(1);  d21 = (AP * AC).sum(1)
    denom = np.where(np.abs(d00 * d11 - d01**2) > 1e-14,
                     d00 * d11 - d01**2, 1e-14)
    v = (d11 * d20 - d01 * d21) / denom
    w = (d00 * d21 - d01 * d20) / denom
    bary = np.clip(np.stack([1.0 - v - w, v, w], axis=1), 0.0, None)
    bary /= np.maximum(bary.sum(axis=1, keepdims=True), 1e-12)
    return bary


def project_sources_cgal(
    source_positions: np.ndarray,
    mc_vertices: np.ndarray,
    mc_faces: np.ndarray,
    snap_threshold: float = 0.97,
) -> np.ndarray:
    """Project source positions onto the main-component mesh via CGAL AABB tree.

    Returns source_vert_indices (S,): vertex index in mc_mesh for each source.
    Sources with max(bary) >= snap_threshold are snapped to that vertex;
    others use argmax(bary) — the nearest vertex on dense meshes.
    """
    from CGAL.CGAL_Kernel import Point_3
    from CGAL.CGAL_AABB_tree import AABB_tree_Polyhedron_3_Facet_handle
    from GenerateData.tools.protected_remesh_embedded import build_polyhedron

    S = len(source_positions)
    print(f"  [CGAL] Projecting {S} sources onto "
          f"{len(mc_faces):,}-face main-component mesh ...")

    P = build_polyhedron(mc_vertices.astype(np.float64), mc_faces)
    pos_to_idx: dict[tuple, int] = {
        (float(v[0]), float(v[1]), float(v[2])): i
        for i, v in enumerate(mc_vertices)
    }
    tree = AABB_tree_Polyhedron_3_Facet_handle(P.facets())
    tree.accelerate_distance_queries()

    face_vert_cols = np.empty((S, 3), dtype=np.int64)
    proj_pts = np.empty((S, 3), dtype=np.float64)
    for s in range(S):
        q = source_positions[s]
        pt, fh = tree.closest_point_and_primitive(
            Point_3(float(q[0]), float(q[1]), float(q[2]))
        )
        proj_pts[s] = (pt.x(), pt.y(), pt.z())
        he = fh.halfedge()
        for k in range(3):
            p = he.vertex().point()
            face_vert_cols[s, k] = pos_to_idx[(p.x(), p.y(), p.z())]
            he = he.next()

    proj_dist = np.linalg.norm(source_positions.astype(np.float64) - proj_pts, axis=1)
    print(f"    Projection dist: mean={proj_dist.mean():.4f}  "
          f"median={np.median(proj_dist):.4f}  max={proj_dist.max():.4f}")

    bary = _bary_from_proj(
        proj_pts,
        mc_vertices[face_vert_cols[:, 0]],
        mc_vertices[face_vert_cols[:, 1]],
        mc_vertices[face_vert_cols[:, 2]],
    )
    snap_col = np.argmax(bary, axis=1)
    source_vert_indices = face_vert_cols[np.arange(S), snap_col]
    n_snapped = (bary.max(axis=1) >= snap_threshold).sum()
    print(f"    Snapped (max_bary >= {snap_threshold}): {n_snapped}/{S}  "
          f"nearest-vertex fallback: {S - n_snapped}/{S}")
    return source_vert_indices


# ---------------------------------------------------------------------------
# Per-source geodesic worker (called by joblib or sequentially)
# ---------------------------------------------------------------------------

def _geodesic_one_source(
    src_vi: int,
    mc_vertices: np.ndarray,
    mc_faces: np.ndarray,
    method: str,
    per_source_timeout: Optional[int],
) -> np.ndarray:
    """Return (V_mc,) geodesic distances from one source vertex."""
    if method == "fmm":
        from distance.dist import geodesic_via_fmm_vertex_distance
        rows = geodesic_via_fmm_vertex_distance(
            v=mc_vertices, f=mc_faces,
            src_vi=[src_vi], sources_are_disjoint=True,
        )
        return rows[0]
    else:
        from utils.geodesic_utils import compute_exact_geodesic
        rows = compute_exact_geodesic(
            vertices=mc_vertices, faces=mc_faces,
            sources_id=np.array([src_vi], dtype=np.int32),
            sources_are_disjoint=True,
            # Avoid nested subprocess spawning when called from a loky worker
            per_source_timeout=per_source_timeout,
        )
        return rows[0]


def compute_recon_geodesic(
    mc_vertices: np.ndarray,
    mc_faces: np.ndarray,
    source_vert_indices: np.ndarray,
    geodesic_method: str = "mmp",
    n_jobs: int = 1,
    per_source_timeout: Optional[int] = None,
) -> np.ndarray:
    """Return (S, V_mc) geodesic-distance matrix on the main-component mesh.

    Uses joblib loky (spawn-based) when n_jobs > 1, fully sequential otherwise.
    """
    S = len(source_vert_indices)
    V = len(mc_vertices)
    print(f"\n  Computing {geodesic_method.upper()} geodesic: "
          f"{S} sources × {V:,} vertices  (n_jobs={n_jobs}) ...")

    timeout_for_worker = None if n_jobs > 1 else per_source_timeout

    if n_jobs == 1:
        rows = []
        for i, vi in enumerate(source_vert_indices):
            print(f"    source {i+1}/{S} (vi={vi}) ...")
            rows.append(_geodesic_one_source(
                int(vi), mc_vertices, mc_faces, geodesic_method, timeout_for_worker
            ))
        distances = np.stack(rows, axis=0)
    else:
        from joblib import Parallel, delayed
        rows = Parallel(n_jobs=n_jobs, backend="loky", verbose=5)(
            delayed(_geodesic_one_source)(
                int(vi), mc_vertices, mc_faces, geodesic_method, timeout_for_worker
            )
            for vi in source_vert_indices
        )
        distances = np.stack(rows, axis=0)

    inf_frac = np.isinf(distances).mean()
    print(f"    Done. Shape: {distances.shape}  inf_frac: {inf_frac:.4f}")
    return distances


# ---------------------------------------------------------------------------
# Transfer geodesic distances to all Gaussians
# ---------------------------------------------------------------------------

def transfer_to_gaussians(
    mc_distances: np.ndarray,
    gaussian_vertex_indices: np.ndarray,
    old_to_new: np.ndarray,
) -> np.ndarray:
    """Return (S, G) geodesic distances; inf for Gaussians outside main comp."""
    G = len(gaussian_vertex_indices)
    gauss_mc_vi = old_to_new[gaussian_vertex_indices]
    in_mc = gauss_mc_vi >= 0

    geo = np.full((mc_distances.shape[0], G), np.inf, dtype=np.float64)
    geo[:, in_mc] = mc_distances[:, gauss_mc_vi[in_mc]]

    finite = geo[np.isfinite(geo)]
    print(f"  Gaussians in main component: {in_mc.sum()}/{G} ({100*in_mc.mean():.1f}%)")
    if len(finite):
        print(f"  Distance stats (finite):  "
              f"min={finite.min():.4f}  max={finite.max():.4f}  mean={finite.mean():.4f}")
    return geo


# ---------------------------------------------------------------------------
# Partial save + merge
# ---------------------------------------------------------------------------

PARTIAL_SUBDIR = "gt_partial_recon"
MERGED_FILENAME = "gt_geodesic_recon.npz"


def save_partial(
    output_folder: Path,
    batch_idx: int,
    source_indices_in_gt: np.ndarray,
    source_vert_indices: np.ndarray,
    source_positions: np.ndarray,
    source_gaussian_indices: np.ndarray,
    geodesic_distances: np.ndarray,
    gaussian_positions: np.ndarray,
    gauss_vi_mc: np.ndarray,
) -> None:
    partial_dir = output_folder / "geodesic_distance" / PARTIAL_SUBDIR
    partial_dir.mkdir(parents=True, exist_ok=True)
    s0, s1 = int(source_gaussian_indices[0]), int(source_gaussian_indices[-1])
    out = partial_dir / f"sources_batch_{batch_idx}_{s0}_{s1+1}.npz"
    np.savez_compressed(
        out,
        gaussian_positions=gaussian_positions,
        source_indices=source_indices_in_gt,
        source_vert_indices_recon=source_vert_indices,
        source_positions=source_positions,
        source_gaussian_indices=source_gaussian_indices,
        geodesic_distances=geodesic_distances,
        gaussian_vertex_indices_mc=gauss_vi_mc,
    )
    print(f"  Saved: {out}")


def merge_partials(output_folder: Path) -> None:
    """Merge all partial NPZs into gt_geodesic_recon.npz."""
    partial_dir = output_folder / "geodesic_distance" / PARTIAL_SUBDIR
    files = sorted(partial_dir.glob("sources_batch_*.npz"))
    if not files:
        print(f"  No partial files found in {partial_dir}")
        return

    print(f"\n  Merging {len(files)} partial file(s) ...")
    parts: dict[str, list] = {k: [] for k in
        ("gi", "si", "sv", "sp", "dist")}
    gaussian_positions = gauss_vi_mc = None

    for f in files:
        d = np.load(f)
        if gaussian_positions is None:
            gaussian_positions = d["gaussian_positions"]
            gauss_vi_mc = d["gaussian_vertex_indices_mc"]
        parts["gi"].append(d["source_gaussian_indices"])
        parts["si"].append(d["source_indices"])
        parts["sv"].append(d["source_vert_indices_recon"])
        parts["sp"].append(d["source_positions"])
        parts["dist"].append(d["geodesic_distances"])

    gi_all = np.concatenate(parts["gi"])
    _, uniq = np.unique(gi_all, return_index=True)
    uniq = np.sort(uniq)
    order = np.argsort(gi_all[uniq])

    def _sel(key):
        return np.concatenate(parts[key])[uniq][order]

    out = output_folder / "geodesic_distance" / MERGED_FILENAME
    dist_out = _sel("dist")
    np.savez_compressed(
        out,
        gaussian_positions=gaussian_positions,
        source_indices=_sel("si"),
        source_vert_indices_recon=_sel("sv"),
        source_positions=_sel("sp"),
        source_gaussian_indices=_sel("gi"),
        geodesic_distances=dist_out,
        gaussian_vertex_indices_mc=gauss_vi_mc,
    )
    finite = dist_out[np.isfinite(dist_out)]
    print(f"  Merged {len(_sel('gi'))} sources → {out}")
    if len(finite):
        print(f"  Geodesic stats: min={finite.min():.4f}  max={finite.max():.4f}  "
              f"inf_frac={np.isinf(dist_out).mean():.4f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Compute GT geodesic on reconstructed (embedded) TOSCA mesh."
    )
    p.add_argument("--gaussian_output", required=True,
                   help="Path to sweep_uXX output folder.")
    p.add_argument("--snap_threshold", type=float, default=0.97,
                   help="Barycentric threshold to snap source to vertex (default: 0.97).")
    p.add_argument("--geodesic_method", default="mmp", choices=["mmp", "fmm"],
                   help="Geodesic algorithm: mmp=exact MMP, fmm=fast approximation.")
    p.add_argument("--n_jobs", type=int, default=1,
                   help="Parallel workers for source computation (loky, spawn-safe).")
    p.add_argument("--source_idx", type=int, default=None,
                   help="Process only this 0-based source index (single-source mode).")
    p.add_argument("--per_source_timeout", type=int, default=None,
                   help="Per-source MMP timeout seconds (sequential mode only).")
    p.add_argument("--merge_only", action="store_true",
                   help="Skip computation; just merge existing partials.")
    p.add_argument("--force", action="store_true",
                   help="Recompute even if partial already exists.")
    p.add_argument("--dry_run", action="store_true",
                   help="Print info without computing.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output_folder = Path(args.gaussian_output)
    if not output_folder.is_dir():
        print(f"Error: output folder not found: {output_folder}", file=sys.stderr)
        sys.exit(1)

    t0 = datetime.now()
    print(f"\n{'='*80}")
    print(f"GT Geodesic on Reconstructed Mesh")
    print(f"{'='*80}")
    print(f"  Output folder:    {output_folder}")
    print(f"  Snap threshold:   {args.snap_threshold}")
    print(f"  Geodesic method:  {args.geodesic_method}")
    print(f"  n_jobs:           {args.n_jobs}")
    print(f"  Source idx:       {args.source_idx}")
    print(f"  Merge only:       {args.merge_only}")

    if args.merge_only:
        merge_partials(output_folder)
        return

    # ── Load source info from existing GT geodesic ───────────────────────────
    gt_geo_path = output_folder / "geodesic_distance" / "gt_geodesic.npz"
    if not gt_geo_path.exists():
        print(f"Error: gt_geodesic.npz not found: {gt_geo_path}", file=sys.stderr)
        sys.exit(1)

    gt = np.load(str(gt_geo_path))
    all_src_pos   = gt["source_positions"].astype(np.float64)  # (S, 3)
    all_src_gt_vi = gt["source_indices"]                        # (S,) GT mesh vi
    all_src_gi    = gt["source_gaussian_indices"]               # (S,) Gaussian idx
    gaussian_pos  = gt["gaussian_positions"]                    # (G, 3)
    n_sources, n_gaussians = len(all_src_pos), len(gaussian_pos)
    print(f"\n  GT geodesic: {n_sources} sources, {n_gaussians} Gaussians")

    # Select source slice
    if args.source_idx is not None:
        if not (0 <= args.source_idx < n_sources):
            print(f"Error: --source_idx {args.source_idx} out of [0, {n_sources})",
                  file=sys.stderr)
            sys.exit(1)
        sel = [args.source_idx]
    else:
        sel = list(range(n_sources))

    src_pos   = all_src_pos[sel]
    src_gt_vi = all_src_gt_vi[sel]
    src_gi    = all_src_gi[sel]
    print(f"  Processing {len(sel)} source(s)")

    # ── Skip already-computed partials ───────────────────────────────────────
    if not args.force:
        partial_dir = output_folder / "geodesic_distance" / PARTIAL_SUBDIR
        done: set[int] = set()
        if partial_dir.exists():
            for f in partial_dir.glob("sources_batch_*.npz"):
                done.update(np.load(str(f))["source_gaussian_indices"].tolist())
        pending = [i for i in range(len(sel)) if int(src_gi[i]) not in done]
        if len(pending) < len(sel):
            print(f"  Skipping {len(sel) - len(pending)} already-computed source(s).")
        if not pending:
            print("  All sources done.")
            if args.source_idx is None:
                merge_partials(output_folder)
            return
        src_pos   = all_src_pos[[sel[i] for i in pending]]
        src_gt_vi = all_src_gt_vi[[sel[i] for i in pending]]
        src_gi    = all_src_gi[[sel[i] for i in pending]]

    # ── Load reconstructed (embedded) mesh ───────────────────────────────────
    emb_path = (output_folder / "geodesic_distance"
                / "embedded_mesh" / "geodesic_mesh_data.npz")
    if not emb_path.exists():
        print(f"Error: embedded mesh not found: {emb_path}", file=sys.stderr)
        sys.exit(1)

    emb = np.load(str(emb_path))
    vertices             = emb["vertices"].astype(np.float64)
    faces                = emb["faces"].astype(np.int32)
    gauss_vi_orig        = emb["gaussian_vertex_indices"].astype(np.int64)
    main_comp_mask       = emb["main_component_vertex_mask"].astype(bool)
    print(f"\n  Reconstructed mesh: {len(vertices):,} vertices, {len(faces):,} faces")

    # ── Extract main component ────────────────────────────────────────────────
    mc_vertices, mc_faces, old_to_new = extract_main_component(
        vertices, faces, main_comp_mask
    )
    gauss_vi_mc = old_to_new[gauss_vi_orig]  # (G,); -1 = outside main comp

    if args.dry_run:
        print("\n  [DRY RUN] Stopping before computation.")
        return

    # ── Project source positions onto main-component mesh ────────────────────
    src_vert_indices = project_sources_cgal(
        source_positions=src_pos,
        mc_vertices=mc_vertices,
        mc_faces=mc_faces,
        snap_threshold=args.snap_threshold,
    )

    # ── Compute geodesic ──────────────────────────────────────────────────────
    mc_distances = compute_recon_geodesic(
        mc_vertices=mc_vertices,
        mc_faces=mc_faces,
        source_vert_indices=src_vert_indices,
        geodesic_method=args.geodesic_method,
        n_jobs=args.n_jobs,
        per_source_timeout=args.per_source_timeout,
    )

    # ── Transfer to all Gaussians ─────────────────────────────────────────────
    geo_dist = transfer_to_gaussians(mc_distances, gauss_vi_orig, old_to_new)

    # ── Save partial ──────────────────────────────────────────────────────────
    batch_idx = int(src_gi[0]) if args.source_idx is not None else 0
    save_partial(
        output_folder=output_folder,
        batch_idx=batch_idx,
        source_indices_in_gt=src_gt_vi,
        source_vert_indices=src_vert_indices,
        source_positions=src_pos,
        source_gaussian_indices=src_gi,
        geodesic_distances=geo_dist,
        gaussian_positions=gaussian_pos,
        gauss_vi_mc=gauss_vi_mc,
    )

    if args.source_idx is None:
        merge_partials(output_folder)

    elapsed = (datetime.now() - t0).total_seconds()
    print(f"\n  Total elapsed: {elapsed:.1f}s")


if __name__ == "__main__":
    main()

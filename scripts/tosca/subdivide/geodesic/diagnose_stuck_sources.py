#!/usr/bin/env python3
"""Diagnose stuck MMP source vertices.

For a given shape/sweep, reproduces the 64-source FPS selection used by
``GenerateData/compute_gaussian_geodesic_distances_tosca.py`` then partitions
the sources into DONE (a saved partial ``.npz`` exists for that source) and
STUCK (no saved partial; MMP wavefront never terminated).

For each source vertex (both DONE and STUCK) it computes mesh-intrinsic
quality features:

  * 1-ring face areas / min angle (sliver detection: ``min_angle < 1 deg``)
  * incident non-manifold edges
  * boundary vertex flag
  * number of Gaussians snapped to the vertex

It also adds three mesh-wide topology counters that are missing from
``mesh_statistics.json`` today:

  * ``n_non_manifold_edges`` (already present — kept for parity)
  * ``n_boundary_edges``
  * ``n_sliver_faces``

The script writes ``_mmp_logs/diagnose_stuck_<shape>_<sweep>.json`` and
prints a per-source summary table to stdout.

Usage
-----
    python scripts/tosca/subdivide/geodesic/diagnose_stuck_sources.py \\
        --shape wolf0 --bfly 4 --sweep sweep_u8

Run once per stuck shape: wolf0/u8, cat0/u17, david0/u17, dog0/u15.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from utils.misc import fps_gs  # noqa: E402


# --------------------------------------------------------------------------- #
# Path resolution
# --------------------------------------------------------------------------- #


def shape_dir(data_root: Path, shape: str, bfly: int, light: int, sweep: str) -> Path:
    return (
        data_root
        / shape
        / f"high_res_subdivide_butterfly_{bfly}"
        / f"light_{light}"
        / sweep
    )


def embedded_mesh_npz_path(shape_root: Path) -> Path:
    return shape_root / "geodesic_distance" / "embedded_mesh" / "geodesic_mesh_data.npz"


def gt_partial_dir(shape_root: Path) -> Path:
    return shape_root / "geodesic_distance" / "gt_partial"


# --------------------------------------------------------------------------- #
# Mesh diagnostics
# --------------------------------------------------------------------------- #


def _triangle_areas(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(v1 - v0, v2 - v0)
    return 0.5 * np.linalg.norm(n, axis=1)


def _triangle_min_angles_deg(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Return per-face min interior angle in degrees."""
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    a = np.linalg.norm(v1 - v2, axis=1)
    b = np.linalg.norm(v0 - v2, axis=1)
    c = np.linalg.norm(v0 - v1, axis=1)
    # Use law of cosines per vertex; clamp for numerics
    def angle(opp, x, y):
        cos = np.clip((x ** 2 + y ** 2 - opp ** 2) / (2.0 * x * y + 1e-30), -1.0, 1.0)
        return np.degrees(np.arccos(cos))

    A = angle(a, b, c)
    B = angle(b, a, c)
    C = angle(c, a, b)
    return np.min(np.stack([A, B, C], axis=1), axis=1)


def _edge_face_incidence(F: np.ndarray) -> dict:
    """For each undirected edge return list of incident face indices."""
    inc: dict = {}
    for fi, tri in enumerate(F):
        for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
            e = (int(a), int(b)) if a < b else (int(b), int(a))
            inc.setdefault(e, []).append(fi)
    return inc


def _classify_edges(inc: dict) -> tuple[set, set]:
    boundary, non_manifold = set(), set()
    for e, faces in inc.items():
        if len(faces) == 1:
            boundary.add(e)
        elif len(faces) > 2:
            non_manifold.add(e)
    return boundary, non_manifold


def _vertex_face_incidence(F: np.ndarray, n_vtx: int) -> list[list[int]]:
    inc = [[] for _ in range(n_vtx)]
    for fi, tri in enumerate(F):
        for v in tri:
            inc[int(v)].append(fi)
    return inc


# --------------------------------------------------------------------------- #
# Source reproduction
# --------------------------------------------------------------------------- #


def reproduce_fps_sources(
    vertices: np.ndarray,
    gaussian_vertex_indices: np.ndarray,
    main_component_vertex_mask: np.ndarray | None,
    gaussian_mesh_distances: np.ndarray | None,
    num_sources: int,
    max_gauss_mesh_dist_for_source: float | None,
) -> np.ndarray:
    """Reproduce the FPS source selection in ``select_sources_near_gaussians``."""
    cand = gaussian_vertex_indices.astype(np.intp)

    if (
        max_gauss_mesh_dist_for_source is not None
        and gaussian_mesh_distances is not None
    ):
        m = gaussian_mesh_distances <= max_gauss_mesh_dist_for_source
        cand = cand[m]

    if main_component_vertex_mask is not None:
        cand = cand[main_component_vertex_mask[cand]]

    cand = np.unique(cand)
    if len(cand) <= num_sources:
        return cand

    cand_pos = vertices[cand]
    fps_local = fps_gs(
        positions=cand_pos, n=num_sources, attributes=["xyz"], device="cpu"
    )
    return cand[fps_local]


def load_done_source_indices(partial_dir: Path) -> tuple[np.ndarray, list[Path]]:
    done = []
    files = sorted(partial_dir.glob("sources_batch_*.npz"))
    for f in files:
        try:
            with np.load(str(f), allow_pickle=False) as z:
                if "source_indices" not in z:
                    continue
                idx = z["source_indices"]
                geo = z["geodesic_distances"] if "geodesic_distances" in z else None
            # Only count sources whose row is fully finite (no inf)
            if geo is not None and geo.ndim == 2:
                ok = np.isfinite(geo).all(axis=1)
                done.append(np.asarray(idx)[ok])
            else:
                done.append(np.asarray(idx))
        except Exception as exc:  # noqa: BLE001
            print(f"  warn: failed to read {f.name}: {exc}", file=sys.stderr)
    if not done:
        return np.array([], dtype=np.int64), files
    return np.unique(np.concatenate(done).astype(np.int64)), files


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--shape", required=True)
    p.add_argument("--bfly", type=int, required=True)
    p.add_argument("--sweep", required=True, help="e.g. sweep_u8")
    p.add_argument("--light", type=int, default=0)
    p.add_argument(
        "--data_root",
        type=Path,
        default=Path("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"),
    )
    p.add_argument("--num_sources", type=int, default=64)
    p.add_argument(
        "--max_gauss_mesh_dist_for_source",
        type=float,
        default=0.8,
        help="Must match runner setting; default=0.8 (current production).",
    )
    p.add_argument(
        "--sliver_angle_deg", type=float, default=1.0,
        help="Faces with min interior angle below this are sliver-flagged.",
    )
    p.add_argument(
        "--out_dir", type=Path,
        default=Path("_mmp_logs"),
    )
    p.add_argument(
        "--stuck_source_ids", type=int, nargs="*", default=None,
        help="Optional explicit list of stuck source vertex IDs. "
             "Use when FPS reproduction backend differs from production "
             "(CUDA pointnet2 vs CPU fpsample produce different selections).",
    )
    p.add_argument(
        "--skip_fps", action="store_true",
        help="Skip FPS reproduction; only analyse DONE sources (from partials) "
             "and any --stuck_source_ids provided.",
    )
    args = p.parse_args()

    if not args.data_root.is_absolute():
        args.data_root = REPO_ROOT / args.data_root
    if not args.out_dir.is_absolute():
        args.out_dir = REPO_ROOT / args.out_dir

    sroot = shape_dir(args.data_root, args.shape, args.bfly, args.light, args.sweep)
    npz = embedded_mesh_npz_path(sroot)
    if not npz.exists():
        print(f"ERROR: embedded mesh not found: {npz}", file=sys.stderr)
        return 1

    print(f"Shape: {args.shape}  bfly={args.bfly}  sweep={args.sweep}")
    print(f"Loading embedded mesh: {npz}")
    with np.load(str(npz), allow_pickle=False) as z:
        keys = list(z.files)
        V = z["vertices"]
        F = z["faces"].astype(np.int64)
        gauss_vidx = z["gaussian_vertex_indices"].astype(np.int64)
        mcomp = z["main_component_vertex_mask"] if "main_component_vertex_mask" in z else None
        gdist = (
            z["gaussian_to_mesh_distances"] if "gaussian_to_mesh_distances" in z else None
        )
    print(f"  npz keys: {keys}")
    print(f"  V={len(V):,}  F={len(F):,}  gaussians={len(gauss_vidx):,}")
    if mcomp is not None:
        print(f"  main_component mask: {int(mcomp.sum()):,}/{len(mcomp):,} vertices")

    # ── Reproduce FPS source selection ────────────────────────────────
    if args.skip_fps:
        print("\nSkipping FPS reproduction (--skip_fps).")
        fps_sources = np.array([], dtype=np.int64)
    else:
        print(f"\nReproducing FPS ({args.num_sources} sources) ...")
        fps_sources = reproduce_fps_sources(
            V, gauss_vidx, mcomp, gdist,
            num_sources=args.num_sources,
            max_gauss_mesh_dist_for_source=args.max_gauss_mesh_dist_for_source,
        )
        print(f"  Selected {len(fps_sources)} source vertices.")

    # ── Load DONE source set ─────────────────────────────────────────
    pdir = gt_partial_dir(sroot)
    print(f"\nReading saved partials: {pdir}")
    done_set, files = load_done_source_indices(pdir)
    print(f"  Found {len(files)} partial files; {len(done_set)} DONE source vertices.")

    # Merge sources to analyse: union of FPS (if any), DONE, and explicit stuck list.
    explicit_stuck = (
        np.asarray(args.stuck_source_ids, dtype=np.int64)
        if args.stuck_source_ids else np.array([], dtype=np.int64)
    )
    all_sources = np.unique(
        np.concatenate([fps_sources, done_set, explicit_stuck]).astype(np.int64)
    )

    # Detect FPS reproduction quality
    if len(fps_sources) > 0 and len(done_set) > 0:
        fps_overlap = int(np.isin(done_set, fps_sources).sum())
        if fps_overlap == 0:
            print(
                "  WARN: 0/{} DONE sources overlap with FPS reproduction. "
                "Likely production used CUDA pointnet2 (different from CPU "
                "fpsample). Re-run on GPU node, or pass --stuck_source_ids."
                .format(len(done_set))
            )
        else:
            print(f"  FPS-vs-DONE overlap: {fps_overlap}/{len(done_set)}")

    # Status assignment:
    #   DONE  if vertex appears in any saved partial with finite distances
    #   STUCK if explicitly listed via --stuck_source_ids OR (in fps_sources and not DONE)
    done_lookup = set(int(x) for x in done_set.tolist())
    stuck_lookup = set(int(x) for x in explicit_stuck.tolist())
    fps_lookup = set(int(x) for x in fps_sources.tolist())

    def _status(v: int) -> str:
        if v in done_lookup:
            return "DONE"
        if v in stuck_lookup:
            return "STUCK"
        if v in fps_lookup:
            return "STUCK?"  # FPS-derived but unverified
        return "OTHER"

    print(
        f"  Sources to analyse: {len(all_sources)} "
        f"(DONE={len(done_lookup)}, explicit STUCK={len(stuck_lookup)}, "
        f"FPS-derived={len(fps_lookup)})"
    )

    # ── Mesh-wide topology counts ────────────────────────────────────
    print("\nComputing mesh-wide topology ...")
    inc = _edge_face_incidence(F)
    boundary_edges, nm_edges = _classify_edges(inc)
    areas = _triangle_areas(V, F)
    min_angles = _triangle_min_angles_deg(V, F)
    sliver_mask = min_angles < args.sliver_angle_deg
    print(
        f"  n_boundary_edges={len(boundary_edges):,}  "
        f"n_non_manifold_edges={len(nm_edges):,}  "
        f"n_sliver_faces={int(sliver_mask.sum()):,}  "
        f"(area median={np.median(areas):.3e})"
    )

    # ── Per-source diagnostics ───────────────────────────────────────
    vf = _vertex_face_incidence(F, len(V))
    nm_vertices: set = set()
    for a, b in nm_edges:
        nm_vertices.add(a)
        nm_vertices.add(b)
    bd_vertices: set = set()
    for a, b in boundary_edges:
        bd_vertices.add(a)
        bd_vertices.add(b)

    snap_counts = Counter(int(v) for v in gauss_vidx)

    rows = []
    for src in all_sources:
        s = int(src)
        faces_i = vf[s]
        if faces_i:
            sf_min_angle = float(np.min(min_angles[faces_i]))
            sf_min_area = float(np.min(areas[faces_i]))
            sf_n_sliver = int(np.sum(min_angles[faces_i] < args.sliver_angle_deg))
        else:
            sf_min_angle = sf_min_area = float("nan")
            sf_n_sliver = 0
        rows.append({
            "source_vertex": s,
            "status": _status(s),
            "n_faces": len(faces_i),
            "min_angle_deg": sf_min_angle,
            "min_face_area": sf_min_area,
            "n_sliver_faces_1ring": sf_n_sliver,
            "is_boundary": s in bd_vertices,
            "is_non_manifold": s in nm_vertices,
            "n_gaussians_snapped": int(snap_counts.get(s, 0)),
        })

    # ── Print summary table ──────────────────────────────────────────
    print("\nPer-source summary (STUCK rows first):")
    rows_sorted = sorted(rows, key=lambda r: (r["status"] != "STUCK", r["source_vertex"]))
    hdr = (
        f"{'status':<6}{'vtx':>9}{'nf':>5}{'min_ang':>9}"
        f"{'min_area':>13}{'1ring_sliv':>12}{'bnd':>5}{'nm':>4}{'snap':>6}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in rows_sorted:
        print(
            f"{r['status']:<6}{r['source_vertex']:>9}{r['n_faces']:>5}"
            f"{r['min_angle_deg']:>9.2f}{r['min_face_area']:>13.3e}"
            f"{r['n_sliver_faces_1ring']:>12}{'Y' if r['is_boundary'] else '-':>5}"
            f"{'Y' if r['is_non_manifold'] else '-':>4}"
            f"{r['n_gaussians_snapped']:>6}"
        )

    # ── Aggregate stats for DONE vs STUCK ────────────────────────────
    def _agg(rs):
        if not rs:
            return {}
        return {
            "count": len(rs),
            "pct_with_sliver_in_1ring":
                float(np.mean([r["n_sliver_faces_1ring"] > 0 for r in rs])),
            "pct_boundary": float(np.mean([r["is_boundary"] for r in rs])),
            "pct_non_manifold": float(np.mean([r["is_non_manifold"] for r in rs])),
            "median_min_angle_deg":
                float(np.median([r["min_angle_deg"] for r in rs if np.isfinite(r["min_angle_deg"])])),
            "median_min_face_area":
                float(np.median([r["min_face_area"] for r in rs if np.isfinite(r["min_face_area"])])),
            "median_n_gaussians_snapped":
                float(np.median([r["n_gaussians_snapped"] for r in rs])),
        }

    done_rows = [r for r in rows if r["status"] == "DONE"]
    stuck_rows = [r for r in rows if r["status"] == "STUCK"]
    stuck_q_rows = [r for r in rows if r["status"] == "STUCK?"]
    print("\nAggregates:")
    print(f"  DONE   : {json.dumps(_agg(done_rows), indent=2)}")
    print(f"  STUCK  : {json.dumps(_agg(stuck_rows), indent=2)}")
    print(f"  STUCK? : {json.dumps(_agg(stuck_q_rows), indent=2)}")

    # ── Write JSON ───────────────────────────────────────────────────
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.out_dir / f"diagnose_stuck_{args.shape}_{args.sweep}.json"
    report = {
        "shape": args.shape,
        "bfly": args.bfly,
        "sweep": args.sweep,
        "light": args.light,
        "n_vertices": int(len(V)),
        "n_faces": int(len(F)),
        "n_gaussians": int(len(gauss_vidx)),
        "fps_sources": [int(x) for x in fps_sources.tolist()],
        "done_sources": [int(x) for x in done_set.tolist()],
        "explicit_stuck_sources": [int(x) for x in explicit_stuck.tolist()],
        "all_analysed_sources": [int(x) for x in all_sources.tolist()],
        "mesh_topology": {
            "n_boundary_edges": int(len(boundary_edges)),
            "n_non_manifold_edges": int(len(nm_edges)),
            "n_sliver_faces": int(sliver_mask.sum()),
            "sliver_angle_threshold_deg": args.sliver_angle_deg,
            "median_face_area": float(np.median(areas)),
            "median_min_angle_deg": float(np.median(min_angles)),
        },
        "per_source": rows,
        "aggregates": {
            "done": _agg(done_rows),
            "stuck": _agg(stuck_rows),
            "stuck_q": _agg(stuck_q_rows),
        },
        "max_gauss_mesh_dist_for_source": args.max_gauss_mesh_dist_for_source,
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"\nWrote: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

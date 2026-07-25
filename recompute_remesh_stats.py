#!/usr/bin/env python3
"""Recompute rich quality statistics for all protected-remesh NPZ caches.

For every shape/sweep that has an existing protected_remesh_stats.json this
script:
  1. Loads the (repaired) geodesic_mesh_data.npz.
  2. Computes mesh_quality / gaussian_triangles / gauss_per_face / validation
     stats using the same logic as protected_remesh_embedded.py.
  3. Merges new stats into the existing JSON  **non-destructively** (old fields
     are preserved; new/updated fields are written on top).
  4. Writes the updated JSON back in-place.

Usage
-----
  python recompute_remesh_stats.py [--dry_run] [--shape SHAPE] [--sweep SWEEP]

Options
-------
  --dry_run   Print what would be done; do not modify any files.
  --shape     Process only this shape name (e.g. "horse0").
  --sweep     Process only this sweep name (e.g. "sweep_u8").
              (--sweep requires --shape)
  --validate  After processing, print a validation summary table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import numpy as np
import trimesh

# ── path constants ────────────────────────────────────────────────────────────
DATA_ROOT = Path(
    "/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
)
WOLF0_BFLY_DIR = "high_res_subdivide_butterfly_4"
DEFAULT_BFLY_DIR = "high_res_subdivide_butterfly_3"


# ── quality-stats helpers (identical to protected_remesh_embedded.py) ─────────

def _count_boundary_holes(faces: np.ndarray) -> int:
    """Count interior holes (boundary loops minus outer boundary) in a mesh."""
    if len(faces) == 0:
        return 0
    all_edges = np.vstack([
        np.sort(faces[:, [0, 1]], axis=1),
        np.sort(faces[:, [1, 2]], axis=1),
        np.sort(faces[:, [2, 0]], axis=1),
    ])
    dt = np.dtype([("a", np.int64), ("b", np.int64)])
    s = np.empty(len(all_edges), dtype=dt)
    s["a"] = all_edges[:, 0].astype(np.int64)
    s["b"] = all_edges[:, 1].astype(np.int64)
    _, inv, cnts = np.unique(s, return_inverse=True, return_counts=True)
    be = all_edges[cnts[inv] == 1]
    if len(be) == 0:
        return 0
    adj: dict = defaultdict(set)
    for a, b in be:
        adj[int(a)].add(int(b))
        adj[int(b)].add(int(a))
    visited: set = set()
    n_C = 0
    for node in adj:
        if node not in visited:
            n_C += 1
            q: deque = deque([node])
            while q:
                v = q.popleft()
                if v in visited:
                    continue
                visited.add(v)
                q.extend(nb for nb in adj[v] if nb not in visited)
    n_E, n_V = len(be), len(adj)
    return max(0, (n_E - n_V + n_C) - 1)


def compute_mesh_quality_stats(
    V: np.ndarray,
    F: np.ndarray,
    gauss_idx: np.ndarray,
    main_mask: np.ndarray,
) -> dict:
    """Compute rich quality stats.  Returns dict with 4 sub-dicts."""
    n_V, n_F, n_G = len(V), len(F), len(gauss_idx)
    F32 = F.astype(np.int32)

    # ── triangle quality ────────────────────────────────────────────────────
    v0, v1, v2 = V[F32[:, 0]], V[F32[:, 1]], V[F32[:, 2]]
    d10, d21, d02 = v1 - v0, v2 - v1, v0 - v2
    e0_sq = (d10 * d10).sum(1)
    e1_sq = (d21 * d21).sum(1)
    e2_sq = (d02 * d02).sum(1)
    e0 = np.sqrt(e0_sq); e1 = np.sqrt(e1_sq); e2 = np.sqrt(e2_sq)
    ar = np.maximum(np.maximum(e0, e1), e2) / np.maximum(
        np.minimum(np.minimum(e0, e1), e2), 1e-15)
    cos_A = np.clip((e1_sq + e2_sq - e0_sq) / (2 * e1 * e2 + 1e-30), -1, 1)
    cos_B = np.clip((e0_sq + e2_sq - e1_sq) / (2 * e0 * e2 + 1e-30), -1, 1)
    cos_C = np.clip((e0_sq + e1_sq - e2_sq) / (2 * e0 * e1 + 1e-30), -1, 1)
    min_ang = np.degrees(np.arccos(np.maximum(np.maximum(cos_A, cos_B), cos_C)))
    bad = (ar > 2.0) | (min_ang < 20.0)

    # ── edge / area ─────────────────────────────────────────────────────────
    all_e = np.concatenate([e0, e1, e2])
    med_edge = float(np.median(all_e))
    cross = np.cross(v1 - v0, v2 - v0)
    areas = 0.5 * np.linalg.norm(cross, axis=1)
    med_area = float(np.median(areas)) if n_F > 0 else 0.0
    n_large_10x = int((areas > 10 * med_area).sum()) if med_area > 0 else 0

    # ── topology ────────────────────────────────────────────────────────────
    n_holes = _count_boundary_holes(F32)

    # ── gaussian-touching faces ─────────────────────────────────────────────
    is_gv = np.zeros(n_V, dtype=bool)
    if n_G > 0:
        is_gv[gauss_idx] = True
    gf_mask = is_gv[F32[:, 0]] | is_gv[F32[:, 1]] | is_gv[F32[:, 2]]
    n_gf = int(gf_mask.sum())
    g_ar = ar[gf_mask]; g_ang = min_ang[gf_mask]
    g_bad = (g_ar > 2.0) | (g_ang < 20.0)

    # ── gaussians per face (vectorised) ────────────────────────────────────
    gcpv = (np.bincount(gauss_idx.astype(np.intp), minlength=n_V)
            if n_G > 0 else np.zeros(n_V, np.int32))
    gpf = gcpv[F32[:, 0]] + gcpv[F32[:, 1]] + gcpv[F32[:, 2]]
    occ = gpf[gpf > 0]

    # ── validation ──────────────────────────────────────────────────────────
    n_in = (int(main_mask[gauss_idx].sum())
            if (n_G > 0 and len(main_mask) == n_V) else n_G)
    n_out = n_G - n_in
    idx_ok = bool(int(gauss_idx.max()) < n_V) if n_G > 0 else True
    pos_finite = bool(np.isfinite(V[gauss_idx]).all()) if n_G > 0 else True

    def p(x: int) -> float:
        return round(100.0 * x / n_F, 3) if n_F > 0 else 0.0

    return {
        "mesh_quality": {
            "pct_bad":            round(float(bad.mean() * 100), 3) if n_F > 0 else 0.0,
            "pct_angle_lt20":     p(int((min_ang < 20).sum())),
            "pct_angle_lt5":      p(int((min_ang <  5).sum())),
            "pct_angle_lt1":      p(int((min_ang <  1).sum())),
            "worst_ar":           round(float(ar.max()), 3) if n_F > 0 else 0.0,
            "median_ar":          round(float(np.median(ar)), 4) if n_F > 0 else 0.0,
            "p95_ar":             round(float(np.percentile(ar, 95)), 3) if n_F > 0 else 0.0,
            "median_min_angle":   round(float(np.median(min_ang)), 2) if n_F > 0 else 0.0,
            "n_holes":            n_holes,
            "median_edge":        round(med_edge, 6),
            "n_large_10x_area":   n_large_10x,
            "pct_large_10x_area": p(n_large_10x),
        },
        "gaussian_triangles": {
            "n_gauss_faces":          n_gf,
            "pct_gauss_bad":          round(float(g_bad.mean() * 100), 3) if n_gf > 0 else 0.0,
            "worst_gauss_ar":         round(float(g_ar.max()), 3) if n_gf > 0 else 0.0,
            "median_gauss_min_angle": round(float(np.median(g_ang)), 2) if n_gf > 0 else 0.0,
            "p1_gauss_min_angle":     round(float(np.percentile(g_ang, 1)), 2) if n_gf > 0 else 0.0,
            "n_gauss_sliver":         int((g_ang < 1.0).sum()) if n_gf > 0 else 0,
        },
        "gauss_per_face": {
            "pct_0":             p(int((gpf == 0).sum())),
            "pct_1":             p(int((gpf == 1).sum())),
            "mean_per_occupied": round(float(occ.mean()), 4) if len(occ) > 0 else 0.0,
            "max":               int(gpf.max()) if n_F > 0 else 0,
        },
        "validation": {
            "all_gaussians_in_main":    n_out == 0,
            "n_gaussians_in_main":      n_in,
            "n_gaussians_outside_main": n_out,
            "gauss_indices_in_bounds":  idx_ok,
            "gauss_positions_finite":   pos_finite,
        },
    }


# ── filesystem helpers ────────────────────────────────────────────────────────

def bfly_dir(shape: str) -> str:
    return WOLF0_BFLY_DIR if shape == "wolf0" else DEFAULT_BFLY_DIR


def embedded_mesh_dir(shape: str, sweep: str) -> Path:
    return (DATA_ROOT / shape / bfly_dir(shape) / "light_0" / sweep
            / "geodesic_distance" / "embedded_mesh")


def find_all_stats_jsons() -> list[Path]:
    """Return all protected_remesh_stats.json paths under DATA_ROOT."""
    return sorted(DATA_ROOT.glob(
        "*/high_res_subdivide_butterfly_*/light_0/sweep_u*/geodesic_distance/"
        "embedded_mesh/protected_remesh_stats.json"
    ))


# ── per-shape processing ──────────────────────────────────────────────────────

def process_one(stats_json: Path, *, dry_run: bool = False) -> str:
    """Load NPZ, compute quality stats, merge into existing JSON.

    Returns one of: 'updated' | 'no_npz' | 'error'
    """
    emb_dir = stats_json.parent
    npz_path = emb_dir / "geodesic_mesh_data.npz"

    if not npz_path.exists():
        print(f"  [SKIP] no NPZ: {npz_path}")
        return "no_npz"

    # Derive shape/sweep label from path
    parts = stats_json.parts
    try:
        shape = parts[parts.index("ncc_3d_texture") + 1]
        sweep = [p for p in parts if p.startswith("sweep_u")][0]
        label = f"{shape}/{sweep}"
    except (ValueError, IndexError):
        label = str(stats_json)

    try:
        t0 = time.time()
        print(f"  [load] {label} …", end="", flush=True)
        d = np.load(npz_path, allow_pickle=True)
        V = np.asarray(d["vertices"], dtype=np.float64)
        F = np.asarray(d["faces"], dtype=np.int32)
        gauss_idx = np.asarray(d["gaussian_vertex_indices"], dtype=np.int64)
        main_mask = np.asarray(d["main_component_vertex_mask"], dtype=bool)
        print(f" V={len(V):,} F={len(F):,} G={len(gauss_idx):,}", end="", flush=True)

        qstats = compute_mesh_quality_stats(V, F, gauss_idx, main_mask)
        dt = time.time() - t0
        val = qstats["validation"]
        ok_str = "OK" if val["all_gaussians_in_main"] else f"OUTSIDE={val['n_gaussians_outside_main']}"
        print(f"  [{ok_str}] pct_bad={qstats['mesh_quality']['pct_bad']:.2f}%"
              f"  holes={qstats['mesh_quality']['n_holes']}"
              f"  sliver={qstats['gaussian_triangles']['n_gauss_sliver']}"
              f"  {dt:.1f}s")

        if dry_run:
            return "updated"

        existing = json.loads(stats_json.read_text())
        existing.update(qstats)
        stats_json.write_text(json.dumps(existing, indent=2))
        return "updated"

    except Exception as exc:
        print(f"\n  [ERROR] {label}: {exc}")
        return "error"


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry_run", action="store_true",
                    help="Print stats but do not modify any JSON files.")
    ap.add_argument("--shape", default=None, help="Process only this shape.")
    ap.add_argument("--sweep", default=None, help="Process only this sweep (requires --shape).")
    ap.add_argument("--validate", action="store_true",
                    help="After processing, print a compact validation summary.")
    args = ap.parse_args()

    if args.dry_run:
        print("[DRY RUN] stats will be computed but JSONs will not be modified.\n")

    if args.shape and args.sweep:
        emb_dir = embedded_mesh_dir(args.shape, args.sweep)
        stats_jsons = [emb_dir / "protected_remesh_stats.json"]
        stats_jsons = [p for p in stats_jsons if p.exists()]
        if not stats_jsons:
            sys.exit(f"[error] no protected_remesh_stats.json at {emb_dir}")
    elif args.shape:
        stats_jsons = sorted(DATA_ROOT.glob(
            f"{args.shape}/high_res_subdivide_butterfly_*/light_0/sweep_u*/"
            "geodesic_distance/embedded_mesh/protected_remesh_stats.json"
        ))
    else:
        stats_jsons = find_all_stats_jsons()

    if not stats_jsons:
        sys.exit("[error] no protected_remesh_stats.json files found.")

    print(f"[recompute] found {len(stats_jsons)} stats JSONs to process\n")
    results: dict[str, int] = {"updated": 0, "no_npz": 0, "error": 0}
    for sjson in stats_jsons:
        status = process_one(sjson, dry_run=args.dry_run)
        results[status] = results.get(status, 0) + 1

    print(f"\n[done] updated={results['updated']}  no_npz={results['no_npz']}  "
          f"error={results['error']}")

    if args.validate and not args.dry_run:
        print("\n── Validation summary ──────────────────────────────────────────────────────")
        print(f"{'shape/sweep':<28}  {'all_in_main':>11}  {'outside':>8}  "
              f"{'pct_bad%':>8}  {'holes':>5}  {'sliver':>6}")
        print("-" * 78)
        for sjson in stats_jsons:
            try:
                data = json.loads(sjson.read_text())
                val = data.get("validation", {})
                mq = data.get("mesh_quality", {})
                gt = data.get("gaussian_triangles", {})
                parts = sjson.parts
                shape = parts[parts.index("ncc_3d_texture") + 1]
                sweep = [p for p in parts if p.startswith("sweep_u")][0]
                label = f"{shape}/{sweep}"
                ok = val.get("all_gaussians_in_main", "?")
                outside = val.get("n_gaussians_outside_main", "?")
                pct_bad = mq.get("pct_bad", "?")
                holes = mq.get("n_holes", "?")
                sliver = gt.get("n_gauss_sliver", "?")
                flag = "" if ok is True else " *** WARNING ***" if ok is False else ""
                print(f"{label:<28}  {str(ok):>11}  {str(outside):>8}  "
                      f"{str(pct_bad):>8}  {str(holes):>5}  {str(sliver):>6}{flag}")
            except Exception as exc:
                print(f"  [read-error] {sjson}: {exc}")


if __name__ == "__main__":
    main()

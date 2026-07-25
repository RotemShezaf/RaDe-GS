#!/usr/bin/env python3
"""postfix_dup_coord.py — apply ONLY the dup-coord merge + gaussian-kill
fix to an EXISTING Phase B embedded mesh, without re-running CGAL
isotropic remeshing.

Use when:
  - protected_remesh_stats.json reports nightmare worst_ar (>=1e6)
  - re-running Phase B from scratch is expensive and the rest of the
    mesh (already remeshed) is OK

What it does (in place, with .bak_pre_dupfix backups):
  1. Load V, F, gaussian_vertex_indices, main_component_vertex_mask from
     geodesic_mesh_data.npz.
  2. Find coincident vertex groups via rounding to COINCIDENT_TOL=1e-10.
  3. For groups containing a gaussian: kill ALL gaussian-coincident
     vertices in that group (user policy). Non-gaussian groups: just
     merge to canonical (lowest index).
  4. Remap face indices, drop now-degenerate faces.
  5. Recompute mesh-quality stats (worst_ar, angles, holes-ish).
  6. Update gaussian_vertex_indices (drop killed) and main_component
     mask. Verify no gauss position moved (FATAL otherwise).
  7. Write geodesic_mesh_data.npz, geodesic_mesh.ply (trimesh).
  8. Patch protected_remesh_stats.json with new mesh_quality.worst_ar
     and add n_gaussians_killed_dup_coord, n_coincident_vertex_groups,
     n_phantom_faces_dropped.

Exit 0 on success, 1 on error, 6 if post-fix worst_ar still >= 1e6.
"""
from __future__ import annotations
import argparse
import json
import shutil
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

COINCIDENT_TOL = 1e-10
NIGHTMARE_AR = 1e6


def compute_mesh_quality(V: np.ndarray, F: np.ndarray) -> dict:
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    e0 = np.linalg.norm(p2 - p1, axis=1)
    e1 = np.linalg.norm(p0 - p2, axis=1)
    e2 = np.linalg.norm(p1 - p0, axis=1)
    edges = np.stack([e0, e1, e2], axis=1)
    longest = edges.max(axis=1)
    shortest = edges.min(axis=1)
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    # Aspect ratio = longest_edge / (2 * sqrt(3) * inradius) where
    # inradius = 2*area/perimeter. Equivalent: longest * perim / (4*sqrt(3)*area).
    perim = edges.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ar = (longest * perim) / (4.0 * np.sqrt(3.0) * area)
        ar = np.where(area > 0, ar, np.inf)
    # Angles (law of cosines)
    a, b, c = e0, e1, e2  # opposite v0,v1,v2
    with np.errstate(divide="ignore", invalid="ignore"):
        cos0 = np.clip((b * b + c * c - a * a) / (2.0 * b * c), -1.0, 1.0)
        cos1 = np.clip((a * a + c * c - b * b) / (2.0 * a * c), -1.0, 1.0)
        cos2 = np.clip((a * a + b * b - c * c) / (2.0 * a * b), -1.0, 1.0)
    angs = np.degrees(np.arccos(np.stack([cos0, cos1, cos2], axis=1)))
    min_ang = angs.min(axis=1)
    finite_ar = ar[np.isfinite(ar)]
    return {
        "worst_ar": float(finite_ar.max()) if len(finite_ar) else float("inf"),
        "median_ar": float(np.median(finite_ar)) if len(finite_ar) else float("nan"),
        "p95_ar": float(np.percentile(finite_ar, 95)) if len(finite_ar) else float("nan"),
        "median_min_angle": float(np.median(min_ang)),
        "pct_angle_lt1": float(100.0 * (min_ang < 1.0).mean()),
        "pct_angle_lt5": float(100.0 * (min_ang < 5.0).mean()),
        "pct_angle_lt20": float(100.0 * (min_ang < 20.0).mean()),
        "pct_bad": float(100.0 * (ar > 5.0).mean()),
        "median_edge": float(np.median(np.concatenate([e0, e1, e2]))),
        "n_zero_area_faces": int((area <= 0).sum()),
        "n_ar_ge_1e6": int((ar >= 1e6).sum()),
    }


def process_one(em_dir: Path, dry_run: bool = False) -> int:
    npz_path = em_dir / "geodesic_mesh_data.npz"
    ply_path = em_dir / "geodesic_mesh.ply"
    stats_path = em_dir / "protected_remesh_stats.json"
    if not npz_path.exists():
        print(f"[ERR] missing {npz_path}", file=sys.stderr)
        return 1
    print(f"\n=== {em_dir} ===")
    t0 = time.time()
    data = np.load(npz_path, allow_pickle=True)
    V = data["vertices"].astype(np.float64)
    F = data["faces"].astype(np.int64)
    gauss_idx_in = data["gaussian_vertex_indices"].astype(np.int64)
    main_mask_in = data["main_component_vertex_mask"] if "main_component_vertex_mask" in data.files else None
    n_v0, n_f0, n_g0 = len(V), len(F), len(gauss_idx_in)
    print(f"  load: V={n_v0:,} F={n_f0:,} gauss={n_g0:,}")

    gauss_pos = V[gauss_idx_in].copy()  # for fatal verification at end

    # ── dup-coord detection ───────────────────────────────────────────
    key = np.round(V / COINCIDENT_TOL).astype(np.int64)
    groups_map: dict[tuple, list] = defaultdict(list)
    for i in range(n_v0):
        groups_map[tuple(key[i].tolist())].append(i)
    dup_groups = [g for g in groups_map.values() if len(g) > 1]
    n_dup_groups = len(dup_groups)
    n_dup_verts = sum(len(g) for g in dup_groups)
    print(f"  dup-coord groups: {n_dup_groups}  (total verts: {n_dup_verts})")
    if n_dup_groups == 0:
        print("  nothing to fix; abort.")
        return 0

    # Which V vertices are gaussian (by index, exact)?
    is_gauss_vert = np.zeros(n_v0, dtype=bool)
    is_gauss_vert[gauss_idx_in] = True

    killed_positions: list[np.ndarray] = []
    remap = np.arange(n_v0, dtype=np.int64)
    for grp in dup_groups:
        canonical = min(grp)
        gauss_vs = [v for v in grp if is_gauss_vert[v]]
        if gauss_vs:
            for gv in gauss_vs:
                killed_positions.append(V[gv].copy())
        for v in grp:
            remap[v] = canonical
    n_killed_via_group = len(killed_positions)
    print(f"  gaussians killed (in dup groups): {n_killed_via_group}")

    # ── remap faces; drop now-degenerate ──────────────────────────────
    F_new = remap[F]
    dup_face = (
        (F_new[:, 0] == F_new[:, 1])
        | (F_new[:, 1] == F_new[:, 2])
        | (F_new[:, 0] == F_new[:, 2])
    )
    n_phantom_faces = int(dup_face.sum())
    F_new = F_new[~dup_face]
    print(f"  phantom faces dropped: {n_phantom_faces}  (F now {len(F_new):,})")

    # ── drop killed gaussians from index list ─────────────────────────
    # Kill ALL gauss positions within 1e-9 of any killed position.
    if killed_positions:
        kg = np.stack(killed_positions, axis=0)
        ktree = cKDTree(kg)
        d_g, _ = ktree.query(gauss_pos, k=1)
        kill_mask = d_g < 1e-9
        n_gauss_killed = int(kill_mask.sum())
        gauss_idx_new = gauss_idx_in[~kill_mask]
        gauss_pos_kept = gauss_pos[~kill_mask]
    else:
        n_gauss_killed = 0
        gauss_idx_new = gauss_idx_in.copy()
        gauss_pos_kept = gauss_pos.copy()
    print(f"  total gaussian sources killed: {n_gauss_killed}  (was {n_g0}, now {len(gauss_idx_new)})")

    # ── FATAL: confirm no remaining gauss vertex was relocated ────────
    # gauss_idx_new are still indices into the ORIGINAL V array
    # (we did NOT delete V entries — just merged via remap and dropped
    # gaussians that landed in dup groups). So V[gauss_idx_new] must
    # equal gauss_pos_kept exactly.
    d_check = np.linalg.norm(V[gauss_idx_new] - gauss_pos_kept, axis=1)
    d_max = float(d_check.max()) if len(d_check) else 0.0
    if d_max > 0:
        print(f"  [FATAL] gauss positions moved (max d={d_max:.3e})", file=sys.stderr)
        return 1
    print(f"  gauss-position integrity: max d = {d_max:.3e} (must be 0) ✓")

    # ── recompute mesh quality ────────────────────────────────────────
    mq = compute_mesh_quality(V, F_new)
    print(
        f"  mesh_quality: worst_ar={mq['worst_ar']:.3e}  "
        f"median_min_angle={mq['median_min_angle']:.2f}°  "
        f"pct_lt20={mq['pct_angle_lt20']:.2f}%  "
        f"zero_area={mq['n_zero_area_faces']}  "
        f"AR>=1e6={mq['n_ar_ge_1e6']}"
    )

    if dry_run:
        print("  DRY RUN — nothing written.")
        return 0 if mq["worst_ar"] < NIGHTMARE_AR else 6

    # ── write outputs (with backups) ──────────────────────────────────
    bak_npz = em_dir / "geodesic_mesh_data.npz.bak_pre_dupfix"
    bak_ply = em_dir / "geodesic_mesh.ply.bak_pre_dupfix"
    bak_stats = em_dir / "protected_remesh_stats.json.bak_pre_dupfix"
    if not bak_npz.exists():
        shutil.copy2(npz_path, bak_npz)
    if ply_path.exists() and not bak_ply.exists():
        shutil.copy2(ply_path, bak_ply)
    if stats_path.exists() and not bak_stats.exists():
        shutil.copy2(stats_path, bak_stats)

    # NOTE: we keep V unchanged (preserves gauss indices). main_mask
    # also stays valid (still indexed by original V).
    np.savez_compressed(
        npz_path,
        vertices=V.astype(np.float64),
        faces=F_new.astype(np.int32),
        gaussian_vertex_indices=gauss_idx_new.astype(np.int64),
        main_component_vertex_mask=main_mask_in if main_mask_in is not None else np.ones(n_v0, dtype=bool),
    )
    mesh = trimesh.Trimesh(vertices=V, faces=F_new, process=False)
    mesh.export(ply_path)
    print(f"  wrote {npz_path.name} + {ply_path.name}")

    # patch stats json
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
    else:
        stats = {}
    stats.setdefault("mesh_quality", {}).update(mq)
    stats["n_gaussians"] = int(len(gauss_idx_new))
    stats["n_gaussians_killed_dup_coord"] = int(stats.get("n_gaussians_killed_dup_coord", 0)) + n_gauss_killed
    stats["n_coincident_vertex_groups"] = int(stats.get("n_coincident_vertex_groups", 0)) + n_dup_groups
    stats["n_coincident_vertices"] = int(stats.get("n_coincident_vertices", 0)) + n_dup_verts
    stats["n_phantom_faces_dropped"] = int(stats.get("n_phantom_faces_dropped", 0)) + n_phantom_faces
    stats["postfix_dup_coord"] = {
        "applied": True,
        "elapsed_s": time.time() - t0,
        "n_gauss_killed": n_gauss_killed,
        "n_dup_groups": n_dup_groups,
        "n_phantom_faces_dropped": n_phantom_faces,
        "gauss_max_position_diff": d_max,
    }
    stats_path.write_text(json.dumps(stats, indent=2))
    print(f"  patched {stats_path.name}; elapsed={time.time()-t0:.1f}s")

    if mq["worst_ar"] >= NIGHTMARE_AR:
        print(f"  [FAIL] worst_ar still nightmare ({mq['worst_ar']:.3e})", file=sys.stderr)
        return 6
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_dirs", nargs="+", type=Path, required=True,
                    help="One or more embedded_mesh directories.")
    ap.add_argument("--dry_run", action="store_true")
    args = ap.parse_args()
    rc_all = 0
    for d in args.in_dirs:
        rc = process_one(d, dry_run=args.dry_run)
        if rc != 0:
            rc_all = rc
    sys.exit(rc_all)


if __name__ == "__main__":
    main()

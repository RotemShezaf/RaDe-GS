#!/usr/bin/env python3
"""
Track-B: Re-run protected isotropic remesh on a single sweep's
``embedded_mesh.bak_pre_protected/`` using the PATCHED ``repair_orphan_gaussians``
algorithm (closest-face barycentric snap/3-split, NO 2D-XY heuristic).

The output is written to a NEW directory ``embedded_mesh_fixedB/`` next to
``embedded_mesh.bak_pre_protected``, so Track-B is fully independent of
Track-A's collapse pipeline.

After the remesh, the script audits the result (sliver count, orphan count,
component count) and writes ``_orphan_fix_stats.json`` next to the output dir.

Usage:
    python geodesic_remesh_orphan_fix.py \
        --bak-dir <.../geodesic_distance/embedded_mesh.bak_pre_protected>
    # writes to <.../geodesic_distance/embedded_mesh_fixedB/>
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[4]
PROTECTED_TOOL = REPO / "GenerateData" / "tools" / "protected_remesh_embedded.py"
PY = sys.executable


def _triangle_min_angle(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    P = V[F]
    p0, p1, p2 = P[:, 0], P[:, 1], P[:, 2]
    e0 = p2 - p1
    e1 = p0 - p2
    e2 = p1 - p0
    l0 = np.linalg.norm(e0, axis=1)
    l1 = np.linalg.norm(e1, axis=1)
    l2 = np.linalg.norm(e2, axis=1)

    def ang(a, b, c):
        with np.errstate(invalid="ignore", divide="ignore"):
            cosA = (b * b + c * c - a * a) / (2.0 * b * c)
        return np.degrees(np.arccos(np.clip(cosA, -1.0, 1.0)))

    A0 = ang(l0, l1, l2)
    A1 = ang(l1, l2, l0)
    A2 = ang(l2, l0, l1)
    return np.minimum(np.minimum(A0, A1), A2)


def audit(out_dir: Path) -> dict:
    mesh_npz = out_dir / "geodesic_mesh_data.npz"
    with np.load(mesh_npz, allow_pickle=True) as z:
        V = z["vertices"]
        F = z["faces"].astype(np.int64)
        gvi = z["gaussian_vertex_indices"].astype(np.int64)
    ang = _triangle_min_angle(V, F)
    # sliver: min-angle < 1° AND min-edge <= median edge
    edge_lens = np.linalg.norm(V[F[:, [0, 1, 2]]] - V[F[:, [1, 2, 0]]], axis=2)
    L_med = float(np.median(edge_lens))
    shortest = edge_lens.min(axis=1)
    sliver_strict = int(((ang < 0.5) & (shortest <= L_med)).sum())
    sliver_loose = int(((ang < 1.0) & (shortest <= L_med)).sum())
    # orphans: gvi entries that are not vertices of any face
    used = np.unique(F.ravel())
    used_set = np.zeros(V.shape[0], dtype=bool)
    used_set[used] = True
    orphans = int((~used_set[gvi]).sum())
    return {
        "V": int(V.shape[0]),
        "T": int(F.shape[0]),
        "n_gaussian_verts": int(gvi.shape[0]),
        "L_median": L_med,
        "min_angle_deg": float(np.nanmin(ang)),
        "median_angle_deg": float(np.nanmedian(ang)),
        "sliver_lt_0p5_deg": sliver_strict,
        "sliver_lt_1_deg": sliver_loose,
        "n_orphans": orphans,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bak-dir", required=True, type=Path,
                    help="Path to embedded_mesh.bak_pre_protected directory")
    ap.add_argument("--out-name", default="embedded_mesh_fixedB",
                    help="Sibling directory to create (default: embedded_mesh_fixedB)")
    ap.add_argument("--target-edge", type=float, default=None,
                    help="Override target_edge; default infers from in_dir mesh")
    ap.add_argument("--te-factor", type=float, default=1.0)
    ap.add_argument("--force", action="store_true",
                    help="Overwrite output directory if it already exists")
    args = ap.parse_args()

    bak_dir = args.bak_dir.resolve()
    assert bak_dir.is_dir() and bak_dir.name == "embedded_mesh.bak_pre_protected", \
        f"bad --bak-dir: {bak_dir}"
    out_dir = bak_dir.parent / args.out_name
    if out_dir.exists():
        if not args.force:
            print(f"[skip] {out_dir} already exists (use --force to overwrite)")
            return 0
        import shutil
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    cmd = [
        PY, str(PROTECTED_TOOL),
        "--in_dir", str(bak_dir),
        "--out_dir", str(out_dir),
        "--te_factor", str(args.te_factor),
    ]
    if args.target_edge is not None:
        cmd += ["--target_edge", str(args.target_edge)]

    print("[run]", " ".join(cmd), flush=True)
    t0 = time.time()
    rc = subprocess.call(cmd)
    dt = time.time() - t0
    if rc != 0:
        print(f"[FAIL] protected_remesh_embedded exit={rc}  dt={dt:.1f}s")
        return rc

    stats = audit(out_dir)
    stats["bak_dir"] = str(bak_dir)
    stats["out_dir"] = str(out_dir)
    stats["seconds"] = round(dt, 2)
    stats["status"] = "ok" if (stats["sliver_lt_1_deg"] == 0 and stats["n_orphans"] == 0) else "review"

    stats_path = out_dir / "_orphan_fix_stats.json"
    with open(stats_path, "w") as fp:
        json.dump(stats, fp, indent=2)

    print(f"[done] {out_dir}  dt={dt:.1f}s  status={stats['status']}  "
          f"slivers<1°={stats['sliver_lt_1_deg']}  orphans={stats['n_orphans']}  "
          f"min_angle={stats['min_angle_deg']:.3f}")
    return 0 if stats["status"] == "ok" else 2


if __name__ == "__main__":
    sys.exit(main())

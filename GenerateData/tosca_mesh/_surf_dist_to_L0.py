"""Surface-fidelity check: distance of EVERY level vertex to the L0 reference
surface (the finest built level), over ALL surface points (not just the 64
pinned sources). CGAL closest-face projection; distances reported as % of the
L0 bbox diagonal.

Usage: python -m GenerateData.tosca_mesh._surf_dist_to_L0 <shape>
Writes <shape>/surf_dist_to_L0.json with per-level mean/median/p95/max/n.
"""
import json
import sys
import numpy as np
import trimesh
from pathlib import Path
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

SHAPE = sys.argv[1]
ROOT = Path("TrainData/TOSCA/mesh_multilevel") / SHAPE
out = {"shape": SHAPE}
try:
    man = json.loads((ROOT / "manifest.json").read_text())
    sz = np.load(ROOT / "sources.npz")
    src_pos = np.asarray(sz["source_positions"], np.float64)
    levels = man["levels"]
    # L0 = finest = reference surface
    l0 = levels[0]
    m0 = trimesh.load(str(ROOT / l0["dir"] / "mesh.ply"), process=False)
    V0 = np.asarray(m0.vertices, np.float64)
    F0 = np.asarray(m0.faces, np.int64)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    rows = []
    for r in levels:
        m = trimesh.load(str(ROOT / r["dir"] / "mesh.ply"), process=False)
        V = np.asarray(m.vertices, np.float64)
        sl = np.load(ROOT / r["dir"] / "source_map.npz")["source_local"].astype(np.int64)
        if r["level"] == 0:
            d_all = np.zeros(len(V))            # reference
        else:
            _, _, d_all = find_closest_mesh_faces_barycentric_cgal(
                V, V0, F0, return_distances=True)
            d_all = np.asarray(d_all, np.float64)
        pct = d_all / diag * 100.0              # % of bbox diagonal
        # source-only subset (to contrast pinned-source vs full-surface)
        src_pct = pct[sl] if len(sl) else np.zeros(0)
        rows.append({
            "level": r["level"], "family": r.get("family"), "verts": int(len(V)),
            "all_mean_pct": float(pct.mean()),
            "all_median_pct": float(np.median(pct)),
            "all_p95_pct": float(np.percentile(pct, 95)),
            "all_max_pct": float(pct.max()),
            "src_mean_pct": float(src_pct.mean()) if len(src_pct) else 0.0,
            "src_max_pct": float(src_pct.max()) if len(src_pct) else 0.0,
        })
        print(f"[{SHAPE}] L{r['level']} ({r.get('family')}, {len(V):,} v): "
              f"ALL mean={pct.mean():.3f}% p95={np.percentile(pct,95):.3f}% "
              f"max={pct.max():.3f}%  | SRC max={src_pct.max() if len(src_pct) else 0:.4f}%",
              flush=True)
    out["levels"] = rows
    out["bbox_diag"] = diag
    out["error"] = None
except Exception as e:
    import traceback
    out["error"] = f"{type(e).__name__}: {e}"
    traceback.print_exc()

(ROOT / "surf_dist_to_L0.json").write_text(json.dumps(out, indent=2))
print(f"[done] {SHAPE} -> {ROOT/'surf_dist_to_L0.json'}  err={out.get('error')}")

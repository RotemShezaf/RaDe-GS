"""Validate the bottom-up ON-L0 rebuild vs the ORIGINAL butterfly mesh, per level:
slivers (min angle, <10deg / <1deg fractions) and SMOOTHNESS (umbrella-Laplacian
roughness = mean ||v - mean(1-ring nbrs)|| / mean-edge-length; lower = smoother).
The rebuild uses omega=0 (interpolating) so it is expected to be rougher than the
original omega=0.4-0.6 build — this quantifies by how much. No data is modified.

Usage: python -m GenerateData.tosca_mesh._validate_rebuild <shape>
"""
import json, sys
import numpy as np
import trimesh
from pathlib import Path
from scipy.sparse import coo_matrix
from GenerateData.tosca_mesh._rebuild_onL0 import (
    load_shape_L0, iter_rebuilt, iter_perlevel_surfproj, _orig_path)
from GenerateData.tosca_mesh._snap_levels_to_L0 import min_angles_deg


def metrics(V, F):
    ang = min_angles_deg(V, F)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    elen = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    mean_edge = float(elen.mean())
    n = len(V)
    rows = np.concatenate([E[:, 0], E[:, 1]]); cols = np.concatenate([E[:, 1], E[:, 0]])
    A = coo_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n)).tocsr()
    A = (A > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel(); deg[deg == 0] = 1.0
    umb = np.linalg.norm(V - (A @ V) / deg[:, None], axis=1) / max(mean_edge, 1e-20)
    return {"min_angle": float(ang.min()),
            "frac_lt_10deg": float((ang < 10).mean() * 100),
            "frac_lt_1deg": float((ang < 1).mean() * 100),
            "rough_mean": float(umb.mean()), "rough_p95": float(np.percentile(umb, 95))}


def main():
    SHAPE = sys.argv[1]
    BOTTOM_UP = "--bottom_up" in sys.argv[2:]                # default = per-level (matches canonical)
    ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0i, l0j = load_shape_L0(SHAPE)
    method = "ω0 bottom-up" if BOTTOM_UP else "per-level surf-proj"
    print(f"\n### {SHAPE}  (rebuilt = {method} ON-L0, orig = butterfly ω0.4-0.6)")
    print(f"{'lvl':<4}{'fam':<5}{'verts':>9} | "
          f"{'minang o→r':>13}{'<10% o→r':>14}{'<1% o→r':>13} | "
          f"{'rough o→r':>16}{'off-L0%':>9}")
    out = {"shape": SHAPE, "method": method, "levels": []}
    it = (iter_rebuilt if BOTTOM_UP else iter_perlevel_surfproj)(
            ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0i, l0j)
    for r, V, F, sl, rev, folds, mode, fam in it:
        mo = trimesh.load(_orig_path(ROOT / r["dir"]), process=False)
        Vo = np.asarray(mo.vertices, np.float64); Fo = np.asarray(mo.faces, np.int64)
        mr = metrics(V, F); mO = metrics(Vo, Fo)
        offL0 = 100.0 * rev / max(len(V), 1)
        out["levels"].append({"level": r["level"], "family": fam, "verts": int(len(V)),
                              "orig": mO, "rebuilt": mr, "reverted": int(rev),
                              "off_L0_pct": offL0})
        print(f"L{r['level']:<3}{fam:<5}{len(V):>9,} | "
              f"{mO['min_angle']:>5.2f}→{mr['min_angle']:<6.2f}"
              f"{mO['frac_lt_10deg']:>6.1f}→{mr['frac_lt_10deg']:<6.1f}"
              f"{mO['frac_lt_1deg']:>6.1f}→{mr['frac_lt_1deg']:<5.1f} | "
              f"{mO['rough_mean']:>6.4f}→{mr['rough_mean']:<7.4f}{offL0:>7.2f}%", flush=True)
    (ROOT / "validate_rebuild.json").write_text(json.dumps(out, indent=2))
    print(f"[done] -> {ROOT/'validate_rebuild.json'}")


if __name__ == "__main__":
    main()

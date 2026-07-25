"""Report how far the OFF-L0 ('reverted') vertices of the per-level rebuild are from the
L0 surface. For each saved level mesh.ply, project ALL verts onto L0 (CGAL closest surface
point) and measure d_surf = ||v - proj(v)||, in absolute units and as % of the L0 bbox
diagonal. Verts with d_surf above a tiny tolerance are the reverted (off-surface) ones —
they sit at their original mesh.orig.ply position. Writes a per-shape json with the
off-surface distance values (small arrays) for aggregation. Read-only.

Usage: python -m GenerateData.tosca_mesh._diag_revert_distance <shape>
"""
import json, sys
import numpy as np, trimesh
from pathlib import Path
from GenerateData.tosca_mesh._rebuild_onL0 import load_shape_L0

TOL_PCT = 1e-5            # d_surf/bbox above this = off-surface (well above CGAL float noise)


def main():
    SHAPE = sys.argv[1]
    ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0i, l0j = load_shape_L0(SHAPE)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    out = {"shape": SHAPE, "bbox_diag": diag, "levels": [], "off_pct": [], "off_abs": []}
    n_total = 0
    print(f"\n### {SHAPE}  bbox_diag={diag:.4f}")
    print(f"{'lvl':<4}{'verts':>9} | {'n_off':>7}{'off%verts':>10} | "
          f"{'d_surf%bbox p50/p95/max(of off)':>34} | {'abs p95/max':>16}")
    for r in levels:
        if r["level"] == 0:
            continue
        ld = ROOT / r["dir"]
        m = trimesh.load(str(ld / "mesh.ply"), process=False)
        V = np.asarray(m.vertices, np.float64)
        d_abs = np.linalg.norm(V - proj.project(V), axis=1)
        d_pct = d_abs / diag
        off = d_pct > TOL_PCT
        n_total += len(V)
        op = d_pct[off]; oa = d_abs[off]
        out["off_pct"] += op.tolist(); out["off_abs"] += oa.tolist()
        p50 = float(np.percentile(op, 50)) if len(op) else 0.0
        p95 = float(np.percentile(op, 95)) if len(op) else 0.0
        mx = float(op.max()) if len(op) else 0.0
        a95 = float(np.percentile(oa, 95)) if len(oa) else 0.0
        amx = float(oa.max()) if len(oa) else 0.0
        out["levels"].append({"level": r["level"], "verts": int(len(V)), "n_off": int(off.sum()),
                              "off_pct_p50": p50, "off_pct_p95": p95, "off_pct_max": mx})
        print(f"L{r['level']:<3}{len(V):>9,} | {int(off.sum()):>7}{100*off.mean():>9.3f}% | "
              f"{100*p50:>10.4f}{100*p95:>11.4f}{100*mx:>12.4f}   | {a95:>8.2e}{amx:>8.2e}")
    out["n_total"] = n_total
    out["n_off"] = len(out["off_pct"])
    (ROOT / "revert_distance.json").write_text(json.dumps(out))
    print(f"[done] {SHAPE} n_off={out['n_off']}/{n_total} -> {ROOT/'revert_distance.json'}")


if __name__ == "__main__":
    main()

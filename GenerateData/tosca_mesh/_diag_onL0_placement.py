"""Diagnostic: for each non-L0 level's SAVED mesh.ply, classify every vertex by how it
sits relative to L0 — exactly on an L0 VERTEX, on the L0 SURFACE (inside a facet), or
OFF the surface (reverted). Answers: 'do we project to the closest L0 vertex or the
surface?' and explains why vertex-only fixes (phase-1 snap / BFS-middle) touch only a
small minority. Read-only.

Usage: python -m GenerateData.tosca_mesh._diag_onL0_placement <shape>
"""
import json, sys
import numpy as np
import trimesh
from pathlib import Path
from GenerateData.tosca_mesh._rebuild_onL0 import load_shape_L0


def main():
    SHAPE = sys.argv[1]
    ROOT, levels, V0, F0, kdt_v, proj, src_pos, l0i, l0j = load_shape_L0(SHAPE)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    rj = json.loads((ROOT / "rebuild_onL0.json").read_text())
    rev = {l["level"]: l["reverted"] for l in rj["levels"]}
    print(f"\n### {SHAPE}  L0={len(V0):,}v  bbox_diag={diag:.4f}")
    print(f"{'lvl':<4}{'fam':<5}{'verts':>9} | {'on_VERT%':>9}{'on_SURF%':>9}{'off_surf%':>10} | "
          f"{'revJSON':>8} | {'d_surf p99':>11}{'d_surf max':>11} (×bbox)")
    for r in levels:
        if r["level"] == 0:
            continue
        ld = ROOT / r["dir"]
        m = trimesh.load(str(ld / "mesh.ply"), process=False)
        V = np.asarray(m.vertices, np.float64)
        Vp = proj.project(V)                          # closest L0 SURFACE point
        d_surf = np.linalg.norm(V - Vp, axis=1) / diag
        d_vert = kdt_v.query(V)[0] / diag             # dist to nearest L0 VERTEX
        on_vert = d_vert < 1e-9
        off_surf = d_surf > 1e-6                      # meaningfully off-surface (reverted)
        on_surf = (~off_surf) & (~on_vert)            # on surface, interior of a facet
        print(f"L{r['level']:<3}{r.get('family','?'):<5}{len(V):>9,} | "
              f"{100*on_vert.mean():>8.2f}%{100*on_surf.mean():>8.2f}%{100*off_surf.mean():>9.3f}% | "
              f"{rev.get(r['level'],'-'):>8} | "
              f"{np.percentile(d_surf,99):>11.2e}{d_surf.max():>11.2e}")


if __name__ == "__main__":
    main()

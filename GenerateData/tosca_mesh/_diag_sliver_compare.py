"""Compare slivers/roughness of two SAVED meshes per level: current mesh.ply vs a
backup (default mesh.v3.ply). Read-only; no CGAL/projection. Usage:
  python -m GenerateData.tosca_mesh._diag_sliver_compare <shape> [backup_suffix=v3]
"""
import sys, json
import numpy as np, trimesh
from pathlib import Path
from GenerateData.tosca_mesh._validate_rebuild import metrics


def main():
    SHAPE = sys.argv[1]
    SUF = sys.argv[2] if len(sys.argv) > 2 else "v3"
    ROOT = Path("TrainData/TOSCA/mesh_multilevel") / SHAPE
    man = json.loads((ROOT / "manifest.json").read_text())
    print(f"\n### {SHAPE}  (cur mesh.ply vs mesh.{SUF}.ply)")
    print(f"{'lvl':<4}{'verts':>9} | {'minang '+SUF+'→cur':>16}{'<1deg% '+SUF+'→cur':>18}"
          f"{'<10deg% '+SUF+'→cur':>19}{'rough '+SUF+'→cur':>18}")
    for r in man["levels"]:
        if r["level"] == 0:
            continue
        ld = ROOT / r["dir"]
        bak = ld / f"mesh.{SUF}.ply"
        if not bak.exists():
            continue
        mc = trimesh.load(str(ld / "mesh.ply"), process=False)
        mb = trimesh.load(str(bak), process=False)
        Vc = np.asarray(mc.vertices, np.float64); Fc = np.asarray(mc.faces, np.int64)
        Vb = np.asarray(mb.vertices, np.float64); Fb = np.asarray(mb.faces, np.int64)
        c = metrics(Vc, Fc); b = metrics(Vb, Fb)
        print(f"L{r['level']:<3}{len(Vc):>9,} | "
              f"{b['min_angle']:7.3f}→{c['min_angle']:<7.3f}"
              f"{b['frac_lt_1deg']:8.2f}→{c['frac_lt_1deg']:<8.2f}"
              f"{b['frac_lt_10deg']:8.2f}→{c['frac_lt_10deg']:<8.2f}"
              f"{b['rough_mean']:8.4f}→{c['rough_mean']:<8.4f}")


if __name__ == "__main__":
    main()

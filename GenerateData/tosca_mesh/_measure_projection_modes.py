"""MEASUREMENT (decision support): for each non-L0 level of a shape, project it
INDEPENDENTLY onto L0 in BOTH modes and report the CORRECT validity metrics so we
can choose between them:

  * snap_only : move vertices onto L0, keep F (winding preserved by construction).
  * edge_flip : snap + edge-flip fold-repair + revert (validated prototype path;
                can break winding).

Metrics per level/mode (the prototype only ever checked the first three):
  nm / degen / dup        — topology_report (manifoldness)
  geom_folds_vs_L0        — TRUE geometric folds: faces poking through L0 after a
                            consistent re-winding (reference = L0 normals), mode-fair
  miswound_edges / wind_ok— winding consistency (mis-oriented shared edges)
  onL0_max%               — worst vertex distance to L0 (% bbox diag)
  min_angle               — worst triangle angle (sliver indicator)
  src_err                 — source byte-exactness

This is INDEPENDENT per-level (NOT the cascade) so the two modes see the SAME inputs
and the delta isolates the mode. Non-destructive (reads mesh.ply, writes only JSON).
The L0 CGAL tree is built ONCE per shape (the slow part previously rebuilt per level).

Usage:  python -m GenerateData.tosca_mesh._measure_projection_modes --shape horse5
Writes <shape>/projection_modes_measure.json + prints a per-level table.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

from GenerateData.tosca_mesh.mesh_levels_lib import load_mesh
from GenerateData.tosca_mesh.project_levels_onto_L0 import (
    L0Projector, input_vertex_normals, project_one_level, topology_report,
    min_angles_deg, miswound_edge_count)


def _metrics(Vp, F, src_local, src_pos, proj, meta, diag):
    _, dist, _ = proj.project(Vp)
    topo = topology_report(Vp, F)
    mis = miswound_edge_count(F)
    return {
        "verts": int(len(Vp)), "faces": int(len(F)),
        "geom_folds_vs_L0": int(proj.geom_folds_vs_L0(Vp, F)),
        "miswound_edges": int(mis), "winding_consistent": bool(mis == 0),
        "nm": int(topo["nonmanifold_edges"]), "degen": int(topo["degenerate_faces"]),
        "dup": int(topo["duplicate_faces"]),
        "onL0_max_pct": float(np.asarray(dist).max() / diag * 100.0),
        "min_angle": float(min_angles_deg(Vp, F).min()),
        "reverted": int(meta["reverted_verts"]),
        "src_err": float(np.abs(Vp[src_local] - src_pos).max()) if len(src_local) else 0.0,
    }


def measure_shape(shape_root: Path, K: int = 48, verbose: bool = True) -> dict:
    shape_root = Path(shape_root)
    t0 = time.time()
    man = json.loads((shape_root / "manifest.json").read_text())
    levels = man["levels"]
    shape = man.get("shape", shape_root.name)
    l0 = levels[0]
    V0, F0 = load_mesh(shape_root / l0["dir"] / "mesh.ply")
    diag = float(np.linalg.norm(np.asarray(V0).max(0) - np.asarray(V0).min(0)))
    src_pos = np.load(shape_root / "sources.npz")["source_positions"].astype(np.float64)
    if verbose:
        print(f"\n### {shape}  L0={l0['dir']} ({len(V0):,} v)  low_only={man.get('low_only')}",
              flush=True)
    proj = L0Projector(V0, F0, verbose=verbose)

    out = {"shape": shape, "low_only": bool(man.get("low_only")), "bbox_diag": diag,
           "levels": []}
    for lv in levels:
        if lv["level"] == 0:
            continue
        ld = shape_root / lv["dir"]
        V, F = load_mesh(ld / "mesh.ply")
        V = np.asarray(V, np.float64); F = np.asarray(F, np.int64)
        sl = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)
        vn = input_vertex_normals(V, F)
        row = {"level": lv["level"], "family": lv.get("family")}
        for mode in ("snap_only", "edge_flip"):
            Vp, Ff, meta = project_one_level(V, F, vn, sl, src_pos, proj, K=K, mode=mode)
            row[mode] = _metrics(Vp, Ff, sl, src_pos, proj, meta, diag)
        out["levels"].append(row)
        if verbose:
            _print_row(row)
    out["elapsed_s"] = round(time.time() - t0, 1)
    (shape_root / "projection_modes_measure.json").write_text(json.dumps(out, indent=2))
    if verbose:
        print(f"[done] {shape} in {out['elapsed_s']}s -> "
              f"{shape_root/'projection_modes_measure.json'}", flush=True)
    return out


def _print_row(row):
    s, e = row["snap_only"], row["edge_flip"]
    print(f"  L{row['level']:<2} {str(row['family']):<4} {s['verts']:>8,}v | "
          f"geom_folds snap={s['geom_folds_vs_L0']:<4} flip={e['geom_folds_vs_L0']:<4} | "
          f"miswound snap={s['miswound_edges']:<5} flip={e['miswound_edges']:<6} | "
          f"nm/degen snap={s['nm']}/{s['degen']} flip={e['nm']}/{e['degen']} | "
          f"minang snap={s['min_angle']:.2f} flip={e['min_angle']:.2f} | "
          f"onL0max snap={s['onL0_max_pct']:.3f}% flip={e['onL0_max_pct']:.3f}% | "
          f"revert flip={e['reverted']}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description="Measure snap_only vs edge_flip projection.")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape")
    g.add_argument("--shapes_list")
    p.add_argument("--out_root", default="TrainData/TOSCA/mesh_multilevel")
    p.add_argument("--K", type=int, default=48)
    a = p.parse_args(argv)
    if a.shape:
        shapes = [a.shape]
    else:
        shapes = [s.split()[0].split("/")[0] for s in Path(a.shapes_list).read_text().splitlines()
                  if s.strip() and not s.startswith("#")]
    for s in shapes:
        try:
            measure_shape(Path(a.out_root) / s, K=a.K)
        except Exception as e:
            import traceback
            print(f"[ERROR] {s}: {e}"); traceback.print_exc()


if __name__ == "__main__":
    sys.exit(main())

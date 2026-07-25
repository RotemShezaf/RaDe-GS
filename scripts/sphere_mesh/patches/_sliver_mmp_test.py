"""Task-3 smoke test: is localized MMP geodesic-from-center OK on the worst-sliver
sphere levels?  The report flags MMP-on-slivers as the classic hang hazard.

For one level dir this:
  1. runs compute_mesh_geodesic_neighbors(ring=4, method='mmp')  -- what generation uses
  2. times it, and asserts it returned (no hang) with all geo-center values finite,
     >= 0, and >= the Euclidean chord to the center (a geodesic lower bound),
  3. runs the same with method='fmm' and reports max|mmp-fmm| on the shared neighbour
     set (mmp is meant to be EXACT and ~= repo FMM),
  4. writes a JSON verdict.

Usage: python _sliver_mmp_test.py --level_dir <dir> --out <json> [--ring 4]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import trimesh

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")
from GenerateData.utils.data_generation_utils import compute_mesh_geodesic_neighbors


def _flat(gc):
    """Flatten a {vertex: array-of-geo} dict to one 1-D array."""
    vals = []
    for v in gc.values():
        a = np.asarray(v, dtype=np.float64)
        if a.size:
            vals.append(a)
    return np.concatenate(vals) if vals else np.array([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--level_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ring", type=int, default=4)
    ap.add_argument("--margin", type=int, default=2)
    ap.add_argument("--n_threads", type=int, default=8)
    a = ap.parse_args()

    ld = Path(a.level_dir)
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    positions = np.asarray(m.vertices, dtype=np.float64)
    faces = np.asarray(m.faces, dtype=np.int64)
    V = len(positions)

    res = {"level_dir": str(ld), "V": V, "n_faces": int(len(faces)),
           "ring": a.ring, "margin": a.margin}

    # 1+2: MMP (the production method)
    t0 = time.time()
    rn, gc = compute_mesh_geodesic_neighbors(
        positions, faces, V, ring=a.ring, margin=a.margin,
        n_threads=a.n_threads, method="mmp")
    res["mmp_seconds"] = round(time.time() - t0, 2)
    g = _flat(gc)
    res["mmp_n_values"] = int(g.size)
    res["mmp_n_nonfinite"] = int((~np.isfinite(g)).sum())
    res["mmp_n_negative"] = int((g < -1e-9).sum())
    res["mmp_max"] = float(np.nanmax(g)) if g.size else 0.0

    # Euclidean lower-bound check on a vertex sample (geo-from-center >= chord).
    rng = np.random.RandomState(0)
    sample = rng.choice(V, min(V, 4000), replace=False)
    lb_viol = 0; lb_checked = 0
    for c in sample:
        nb = np.asarray(rn[int(c)], dtype=np.int64)
        gcv = np.asarray(gc[int(c)], dtype=np.float64)
        if nb.size == 0:
            continue
        chord = np.linalg.norm(positions[nb] - positions[int(c)], axis=1)
        fin = np.isfinite(gcv)
        lb_checked += int(fin.sum())
        lb_viol += int((gcv[fin] < chord[fin] - 1e-6).sum())
    res["euclid_lb_checked"] = lb_checked
    res["euclid_lb_violations"] = lb_viol

    # 3: FMM comparison (agreement on shared neighbour set)
    t0 = time.time()
    rn2, gc2 = compute_mesh_geodesic_neighbors(
        positions, faces, V, ring=a.ring, margin=a.margin,
        n_threads=a.n_threads, method="fmm")
    res["fmm_seconds"] = round(time.time() - t0, 2)
    diffs = []
    for c in sample:
        c = int(c)
        d1 = {int(n): float(x) for n, x in zip(rn[c], gc[c]) if np.isfinite(x)}
        for n, x in zip(rn2[c], gc2[c]):
            if int(n) in d1 and np.isfinite(x):
                diffs.append(abs(d1[int(n)] - float(x)))
    diffs = np.asarray(diffs) if diffs else np.array([0.0])
    res["mmp_vs_fmm_max_abs"] = float(diffs.max())
    res["mmp_vs_fmm_mean_abs"] = float(diffs.mean())
    res["mmp_vs_fmm_n"] = int(diffs.size)

    res["pass"] = bool(res["mmp_n_nonfinite"] == 0 and res["mmp_n_negative"] == 0
                       and res["euclid_lb_violations"] == 0)
    print(json.dumps(res, indent=1))          # print BEFORE write so numbers survive a write error
    outp = Path(a.out); outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(res, indent=1))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())

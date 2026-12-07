#!/usr/bin/env python3
"""Collect the Haber-experiment evaluations into one table (plan_haber..., E-2 / E-9).

For each model: MAE and L-infinity per resolution (mean +- std over the held-out spheres)
over (a) the 16 trained log levels, (b) the 8 in-between resolutions, (c) the fine meshes
h_min/2 .. h_min/16 — in float32 and, where run, in float64 arithmetic; the local slope
between consecutive h; fitted orders (+- standard error of the slope) inside the trained
range and on the extrapolation points.

    python scripts/sphere_mesh/iso_log/haber/collect_results.py [--models NAME ...] [--json out.json]
"""
import argparse, glob, json, os, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
EVAL = ROOT / "geodesic_propagation/eval_propagation_debug/sphere"
GEO = ROOT / "TrainData/Sphere"
SETS = {  # mesh root -> role
    "mesh_multilevel_iso_log": "trained",
    "mesh_multilevel_iso_log_mid": "between",
    "mesh_multilevel_iso": "fine",
    "mesh_multilevel_iso_fine": "fine",
}
FINE_LEVELS = {"mesh_multilevel_iso": {"level_5_v27200", "level_3_v108800", "level_1_v435200"}}
DEFAULT = ["mesh_multilevel_iso_log/sphere_iso_log_mm_80_k4_geo_ring4",
           "mesh_multilevel_iso_log/sphere_iso_log_mm_80_uniform_geo_ring4"]


def edge_len(root, shape, level):
    f = GEO / root / shape / level / "avg_edge_length.txt"
    if f.exists():
        return float(f.read_text().split()[1])
    import trimesh
    m = trimesh.load(GEO / root / shape / level / "mesh.ply", process=False)
    h = float(m.edges_unique_length.mean())
    try:
        f.write_text(f"avg_edge_length: {h!r}\nsource: computed from mesh.ply by haber/collect_results.py\n")
    except OSError:
        pass
    return h


def slope(x, y):
    x, y = np.log(np.asarray(x)), np.log(np.asarray(y))
    if len(x) < 2:
        return np.nan, np.nan
    A = np.vstack([x, np.ones_like(x)]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    se = (np.sqrt(((y - A @ c) ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
          if len(x) > 2 else np.nan)
    return float(c[0]), float(se)


def collect(model):
    out = {}
    base = EVAL / model
    for csv in glob.glob(str(base / "**/propagation_debug.csv"), recursive=True):
        parts = Path(csv).parts
        try:
            i = next(k for k, p in enumerate(parts) if p in SETS and k > len(base.parts) - 1)
        except StopIteration:
            continue
        root, shape, leveldir = parts[i], parts[i + 1], parts[i + 2]
        m = re.match(r"(level_\d+_v\d+)(.*)$", leveldir)
        if not m or not shape.startswith("sphere") or int(shape[6:]) < 80:
            continue
        level, suffix = m.group(1), m.group(2)
        if root in FINE_LEVELS and level not in FINE_LEVELS[root]:
            continue
        if suffix not in ("", "_f64arith", "_nofloor", "_hfix", "_nofloor_f64arith",
                          "_onestep", "_f64arith_onestep", "_seeded", "_hfix_onestep"):
            continue
        a = np.genfromtxt(csv, delimiter=",", skip_header=1, usecols=(3,))
        a = a[np.isfinite(a)]
        key = (root, level, suffix or "f32")
        out.setdefault(key, []).append((shape, float(a.mean()), float(a.max())))
    rows = []
    for (root, level, mode), v in out.items():
        h = float(np.mean([edge_len(root, s, level) for s, _, _ in v]))
        mae = np.array([x[1] for x in v]); li = np.array([x[2] for x in v])
        rows.append(dict(root=root, role=SETS[root], level=level, V=int(level.split("_v")[1]),
                         mode=mode, n=len(v), h=h, mae=float(mae.mean()),
                         mae_std=float(mae.std(ddof=1)) if len(v) > 1 else 0.0,
                         linf=float(li.mean())))
    return sorted(rows, key=lambda r: (r["mode"], -r["h"]))


def report(model, rows):
    print(f"\n=== {model}")
    modes = sorted({r["mode"] for r in rows})
    for mode in modes:
        rr = [r for r in rows if r["mode"] == mode]
        if not rr:
            continue
        print(f"--- arithmetic / variant: {mode}")
        print(f"{'set':8s} {'V':>9s} {'n':>3s} {'h':>9s} {'MAE':>10s} {'std':>9s} {'Linf':>10s} {'local slope':>11s}")
        for i, r in enumerate(rr):
            sl = (np.log(rr[i - 1]["mae"] / r["mae"]) / np.log(rr[i - 1]["h"] / r["h"])
                  if i > 0 else np.nan)
            print(f"{r['role']:8s} {r['V']:9d} {r['n']:3d} {r['h']:9.5f} {r['mae']:10.3e} "
                  f"{r['mae_std']:9.2e} {r['linf']:10.3e} {sl:11.2f}")
        tr = [r for r in rr if r["role"] in ("trained", "between")]
        fi = [r for r in rr if r["role"] == "fine"]
        if len(tr) >= 3:
            s, se = slope([r["h"] for r in tr], [r["mae"] for r in tr])
            print(f"    fitted order, inside the trained range ({len(tr)} resolutions): {s:.2f} +- {se:.2f}")
        hmin = min((r for r in rr if r["role"] == "trained"), key=lambda r: r["h"], default=None)
        if fi and hmin is None:   # float64 runs: anchor on the float32 h_min point
            hmin = min((r for r in rows if r["role"] == "trained" and r["mode"] == "f32"),
                       key=lambda r: r["h"], default=None)
        if fi and hmin:
            ex = [hmin] + fi
            s, se = slope([r["h"] for r in ex], [r["mae"] for r in ex])
            print(f"    fitted order, h_min and finer ({len(ex)} resolutions): {s:.2f}"
                  + (f" +- {se:.2f}" if np.isfinite(se) else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    allr = {}
    for m in a.models:
        allr[m] = collect(m)
        report(m, allr[m])
    if a.json:
        json.dump(allr, open(a.json, "w"), indent=1)
        print("\nwritten:", a.json)

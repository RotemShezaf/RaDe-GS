"""In-place gt_geodesic.npz dvert float32 -> float64 upgrade (sphere tracks).

plan_sphere_iso_f64_k4_2026-07-31 D2. The sphere GT is ANALYTIC
(d = arccos(clip(u . v))) and the meshes are stored float64, so the float64
dvert is RECOMPUTED exactly from the existing mesh + the SAME
source_vertex_indices — no rebuild, meshes untouched, all other npz keys
preserved byte-identical.

Safety:
  * VERIFY-BEFORE-WRITE: the recomputed float64 rows, cast to float32, must
    match the stored float32 dvert to <= --tol (default 2e-7 ~ f32 rounding
    of values <= pi). A mismatch means the level is NOT what the analytic
    formula produces -> the level is SKIPPED and reported (suspicious-data
    policy), nothing is overwritten.
  * ATOMIC: writes gt_geodesic.npz.tmp then os.replace().
  * RESUMABLE: a level whose dvert is already float64 is skipped.
  * Manifest 'dvert_dtype' is updated to float64 on full-shape success.

Usage:
    python scripts/sphere_mesh/iso/upgrade_dvert_f64.py \
        [--root TrainData/Sphere/mesh_multilevel_iso] \
        [--shapes sphere0 sphere1 ...] [--dry_run] \
        [--report _dvert_f64_upgrade.json]
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")

LEVEL_RE = re.compile(r"^level_(\d+)_v(\d+)$")


def load_vertices_f64(mesh_path: Path) -> np.ndarray:
    import trimesh
    m = trimesh.load(str(mesh_path), process=False)
    V = np.asarray(m.vertices, np.float64)
    return V


def upgrade_level(level_dir: Path, tol: float, dry_run: bool) -> dict:
    """Returns {'status': 'upgraded'|'already_f64'|'MISMATCH', ...}."""
    from GenerateData.sphere_mesh.sphere_mesh_lib import analytic_geodesic

    npz_path = level_dir / "gt_geodesic.npz"
    with np.load(npz_path) as z:
        data = {k: z[k] for k in z.files}
    old = data["dvert"]
    if old.dtype == np.float64:
        return {"status": "already_f64"}

    V = load_vertices_f64(level_dir / "mesh.ply")
    src = np.asarray(data["source_vertex_indices"], np.int64)
    new = analytic_geodesic(V[src], V, out_dtype=np.float64)
    new[np.arange(len(src)), src] = 0.0

    max_diff = float(np.abs(new.astype(np.float32) - old).max())
    if max_diff > tol:
        return {"status": "MISMATCH", "max_f32_diff": max_diff}

    if not dry_run:
        data["dvert"] = new
        tmp = npz_path.with_suffix(".npz.tmp")
        with open(tmp, "wb") as f:      # file handle: np.savez must not append '.npz'
            np.savez(f, **data)
        os.replace(tmp, npz_path)
    return {"status": "upgraded", "max_f32_diff": max_diff,
            "shape": list(new.shape)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="TrainData/Sphere/mesh_multilevel_iso")
    ap.add_argument("--shapes", nargs="*", default=None,
                    help="default: every sphere* dir under --root")
    ap.add_argument("--tol", type=float, default=2e-7,
                    help="max allowed |f32(new) - old| before refusing")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--report", default=None,
                    help="JSON report path (default <root>/_dvert_f64_upgrade.json)")
    args = ap.parse_args(argv)

    root = Path(args.root)
    shapes = (args.shapes if args.shapes
              else sorted((d.name for d in root.iterdir()
                           if d.is_dir() and d.name.startswith("sphere")),
                          key=lambda s: int(re.sub(r"\D", "", s) or 0)))

    report = {"root": str(root), "tol": args.tol, "dry_run": args.dry_run,
              "started": time.strftime("%Y-%m-%d %H:%M:%S"),
              "shapes": {}, "n_upgraded": 0, "n_already": 0, "mismatches": []}
    t0 = time.time()
    for si, shape in enumerate(shapes):
        shape_dir = root / shape
        levels = sorted((d for d in shape_dir.iterdir()
                         if d.is_dir() and LEVEL_RE.match(d.name)),
                        key=lambda d: int(LEVEL_RE.match(d.name).group(1)))
        srep, all_ok = {}, True
        for lv in levels:
            r = upgrade_level(lv, args.tol, args.dry_run)
            srep[lv.name] = r
            if r["status"] == "upgraded":
                report["n_upgraded"] += 1
            elif r["status"] == "already_f64":
                report["n_already"] += 1
            else:
                all_ok = False
                report["mismatches"].append(f"{shape}/{lv.name}")
                print(f"  !! {shape}/{lv.name}: {r}", flush=True)
        # update the manifest provenance once the whole shape is float64
        man_path = shape_dir / "manifest_sphere.json"
        if all_ok and not args.dry_run and man_path.exists():
            man = json.loads(man_path.read_text())
            man["dvert_dtype"] = "float64"
            man_path.write_text(json.dumps(man, indent=1))
        report["shapes"][shape] = srep
        print(f"[{si+1}/{len(shapes)}] {shape}: "
              f"{sum(1 for r in srep.values() if r['status']=='upgraded')} upgraded, "
              f"{sum(1 for r in srep.values() if r['status']=='already_f64')} already, "
              f"{sum(1 for r in srep.values() if r['status']=='MISMATCH')} MISMATCH "
              f"({time.time()-t0:.0f}s)", flush=True)

    report["seconds"] = round(time.time() - t0, 1)
    report["overall"] = "PASS" if not report["mismatches"] else "FAIL"
    out = Path(args.report) if args.report else root / "_dvert_f64_upgrade.json"
    out.write_text(json.dumps(report, indent=1))
    print(f"\n{report['overall']}: {report['n_upgraded']} upgraded, "
          f"{report['n_already']} already float64, "
          f"{len(report['mismatches'])} mismatches -> {out}")
    return 0 if report["overall"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())

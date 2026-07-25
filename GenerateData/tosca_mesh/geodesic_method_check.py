"""Cross-check one geodesic backend on a shape's level-0 mesh.

Runs a single method (vtp / gdist[=MMP] / fmm) from ``num_sources`` FPS sources
(chosen on the lowest-res level, exactly as the real pipeline does) and writes
``<mesh_root>/<shape>/geodesic_check/<method>.npz`` + ``<method>_stats.json``.

Launch two of these in parallel (e.g. vtp + gdist) then compare the saved
arrays to validate exactness / cross-backend agreement on real data.

    python -m GenerateData.tosca_mesh.geodesic_method_check --shape cat0 --method vtp  --num_sources 1
    python -m GenerateData.tosca_mesh.geodesic_method_check --shape cat0 --method gdist --num_sources 1
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from GenerateData.tosca_mesh.mesh_validation import load_saved_levels
from GenerateData.tosca_mesh import mesh_geodesic_lib as mgl


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="One-backend geodesic check on level 0.")
    ap.add_argument("--shape", required=True)
    ap.add_argument("--mesh_root", default="TrainData/TOSCA/mesh_multilevel")
    ap.add_argument("--method", choices=["vtp", "gdist", "fmm"], required=True)
    ap.add_argument("--num_sources", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", default=None)
    a = ap.parse_args(argv)

    sd = Path(a.mesh_root) / a.shape
    levels = load_saved_levels(sd)
    V0, F0 = levels[0]["V"], levels[0]["F"]
    loc, src0 = mgl.select_sources(levels, a.num_sources, a.seed)

    t0 = time.time()
    D0 = mgl.compute_geodesic(V0, F0, src0, method=a.method, verbose=True)
    dt = time.time() - t0

    out_dir = Path(a.out_dir) if a.out_dir else (sd / "geodesic_check")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{a.method}.npz",
                        D0=D0.astype(np.float32),
                        source_level0_indices=np.asarray(src0, np.int64))
    finite = np.isfinite(D0)
    stats = {
        "shape": a.shape, "method": a.method, "num_sources": int(a.num_sources),
        "n_verts": int(V0.shape[0]), "seconds": round(dt, 1),
        "self_dist_max": float(np.max(np.abs(D0[np.arange(len(src0)), src0]))),
        "min_finite": float(np.nanmin(np.where(finite, D0, np.nan))),
        "max_finite": float(np.nanmax(np.where(finite, D0, np.nan))),
        "frac_inf": float((~finite).mean()),
    }
    (out_dir / f"{a.method}_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""EXACT ring-2/3/4 neighbourhood-size histograms over EVERY vertex of a v2 shape.

Reuses `data_generation_utils.ring_counts_sparse` (sparse matrix powers) — identical
counts to `get_neighborhood_by_ring` per vertex, but without the Python per-point loop,
so we can cover all ~37M vertices instead of a sample.

Ring membership is pure mesh topology (the geodesic solver only SORTS within the same
BFS membership), so these sizes are exactly what patch generation would save.

Writes <out_dir>/<shape>.json with a bincount histogram per (level, ring). Histograms
aggregate exactly -> true max + exact percentiles across the whole dataset.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")
from GenerateData.utils.data_generation_utils import mesh_topology_ring1, ring_counts_sparse

MAXBIN = 512


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2")
    ap.add_argument("--shape", required=True)
    ap.add_argument("--levels", nargs="*", type=int, default=[1, 2, 3, 4, 5, 6, 7])
    ap.add_argument("--globs", nargs="*", default=[],
                    help="extra level dir globs (e.g. 'level_ex*_v435200'); keyed by the glob")
    ap.add_argument("--rings", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()

    import trimesh
    root = Path(a.root)
    out = {"shape": a.shape, "root": a.root, "levels": {}}
    specs = [(str(lv), f"level_{lv}_v*") for lv in a.levels] + [(g, g) for g in a.globs]
    for lv, pat in specs:
        ds = sorted((root / a.shape).glob(pat))
        if not ds:
            print(f"  {a.shape} L{lv}: MISSING", flush=True); continue
        m = trimesh.load(ds[0] / "mesh.ply", process=False)
        F = np.asarray(m.faces, np.int64); V = int(len(m.vertices))
        ring1 = mesh_topology_ring1(F, V)
        lvl = {"V": V, "dir": ds[0].name, "rings": {}}
        msg = []
        for r in a.rings:
            cnt = ring_counts_sparse(ring1, V, r).astype(np.int64)
            hist = np.bincount(np.clip(cnt, 0, MAXBIN - 1), minlength=MAXBIN)
            lvl["rings"][str(r)] = {"hist": hist.tolist(), "max": int(cnt.max()),
                                    "mean": float(cnt.mean())}
            msg.append(f"r{r} max={cnt.max()}")
        out["levels"][str(lv)] = lvl
        print(f"  {a.shape} L{lv} V={V:,}: " + "  ".join(msg), flush=True)

    od = Path(a.out_dir); od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.shape}.json").write_text(json.dumps(out))
    print(f"[exact_ring] {a.shape}: wrote {od/(a.shape+'.json')}", flush=True)


if __name__ == "__main__":
    main()

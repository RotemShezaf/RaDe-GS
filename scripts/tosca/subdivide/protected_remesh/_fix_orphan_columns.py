#!/usr/bin/env python3
"""Fix capped orphan-Gaussian distances in gt_partial (TOSCA Gaussian track).

Orphan Gaussians (dup-coord, appended as isolated verts) were assigned the
per-batch Inf->finite_max*2 cap instead of a barycentric distance, because the
CGAL position->index map was last-wins (resolved the shared coordinate to the
isolated orphan). With helper.py now first-wins, recompute each orphan's
barycentric distance from the RAW mesh_batch_cache (finite main-component verts)
and overwrite ONLY the orphan columns in gt_partial. Non-orphan data untouched.

Backs up the original batch files to gt_partial/orig_pre_orphanfix/ and writes a
marker. Idempotent (skips if marker present, unless --force).
"""
import sys, os, json, glob, shutil, argparse
ROOT = "/home/rotem.shezaf/RaDe-GS"
sys.path.insert(0, ROOT)
import numpy as np
from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
    find_closest_mesh_faces_barycentric_cgal)

MARKER = "orphan_fix_applied.json"


def fix_sweep(sw, force=False):
    gd = os.path.join(sw, "geodesic_distance")
    pdir = os.path.join(gd, "gt_partial")
    marker = os.path.join(pdir, MARKER)
    if os.path.exists(marker) and not force:
        return {"status": "skip_already_fixed"}

    md = np.load(os.path.join(gd, "embedded_mesh", "geodesic_mesh_data.npz"), allow_pickle=True)
    V = md["vertices"]; F = md["faces"]
    orphan = (md["orphan_gaussian_mask"].astype(bool)
              if "orphan_gaussian_mask" in md.files else None)
    if orphan is None or not orphan.any():
        return {"status": "no_orphans"}
    om_idx = np.where(orphan)[0]

    pfiles = sorted(glob.glob(os.path.join(pdir, "sources_batch_*.npz")))
    cfiles = sorted(glob.glob(os.path.join(gd, "mesh_batch_cache", "mesh_batch_*.npz")))
    if not pfiles or not cfiles:
        return {"status": "missing_files"}

    # orphan barycentric face verts (FIXED first-wins find_closest) from orphan centres
    gpos = np.load(pfiles[0])["gaussian_positions"]
    fv, bw = find_closest_mesh_faces_barycentric_cgal(
        gaussian_centers=gpos[om_idx], mesh_vertices=V, mesh_faces=F,
        return_distances=False)
    fv = np.asarray(fv, np.int64); bw = np.asarray(bw, np.float64)

    # index mesh_batch_cache by source-index set
    mbc = []
    for cf in cfiles:
        d = np.load(cf, mmap_mode="r")
        mbc.append((set(np.asarray(d["source_indices"]).tolist()),
                    np.asarray(d["source_indices"]).astype(np.int64), cf))

    bdir = os.path.join(pdir, "orig_pre_orphanfix")
    os.makedirs(bdir, exist_ok=True)
    stats = {"n_orphans": int(len(om_idx)), "batches": [], "om_idx": om_idx.tolist()}
    for pf in pfiles:
        pd = np.load(pf)
        si_gt = pd["source_indices"].astype(np.int64)
        # find matching mesh_batch_cache file
        match = next((m for m in mbc if m[0] == set(si_gt.tolist())), None)
        if match is None:
            return {"status": f"no_mbc_match_for_{os.path.basename(pf)}"}
        si_mbc, cf = match[1], match[2]
        dist = np.load(cf, mmap_mode="r")["distances"]   # (B, V), raw (Inf at orphans)
        # row permutation: mbc row order -> gt source order
        pos = {int(v): r for r, v in enumerate(si_mbc)}
        perm = np.array([pos[int(v)] for v in si_gt], dtype=np.int64)
        # barycentric over the orphan face verts (finite main-component dists)
        cols = np.unique(fv)
        sub = np.asarray(dist[:, cols])[perm]            # (B, n_cols) in gt order
        cmap = {int(c): j for j, c in enumerate(cols)}
        def cv(vidx): return sub[:, [cmap[int(v)] for v in vidx]]
        new_orph = (cv(fv[:, 0]) * bw[:, 0][None, :]
                    + cv(fv[:, 1]) * bw[:, 1][None, :]
                    + cv(fv[:, 2]) * bw[:, 2][None, :])   # (B, n_orphan)
        n_inf = int((~np.isfinite(new_orph)).sum())
        # backup once
        bak = os.path.join(bdir, os.path.basename(pf))
        if not os.path.exists(bak):
            shutil.copy2(pf, bak)
        # overwrite orphan columns
        data = {k: pd[k] for k in pd.files}
        old = data["geodesic_distances"][:, om_idx].copy()
        data["geodesic_distances"][:, om_idx] = new_orph
        np.savez(pf, **data)
        stats["batches"].append({
            "file": os.path.basename(pf),
            "old_min": float(np.nanmin(old)), "old_max": float(np.nanmax(old)),
            "new_min": float(np.nanmin(new_orph)), "new_max": float(np.nanmax(new_orph)),
            "new_inf": n_inf,
        })
    stats["status"] = "fixed"
    stats["all_new_finite"] = all(b["new_inf"] == 0 for b in stats["batches"])
    json.dump(stats, open(marker, "w"), indent=2, default=float)
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    r = fix_sweep(a.sweep, a.force)
    shape = a.sweep.rstrip("/").split("/")[-4] if "/" in a.sweep else a.sweep
    print(f"{shape}/{os.path.basename(a.sweep)}: {r.get('status')} "
          f"orphans={r.get('n_orphans','-')} all_finite={r.get('all_new_finite','-')}")
    if r.get("batches"):
        for b in r["batches"]:
            print(f"   {b['file']}: old[{b['old_min']:.1f},{b['old_max']:.1f}] "
                  f"-> new[{b['new_min']:.1f},{b['new_max']:.1f}] inf={b['new_inf']}")


if __name__ == "__main__":
    main()

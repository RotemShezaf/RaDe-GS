#!/usr/bin/env python3
"""Validate that EVERY Gaussian's projected center sits at its gaussian_vertex_index
in the remeshed mesh — kept (pinned) AND appended orphans — across a sources list.

For each sweep:
  remeshed:  embedded_mesh/geodesic_mesh_data.npz  -> V, gaussian_vertex_indices, orphan_gaussian_mask
  reference: embedded_mesh.bak_pre_protected/...    -> V_in, gaussian_vertex_indices (pre-remesh embed)
Checks (per sweep):
  - indices COMPLETE: len(gi_out) == len(gi_ref) == n_gaussians (none lost)
  - indices IN-RANGE: all gi_out < len(V_out)
  - POSITION MATCH:   max|V_out[gi_out] - V_ref[gi_ref]| ~ 0  (kept pinned + orphans at embed pos)
  - ORPHANS isolated: orphan vertices appear in no face (valence-0) and are NOT in main component
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

ROOT = Path("/home/rotem.shezaf/RaDe-GS")


def check_one(sweep: Path):
    base = sweep / "geodesic_distance"
    em = base / "embedded_mesh" / "geodesic_mesh_data.npz"
    ref = base / "embedded_mesh.bak_pre_protected" / "geodesic_mesh_data.npz"
    r = {"sweep": f"{sweep.parts[sweep.parts.index('ncc_3d_texture')+1]}/{sweep.name}"}
    if not em.exists():
        return {**r, "status": "MISSING", "note": "no remeshed npz"}
    d = np.load(em, allow_pickle=True, mmap_mode="r")
    V = d["vertices"]; gi = np.asarray(d["gaussian_vertex_indices"])
    om = np.asarray(d["orphan_gaussian_mask"]).astype(bool) if "orphan_gaussian_mask" in d else np.zeros(len(gi), bool)
    n_v = V.shape[0]
    r["n_gauss"] = int(len(gi)); r["n_orphan"] = int(om.sum())
    r["in_range"] = bool((gi >= 0).all() and (gi < n_v).all())
    # position match vs pre-remesh embed (the reference projected centers)
    if ref.exists():
        dr = np.load(ref, allow_pickle=True, mmap_mode="r")
        Vr = dr["vertices"]; gir = np.asarray(dr["gaussian_vertex_indices"])
        r["complete"] = bool(len(gi) == len(gir))
        if r["complete"] and r["in_range"]:
            pos_out = np.asarray(V[gi]); pos_ref = np.asarray(Vr[gir])
            err = np.abs(pos_out - pos_ref).max(axis=1)
            r["max_pos_err"] = float(err.max())
            r["n_pos_mismatch"] = int((err > 1e-6).sum())
            # orphan-specific
            if om.any():
                r["orphan_max_pos_err"] = float(err[om].max())
    else:
        r["complete"] = None; r["note"] = "no bak reference"
    # orphans isolated (valence-0): need faces — count via face usage
    if om.any():
        F = np.asarray(d["faces"])
        used = np.zeros(n_v, bool); used[np.unique(F)] = True
        orphan_v = gi[om]
        r["orphans_isolated"] = bool((~used[orphan_v]).all())
        if "main_component_vertex_mask" in d:
            mm = np.asarray(d["main_component_vertex_mask"]).astype(bool)
            r["orphans_outside_main"] = bool((~mm[orphan_v]).all())
    ok = (r.get("in_range") and (r.get("complete") in (True, None))
          and (r.get("n_pos_mismatch", 0) == 0)
          and (r.get("orphans_isolated", True)))
    r["status"] = "OK" if ok else "FAIL"
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", required=True)
    args = ap.parse_args()
    rows = []
    for ln in Path(args.sources).read_text().splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        rows.append(check_one(Path(s)))
    ok = [r for r in rows if r["status"] == "OK"]
    bad = [r for r in rows if r["status"] not in ("OK",)]
    tot_g = sum(r.get("n_gauss", 0) for r in rows)
    tot_o = sum(r.get("n_orphan", 0) for r in rows)
    max_err = max((r.get("max_pos_err", 0) or 0) for r in rows) if rows else 0
    print(f"=== Gaussian-index validation: {len(ok)}/{len(rows)} OK ===")
    print(f"gaussians total: {tot_g:,}   orphans: {tot_o:,}   max position error: {max_err:.2e}")
    print(f"all indices in-range: {all(r.get('in_range') for r in rows)}")
    print(f"all complete (no lost gaussians): {all(r.get('complete') in (True, None) for r in rows)}")
    print(f"all orphans isolated (valence-0): {all(r.get('orphans_isolated', True) for r in rows)}")
    print(f"all orphans outside main component: {all(r.get('orphans_outside_main', True) for r in rows)}")
    if bad:
        print(f"\nFAILURES ({len(bad)}):")
        for r in bad:
            print(f"  {r['sweep']}: {r['status']}  {json.dumps({k:v for k,v in r.items() if k not in ('sweep','status')})}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())

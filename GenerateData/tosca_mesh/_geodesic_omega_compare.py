"""Geodesic ω-comparison on cat0 high family (source-only pinning):

    ω=0   -> interpolating: coarse levels are exact subsets -> EXACT geodesic
            transfer, but the mesh is rougher (faceting inflates geodesics).
    ω=0.4 -> approximating + source pinning: smoother mesh, but coarse-level
            transfer is BARYCENTRIC (interpolated) -> some transfer error.

Both pipelines compute exact VTP on a "finest" level then transfer DOWN.

Part A — delivered-vs-reference geodesic error at a coarse level:
    delivered(L_coarse) = barycentric interp of VTP@finest (446k) onto L_coarse
                          (for ω=0 this auto-reduces to the exact subset value)
    reference(L_coarse) = barycentric interp of VTP@ref (1.78M) onto L_coarse
    error = |delivered - reference|   (per ω; lower = the cheaper finest suffices)

Part B — roughness -> geodesic inflation + resolution convergence:
    source-source (S×S) geodesics at finest(446k) and ref(1.78M) per ω.
    inflation  = (D_ref[ω=0] - D_ref[ω=0.4]) / D_ref[ω=0.4]   (ω=0 rougher?)
    convergence= |D_finest - D_ref| / D_ref                    (resolution stable?)

Run (CPU, heavy VTP -> srun):
  python -u GenerateData/tosca_mesh/_geodesic_omega_compare.py \
      --sources 32 --coarse_steps 1 --deliver_steps 2 --ref_steps 3
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from joblib import Parallel, delayed

from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh.mesh_geodesic_lib import (compute_geodesic,
                                                       farthest_point_sample)
from GenerateData.utils.mesh_subdivision import butterfly_subdivide

# VTP returns a huge sentinel (~1e100) for vertices unreachable from a source
# (disconnected specks). Anything above this is not a real geodesic.
BIG = 1e8


def load(p):
    m = trimesh.load(str(p), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def build_pinned(V0, F0, steps, omega, pin_idx, pin_pos):
    """Butterfly family with source-only pinning (sources held byte-exact)."""
    fam = [(np.asarray(V0, np.float64), np.asarray(F0, np.int64))]
    for _ in range(steps):
        v, f = butterfly_subdivide(fam[-1][0], fam[-1][1], 1, omega=omega)
        v = np.asarray(v, np.float64)
        v[pin_idx] = pin_pos
        fam.append((v, np.asarray(f, np.int64)))
    return fam


def bary_eval(geo, Vq, Vt, Ft):
    """Barycentric-interpolate per-source geodesic ``geo`` (S, |Vt|) onto query
    points ``Vq`` over surface (Vt, Ft).  Returns (S, |Vq|).  For a query that
    is exactly a target vertex the weights are [1,0,0] -> exact value."""
    from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
        find_closest_mesh_faces_barycentric_cgal,
    )
    fv, bary = find_closest_mesh_faces_barycentric_cgal(
        np.asarray(Vq, np.float64), np.asarray(Vt, np.float64), np.asarray(Ft, np.int64))
    g = geo[:, fv]                      # (S, Q, 3)
    return (g * bary[None]).sum(-1)     # (S, Q)


def run_omega(omega, Vh, Fh, src_idx, coarse_steps, deliver_steps, ref_steps, diag):
    """Build the pinned family, VTP at finest(=deliver) and ref levels, and
    return small metric arrays only (no giant geodesic fields)."""
    t0 = time.time()
    pin_pos = np.asarray(Vh, np.float64)[src_idx]
    fam = build_pinned(Vh, Fh, ref_steps, omega, src_idx, pin_pos)
    Vc, Fc = fam[coarse_steps]
    Vd, Fd = fam[deliver_steps]
    Vr, Fr = fam[ref_steps]

    geo_d = compute_geodesic(Vd, Fd, src_idx, method="vtp", verbose=False)   # (S, |Vd|)
    geo_r = compute_geodesic(Vr, Fr, src_idx, method="vtp", verbose=False)   # (S, |Vr|)

    delivered = bary_eval(geo_d, Vc, Vd, Fd)     # (S, |Vc|)
    reference = bary_eval(geo_r, Vc, Vr, Fr)     # (S, |Vc|)

    # mask sentinel/unreachable entries (disconnected specks) before any stats
    valid = (delivered < BIG) & (reference < BIG)
    n_invalid = int((~valid).sum())
    err = np.abs(delivered - reference)[valid]
    ref_v = reference[valid]
    thr = 0.02 * float(ref_v.max())
    rel = err[ref_v > thr] / ref_v[ref_v > thr] * 100.0
    absb = err / diag * 100.0

    def stats(a):
        a = np.asarray(a, np.float64)
        if a.size == 0:
            return dict(median=0.0, p95=0.0, max=0.0, mean=0.0)
        return dict(median=float(np.median(a)), p95=float(np.percentile(a, 95)),
                    max=float(a.max()), mean=float(a.mean()))

    D_d = geo_d[:, src_idx]                       # (S, S) source-source @ finest
    D_r = geo_r[:, src_idx]                       # (S, S) source-source @ ref
    return dict(omega=omega, secs=time.time() - t0,
                n_coarse=int(len(Vc)), n_deliver=int(len(Vd)), n_ref=int(len(Vr)),
                n_invalid=n_invalid, n_total=int(valid.size),
                geo_max=float(ref_v.max()),
                err_abs_pctbbox=stats(absb), err_rel_pct=stats(rel),
                D_d=D_d, D_r=D_r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="cat0")
    ap.add_argument("--data_root", default="TrainData/TOSCA")
    ap.add_argument("--sources", type=int, default=32)
    ap.add_argument("--coarse_steps", type=int, default=1)   # 112k
    ap.add_argument("--deliver_steps", type=int, default=2)  # 446k (finest used)
    ap.add_argument("--ref_steps", type=int, default=3)      # 1.78M (reference)
    ap.add_argument("--omegas", default="0.0,0.4")
    ap.add_argument("--out_json", default="GenerateData/tosca_mesh/_geodesic_omega_compare.json")
    args = ap.parse_args()

    omegas = [float(x) for x in args.omegas.split(",")]
    DATA = Path(args.data_root)
    meshes = mll.list_shape_meshes(args.shape, DATA)
    high = sorted(meshes, key=lambda m: m["n_verts"])[1]
    Vh, Fh = load(high["path"])
    low = min(meshes, key=lambda m: m["n_verts"])
    Vl, _ = load(low["path"])
    allv = np.vstack([Vl, Vh])
    diag = float(np.linalg.norm(allv.max(0) - allv.min(0)))
    src_idx = farthest_point_sample(Vh, args.sources, seed=0)

    print(f"shape={args.shape}  high base={high['path'].name} ({len(Vh):,})  "
          f"sources={len(src_idx)}  diag={diag:.3f}")
    print(f"levels: coarse=+{args.coarse_steps}  deliver(finest)=+{args.deliver_steps}  "
          f"ref=+{args.ref_steps}  omegas={omegas}", flush=True)

    t0 = time.time()
    res = Parallel(n_jobs=len(omegas), verbose=10)(
        delayed(run_omega)(w, Vh, Fh, src_idx, args.coarse_steps,
                           args.deliver_steps, args.ref_steps, diag)
        for w in omegas)
    per = ", ".join(f"omega={r['omega']}:{r['secs']:.0f}s" for r in res)
    print(f"\n[done] {time.time() - t0:.1f}s  ({per})", flush=True)
    by = {r["omega"]: r for r in res}

    print("\n=== Part A: delivered(finest=+{}) vs reference(+{}) geodesic error at coarse +{} ==="
          .format(args.deliver_steps, args.ref_steps, args.coarse_steps))
    print(f"  {'omega':>6}{'n_coarse':>10}{'geoMax':>9}{'unreach':>9}"
          f"{'relMed%':>9}{'relP95%':>9}{'relMax%':>9}"
          f"{'absMed%bb':>11}{'absP95%bb':>11}{'absMax%bb':>11}")
    for w in omegas:
        r = by[w]
        ra, ab = r["err_rel_pct"], r["err_abs_pctbbox"]
        unreach = f"{r['n_invalid']}/{r['n_total']}"
        print(f"  {w:6.2f}{r['n_coarse']:10,}{r['geo_max']:9.2f}{unreach:>9}"
              f"{ra['median']:9.3f}{ra['p95']:9.3f}{ra['max']:9.3f}"
              f"{ab['median']:11.4f}{ab['p95']:11.4f}{ab['max']:11.4f}")
    print("  (ω=0 error = pure finest-resolution gap, exact subset transfer; "
          "ω=0.4 error = that + barycentric interpolation)")

    print("\n=== Part B: source-source geodesics (S×S, off-diagonal) ===")
    off = ~np.eye(len(src_idx), dtype=bool)
    # resolution convergence per omega: |finest - ref| / ref  (mask sentinels)
    for w in omegas:
        r = by[w]
        d, rr = r["D_d"][off], r["D_r"][off]
        m = (d < BIG) & (rr < BIG) & (rr > 0)
        conv = np.abs(d[m] - rr[m]) / rr[m] * 100.0
        print(f"  ω={w:.2f} convergence |+{args.deliver_steps} - +{args.ref_steps}|/+{args.ref_steps}: "
              f"median={np.median(conv):.3f}%  p95={np.percentile(conv,95):.3f}%  "
              f"mean={conv.mean():.3f}%  (pairs={m.sum()})")
    # inflation: ω=0 (rough) vs ω=0.4 (smooth) at the reference level
    if 0.0 in by and max(omegas) > 0:
        ws = max(omegas)
        Dr0 = by[0.0]["D_r"][off]
        Drs = by[ws]["D_r"][off]
        m = (Dr0 < BIG) & (Drs < BIG) & (Drs > 0)
        infl = (Dr0[m] - Drs[m]) / Drs[m] * 100.0
        print(f"\n  inflation (ω=0 vs ω={ws:.1f}) at ref +{args.ref_steps}: "
              f"median={np.median(infl):.3f}%  mean={infl.mean():.3f}%  "
              f"(positive => ω=0 geodesics longer = roughness inflation)")

    out = dict(shape=args.shape, omegas=omegas, sources=int(len(src_idx)), bbox_diag=diag,
               coarse_steps=args.coarse_steps, deliver_steps=args.deliver_steps,
               ref_steps=args.ref_steps,
               results=[{k: (v.tolist() if isinstance(v, np.ndarray) else v)
                         for k, v in r.items()} for r in res])
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out_json}")
    print("DONE")


if __name__ == "__main__":
    main()

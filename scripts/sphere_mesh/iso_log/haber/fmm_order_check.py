#!/usr/bin/env python3
"""Step E-3 (plan_haber_h_embedding_correction_2026-12-01): why does the repo FMM
measure an order below 1 on the unit spheres?

Reads the cached FMM baselines (geodesic_baselines/fmm.npz) of the held-out spheres
on the doubling ladder, compares them with the analytic great-circle distance and
(1) fits  C h^p,  a h,  and  a h + b h log(1/h)  to the per-level MAE,
(2) reports the local slope between consecutive levels next to the slope the
    h log(1/h) law predicts, 1 - 1/log(1/h) (for a = 0),
(3) bins the signed error by distance from the source, and
(4) reports (u - u_FMM)/h per level (the correction label of Eldad's Question 2).
CPU only.  Usage:  python scripts/sphere_mesh/iso_log/haber/fmm_order_check.py
"""
import argparse, glob, json, os, re
import numpy as np
import trimesh

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="TrainData/Sphere/mesh_multilevel_iso")
ap.add_argument("--shapes", default="80-99")
ap.add_argument("--out", default="scripts/sphere_mesh/iso_log/haber/fmm_order_check.json")
a = ap.parse_args()
lo, hi = map(int, a.shapes.split("-"))
levels = sorted([d for d in os.listdir(f"{a.root}/sphere{lo}") if d.startswith("level_")],
                key=lambda d: int(d.split("_")[1]))
rows = []
for d in levels:
    H, MAE, LINF, SIGNED, UC_MAE, UC_MAX, BINS = [], [], [], [], [], [], []
    for s in range(lo, hi + 1):
        p = f"{a.root}/sphere{s}/{d}"
        f = f"{p}/geodesic_baselines/fmm.npz"
        if not os.path.exists(f):
            continue
        z = np.load(f)
        m = trimesh.load(f"{p}/mesh.ply", process=False)
        v = np.asarray(m.vertices, dtype=np.float64)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        h = float(m.edges_unique_length.mean())
        src = int(z["source_local_idx"][0])
        gt = np.arccos(np.clip(v @ v[src], -1.0, 1.0))
        e = z["dists"][0].astype(np.float64) - gt
        ok = np.isfinite(e)
        e, g = e[ok], gt[ok]
        H.append(h); MAE.append(np.abs(e).mean()); LINF.append(np.abs(e).max())
        SIGNED.append(e.mean()); UC_MAE.append(np.abs(e).mean() / h); UC_MAX.append(np.abs(e).max() / h)
        edges = np.linspace(0, np.pi, 7)
        BINS.append([np.abs(e[(g >= edges[i]) & (g < edges[i + 1])]).mean()
                     if ((g >= edges[i]) & (g < edges[i + 1])).any() else np.nan for i in range(6)])
    if not H:
        continue
    rows.append(dict(level=d, n=len(H), h=float(np.mean(H)), mae=float(np.mean(MAE)),
                     linf=float(np.mean(LINF)), signed=float(np.mean(SIGNED)),
                     uc_mae=float(np.mean(UC_MAE)), uc_max=float(np.mean(UC_MAX)),
                     bins=[float(x) for x in np.nanmean(np.array(BINS), axis=0)]))
rows.sort(key=lambda r: r["h"])
h = np.array([r["h"] for r in rows]); e = np.array([r["mae"] for r in rows])
print(f"{'level':18s} {'n':>3s} {'h':>8s} {'MAE':>10s} {'signed':>10s} {'Linf':>10s} "
      f"{'|uC| mean':>9s} {'|uC| max':>9s} {'slope':>6s} {'1-1/ln(1/h)':>11s}")
for i, r in enumerate(rows):
    sl = np.log(e[i + 1] / e[i]) / np.log(h[i + 1] / h[i]) if i + 1 < len(rows) else np.nan
    hm = np.sqrt(h[i] * h[i + 1]) if i + 1 < len(rows) else np.nan
    pred = 1 - 1 / np.log(1 / hm) if i + 1 < len(rows) and hm < 1 else np.nan
    print(f"{r['level']:18s} {r['n']:3d} {r['h']:8.5f} {r['mae']:10.3e} {r['signed']:10.3e} "
          f"{r['linf']:10.3e} {r['uc_mae']:9.3f} {r['uc_max']:9.3f} {sl:6.2f} {pred:11.2f}")

def fit(mask, name):
    hh, ee = h[mask], e[mask]
    out = {}
    # power law
    A = np.vstack([np.log(hh), np.ones_like(hh)]).T
    c, *_ = np.linalg.lstsq(A, np.log(ee), rcond=None)
    r_pow = np.sqrt(np.mean((A @ c - np.log(ee)) ** 2))
    # a h  (pure first order), least squares in relative error
    a1 = np.sum(ee / hh) / len(hh)
    r_lin = np.sqrt(np.mean(np.log(a1 * hh / ee) ** 2))
    # a h + b h log(1/h): linear in (a, b) on e/h
    B = np.vstack([np.ones_like(hh), np.log(1 / hh)]).T
    ab, *_ = np.linalg.lstsq(B, ee / hh, rcond=None)
    r_log = np.sqrt(np.mean(np.log(np.maximum((B @ ab) * hh, 1e-300) / ee) ** 2))
    print(f"[{name}] power law: p = {c[0]:.2f} (rms log-residual {r_pow:.3f}) | "
          f"a h: a = {a1:.3f} (rms {r_lin:.3f}) | "
          f"a h + b h ln(1/h): a = {ab[0]:.3f}, b = {ab[1]:.3f} (rms {r_log:.3f})")
    out.update(p=float(c[0]), rms_pow=float(r_pow), a_lin=float(a1), rms_lin=float(r_lin),
               a=float(ab[0]), b=float(ab[1]), rms_log=float(r_log))
    return out

fits = {"all": fit(np.ones_like(h, bool), "all levels"),
        "h<0.3": fit(h < 0.3, "h < 0.3"),
        "h<0.1": fit(h < 0.1, "h < 0.1")}
print("\nmean |error| by distance from the source (6 equal bins of [0, pi]):")
for r in rows:
    print(f"  {r['level']:18s} " + " ".join(f"{x:9.2e}" for x in r["bins"]))
json.dump(dict(root=a.root, shapes=a.shapes, rows=rows, fits=fits), open(a.out, "w"), indent=1)
print(f"\nwritten: {a.out}")

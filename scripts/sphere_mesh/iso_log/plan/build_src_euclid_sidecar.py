#!/usr/bin/env python3
"""Side-car column `src_euclid` for an existing patch dataset — no regeneration.

plan_experiment_run_E1_E3_2026-12-17, E3(b) / P6: the additive factorization
u = |x - x0| + u1 needs, for every neighbour slot of every stored example, the Euclidean
distance to the source RELATIVE to the target's:  (e_i - e_T) / s  with e = |x - x0| and
s the Stage-1 scale of the level (mean edge length). The patch rows do not store the
source, so each row is IDENTIFIED from the mesh and the stored ground truth:

  1. target vertex T      : the row's absolute mesh size `h_local` equals the per-vertex
                            mean edge length of exactly one vertex of the level;
  2. neighbour vertices   : x_T + s * xyz_slot is a mesh vertex (KD-tree, < 1e-9);
  3. source k (of the 128): the stored shifted geodesics of the visited neighbours and
                            the stored label are reproduced by dvert[k] to < 1e-12
                            (all visited slots, plus the visited / not-visited pattern);
                            close candidates are checked against all 128 sources —
                            there also on the stored global FMM values of all 72 slots
                            (cache fmm_dvert.npz) — and exactly one must reproduce the row.

A row that cannot be identified uniquely stops the build (Suspicious Data Policy).
The side-car is float64, shape (rows of the data file, saved cap + 1): one value per
saved neighbour slot, then the target's own value (0). It is read by the loader key
`sidecar_columns` (DataSets/gaussian_dataset.py).

    # proof on a few parts (prints the reconstruction residuals, writes nothing)
    python scripts/sphere_mesh/iso_log/plan/build_src_euclid_sidecar.py --verify_parts 6
    # regenerate N identified rows through create_train_example and compare everything
    python scripts/sphere_mesh/iso_log/plan/build_src_euclid_sidecar.py --regen_check sphere0/level_6_v865
    # full build (run on a compute node:  srun --cpus-per-task=32 ...)
    python scripts/sphere_mesh/iso_log/plan/build_src_euclid_sidecar.py --workers 30

Output: TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_k4_hfmm_se/
            src_euclid_ring4.npy, src_euclid_summary.json
and the dataset config
    DataSets/configs/sphere/mesh_multilevel_iso_log_k4_hfmm_se/combined_sphere_iso_log_mm_80_k4_hfmm_se.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
PATCHES = ROOT / "TrainData/datasets/gaussian_patches"
MESH_ROOT = ROOT / "TrainData/Sphere/mesh_multilevel_iso_log"
SRC = PATCHES / "sphere_iso_log_mm_80_k4_hfmm"
OUT_NAME = "sphere_iso_log_mm_80_k4_hfmm_se"
OUT_DIR = PATCHES / OUT_NAME
OUT_FILE = OUT_DIR / "src_euclid_ring4.npy"
CFG_DIR = ROOT / "DataSets/configs/sphere/mesh_multilevel_iso_log_k4_hfmm_se"
CAP, ENTRY, MASK = 72, 8, -10.0           # xyz3, geo_center, fmm, h_local, h_rel, geo
PT0 = CAP * ENTRY                          # point: xyz3, geo_center, fmm, h_local, h_rel
COL_H_LOCAL, COL_H_REL, COL_TARGET = PT0 + 5, PT0 + 6, PT0 + 8
TOL = 1e-9          # positions
TOL_EXACT = 1e-12   # stored geodesics / label reproduced by the identified source
FMM_CACHE = {}      # (shape, level) -> (S, V) global FMM solutions (tie-breaker)


def load_parts():
    man = json.loads((SRC / "_parts_manifest.json").read_text())
    parts, start = [], 0
    for p in man["parts"]:
        parts.append((p["shape"], p["level"], start, int(p["rows"])))
        start += int(p["rows"])
    f = sorted((SRC / "all").glob("gaussian_examples_ring4_n*.npy"))
    assert len(f) == 1, f
    return parts, f[0], start


def load_level(shape: str, level: str):
    import trimesh
    from GenerateData.utils.data_generation_utils import mean_edge_length_per_vertex
    d = MESH_ROOT / shape / level
    m = trimesh.load(str(d / "mesh.ply"), process=False)
    pos = np.asarray(m.vertices, dtype=np.float64)
    faces = np.asarray(m.faces, dtype=np.int64)
    gz = np.load(d / "gt_geodesic.npz")
    hv = np.asarray(mean_edge_length_per_vertex(pos, faces), dtype=np.float64)
    src = gz["source_vertex_indices"].astype(np.int64)
    fz = np.load(d / "fmm_dvert.npz")
    if not np.array_equal(fz["source_vertex_indices"], src):
        raise RuntimeError(f"fmm cache of {d} was built for other sources")
    FMM_CACHE[(shape, level)] = fz["dvert_fmm"].astype(np.float64)
    return pos, faces, gz["dvert"].astype(np.float64), src, hv


def identify(rows: np.ndarray, pos, dvert, src, hv, fmm=None):
    """Identify (target, neighbour vertices, source) of every row and return the
    side-car block plus the residuals of the reconstruction."""
    from scipy.spatial import cKDTree
    R = len(rows)
    s = float(hv.mean())                                   # Stage-1 scale (nn_mean = 1)
    # 1. target vertex from h_local (exact float match, must be unique)
    order = np.argsort(hv)
    hs = hv[order]
    if not (np.diff(hs) > 0).all():
        raise RuntimeError("two vertices share the same mean edge length: target not unique")
    h_pt = rows[:, COL_H_LOCAL]
    j = np.searchsorted(hs, h_pt)
    j = np.clip(j, 0, len(hs) - 1)
    if not (hs[j] == h_pt).all():
        raise RuntimeError("SUSPICIOUS: a row's h_local is not a vertex value of this mesh")
    T = order[j]
    r_hrel = float(np.abs(rows[:, COL_H_REL] * s - h_pt).max())
    # 2. neighbour vertices from the stored relative positions
    nb = rows[:, :PT0].reshape(R, CAP, ENTRY)
    q = pos[T][:, None, :] + s * nb[:, :, 0:3]
    dist, N = cKDTree(pos).query(q.reshape(-1, 3))
    r_xyz = float(dist.max())
    if r_xyz > TOL:
        raise RuntimeError(f"SUSPICIOUS: neighbour position off the mesh by {r_xyz:.3e}")
    N = N.reshape(R, CAP)
    # 3. source: reproduce the stored shifted geodesics of the visited neighbours
    geo = nb[:, :, 7]
    valid = geo != MASK
    if not valid.any(axis=1).all():
        raise RuntimeError("row without a visited neighbour")
    t = rows[:, COL_TARGET]
    vf = np.where(valid, geo, np.inf)
    j_min = vf.argmin(axis=1)                              # the neighbour with u = min_input
    ar = np.arange(R)
    DT = dvert[:, T]                                       # (S, R)
    # candidate by the gap target - closest visited neighbour (stored: t - 0 = t)
    gap = DT - dvert[:, N[ar, j_min]]                      # (S, R) = u_T - u_min
    res = np.abs(gap - s * t[None, :])
    k = res.argmin(axis=0)
    best = res[k, ar]
    res2 = res.copy()
    res2[k, ar] = np.inf
    second = res2.min(axis=0)
    # full verification with the chosen source (and resolution of near-ties)
    def full_residual(kk):
        Dn = dvert[kk[:, None], N]                         # (R, CAP)
        Dt = dvert[kk, T]
        m = np.where(valid, Dn, np.inf).min(axis=1)
        rec = (Dn - m[:, None]) / s
        r_geo = np.where(valid, np.abs(rec - geo), 0.0).max(axis=1)
        r_t = np.abs((Dt - m) / s - t)
        bad_pattern = (valid & (Dn > Dt[:, None] + 1e-12)).any(axis=1)
        return np.maximum(r_geo, r_t), bad_pattern, m
    r_full, bad, m = full_residual(k)
    # The right source reproduces the row to round-off (observed: exactly). Any row
    # that is not reproduced that well, or whose single-gap choice had a close second
    # candidate, is checked against ALL sources on ALL its visited slots, and exactly
    # one source must reproduce it.
    retry = (r_full > TOL_EXACT) | bad | (second < 1e-8)
    if retry.any():
        idx = np.where(retry)[0]
        best_r = np.full(len(idx), np.inf)
        best_k = k[idx].copy()
        n_match = np.zeros(len(idx), dtype=int)
        # Tie-breaker: when the target's only visited neighbours lie on the geodesic
        # from a second source (the triangle inequality is an equality to round-off),
        # the visited values alone cannot tell the two sources apart. The stored
        # global FMM values of ALL 72 slots and of the target can.
        fmm_n = nb[idx][:, :, 4]
        fmm_t = rows[idx, PT0 + 4]
        for kk in range(dvert.shape[0]):
            rr, bb, mm_k = full_residual_sub(dvert, N[idx], T[idx], valid[idx], geo[idx], t[idx], s, kk)
            ok = (rr <= TOL_EXACT) & ~bb
            if fmm is not None:
                rf = np.maximum(
                    np.abs((fmm[kk][N[idx]] - mm_k[:, None]) / s - fmm_n).max(axis=1),
                    np.abs((fmm[kk][T[idx]] - mm_k) / s - fmm_t))
                ok &= rf <= TOL
                rr = np.where(rf <= TOL, rr, np.inf)
            n_match += ok
            better = (rr < best_r) & ~bb
            best_r[better] = rr[better]
            best_k[better] = kk
        if (n_match != 1).any():
            raise RuntimeError(f"SUSPICIOUS: {int((n_match != 1).sum())} row(s) are reproduced by "
                               f"{sorted(set(n_match[n_match != 1].tolist()))} sources instead of "
                               "exactly one — the source of the row is not identified")
        k[idx] = best_k
        r_full, bad, m = full_residual(k)
    if (r_full > TOL_EXACT).any() or bad.any():
        raise RuntimeError(f"SUSPICIOUS: {int((r_full > TOL_EXACT).sum())} row(s) not reproduced by any "
                           f"stored source (worst residual {r_full.max():.3e})")
    ambiguous = int((second < 1e-8).sum())
    # side-car: (e_i - e_T) / s for every slot, then the target's own value (0)
    x0 = pos[src[k]]                                       # (R, 3)
    e_T = np.linalg.norm(pos[T] - x0, axis=1)
    e_N = np.linalg.norm(pos[N] - x0[:, None, :], axis=2)
    side = np.empty((R, CAP + 1), dtype=np.float64)
    side[:, :CAP] = (e_N - e_T[:, None]) / s
    side[:, CAP] = 0.0
    # sanity on a unit sphere: chord = 2 sin(d / 2) of the analytic distance
    r_chord = float(np.abs(e_T - 2.0 * np.sin(dvert[k, T] / 2.0)).max())
    stats = dict(rows=R, scale=s, res_h_rel=r_hrel, res_xyz=r_xyz, res_geo=float(r_full.max()),
                 res_gap_best=float(best.max()), gap_second_min=float(second.min()),
                 retried=int(retry.sum()), near_ties=ambiguous, res_chord=r_chord,
                 u1_max=float((dvert[k, T] - e_T).max()))
    return side, stats, (T, N, k, m)


def full_residual_sub(dvert, N, T, valid, geo, t, s, kk):
    Dn = dvert[kk][N]
    Dt = dvert[kk][T]
    m = np.where(valid, Dn, np.inf).min(axis=1)
    rec = (Dn - m[:, None]) / s
    r_geo = np.where(valid, np.abs(rec - geo), 0.0).max(axis=1)
    r_t = np.abs((Dt - m) / s - t)
    bad = (valid & (Dn > Dt[:, None] + 1e-12)).any(axis=1)
    return np.maximum(r_geo, r_t), bad, m


def do_part(args):
    shape, level, start, rows, data_file, out_file, chunk = args
    if rows == 0:
        return (shape, level, None)
    pos, faces, dvert, src, hv = load_level(shape, level)
    mm = np.load(data_file, mmap_mode="r")
    out = np.load(out_file, mmap_mode="r+") if out_file else None
    agg = None
    for a in range(start, start + rows, chunk):
        b = min(a + chunk, start + rows)
        side, st, _ = identify(np.asarray(mm[a:b]), pos, dvert, src, hv, FMM_CACHE[(shape, level)])
        if out is not None:
            out[a:b] = side
        if agg is None:
            agg = st
        else:
            for key in st:
                if key == "rows":
                    agg[key] += st[key]
                elif key == "gap_second_min":
                    agg[key] = min(agg[key], st[key])
                elif key in ("retried", "near_ties"):
                    agg[key] += st[key]
                elif key != "scale":
                    agg[key] = max(agg[key], st[key])
    if out is not None:
        out.flush()
    return (shape, level, agg)


def regen_check(part: str, n: int, seed: int = 0) -> int:
    """Regenerate n identified rows through the generator's own code path
    (process_single_mesh_level + create_train_example with the `src_euclid` attribute)
    and compare EVERY stored column and the side-car values."""
    import argparse as _ap
    from DataSets.create_tosca_training_patches import process_single_mesh_level
    from DataSets.utils.training_patches_helpers import (GaussianData, PatchConfig,
                                                         create_train_example)
    shape, level = part.split("/")
    parts, data_file, _ = load_parts()
    _, _, start, rows = next(p for p in parts if p[0] == shape and p[1] == level)
    pos, faces, dvert, src, hv = load_level(shape, level)
    mm = np.load(data_file, mmap_mode="r")
    block = np.asarray(mm[start:start + rows])
    side, st, (T, N, k, m) = identify(block, pos, dvert, src, hv, FMM_CACHE[(shape, level)])
    attrs = ["xyz", "geodesic_center", "fmm", "h_local", "h_rel", "src_euclid"]
    a = _ap.Namespace(attributes=attrs, rings=[4], use_geodesic_neighbors=True,
                      geodesic_margin=2, geodesic_n_threads=4, geodesic_method="mmp")
    (gd, positions, _, _, _, normals, _, ring_nbrs, ring1, norm_factor, ppd,
     *_rest, geo_center) = process_single_mesh_level(MESH_ROOT / shape / level, a)
    gdata = GaussianData(positions=positions, scales=None, rotations=None, opacities=None,
                         normals=normals, sh_features=None, per_point_nn_distances=ppd, sdfs=None)
    pcfg = PatchConfig(ring=4, normalization_factor=norm_factor, nn_mean=1, attributes=attrs,
                       use_mahalanobis=False, use_r1_min_val=True, mask_attributes=None,
                       mask_constant=MASK, ring_size_mapping={"euclidean": {4: CAP}},
                       normalize_per_patch=False, disable_outlier_filtering=True,
                       use_geodesic_neighbors=True)
    rng = np.random.default_rng(seed)
    pick = rng.choice(rows, size=min(n, rows), replace=False)
    worst_cols, worst_side, n_slots = 0.0, 0.0, 0
    E9 = ENTRY + 1
    for r in pick:
        kk = int(k[r])
        e = np.linalg.norm(positions - positions[src[kk]], axis=1)
        ex = create_train_example(int(T[r]), dvert[kk], ring_nbrs[4], ring1,
                                  gaussian_data=gdata, patch_config=pcfg,
                                  geo_center_nbrs=geo_center[4],
                                  fmm_distances=gd["fmm_distances"][kk],
                                  src_euclid_distances=e)
        nb = ex[:CAP * E9].reshape(CAP, E9)
        pt = ex[CAP * E9:CAP * E9 + 8]
        stored = block[r, :PT0].reshape(CAP, ENTRY)
        # real slots = everything before the padding duplicates (identical order)
        n_real = len(ring_nbrs[4][int(T[r])])
        reg_disk = np.delete(nb, 7, axis=1)                 # drop the src_euclid column
        worst_cols = max(worst_cols, float(np.abs(reg_disk[:n_real] - stored[:n_real]).max()))
        worst_cols = max(worst_cols, float(np.abs(np.delete(pt, 7) - block[r, PT0:PT0 + 7]).max()),
                         float(np.abs(ex[-2:] - block[r, -2:]).max()))
        worst_side = max(worst_side, float(np.abs(nb[:n_real, 7] - side[r, :n_real]).max()),
                         abs(float(pt[7]) - float(side[r, CAP])))
        n_slots += n_real
    print(f"regeneration check on {part}: {len(pick)} rows, {n_slots} real neighbour slots")
    print(f"  stored columns reproduced by create_train_example: max |diff| = {worst_cols:.3e}")
    print(f"  src_euclid of create_train_example vs side-car:     max |diff| = {worst_side:.3e}")
    ok = worst_cols < 1e-9 and worst_side < 1e-9
    print("  ->", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def write_config() -> Path:
    base = yaml.safe_load((ROOT / "DataSets/configs/sphere/mesh_multilevel_iso_log_k4_hfmm"
                           / "combined_sphere_iso_log_mm_80_k4_hfmm.yaml").read_text())
    base["attributes"] = list(base["attributes"]) + ["src_euclid"]
    base["data_sources"][0]["sidecar_columns"] = {
        "src_euclid": str(OUT_FILE.relative_to(ROOT))}
    base["dataset"]["name"] = (f"{OUT_NAME} (sphere_iso_log_mm_80_k4_hfmm rows + side-car "
                               "column src_euclid = Euclidean distance to the source relative "
                               "to the target's; ring 4)")
    base["output_dir"] = str(OUT_DIR.relative_to(ROOT))
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    out = CFG_DIR / f"combined_{OUT_NAME}.yaml"
    head = (f"# TRAINING config: {OUT_NAME} — the V^4 dataset with the side-car column\n"
            "# `src_euclid` (additive factorization u = |x - x0| + u1,\n"
            "# plan_experiment_run_E1_E3_2026-12-17, E3 b). The patch rows are those of\n"
            "# sphere_iso_log_mm_80_k4_hfmm; nothing is generated from this file. GENERATED by\n"
            "# scripts/sphere_mesh/iso_log/plan/build_src_euclid_sidecar.py -- DO NOT hand-edit.\n")
    out.write_text(head + yaml.safe_dump(base, sort_keys=True, default_flow_style=False))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--verify_parts", type=int, default=0,
                    help="identify N parts spread over the levels, print residuals, write nothing")
    ap.add_argument("--regen_check", default=None, metavar="SHAPE/LEVEL",
                    help="regenerate rows of one part through create_train_example and compare")
    ap.add_argument("--regen_rows", type=int, default=200)
    ap.add_argument("--config_only", action="store_true")
    a = ap.parse_args()
    if a.regen_check:
        return regen_check(a.regen_check, a.regen_rows)
    if a.config_only:
        print("config:", write_config().relative_to(ROOT))
        return 0
    parts, data_file, total = load_parts()
    if a.verify_parts:
        lv = sorted({p[1] for p in parts}, key=lambda l: int(l.split("_")[1]))
        sel = [next(p for p in parts if p[1] == l and p[3] > 0) for l in lv][: a.verify_parts]
        for shape, level, start, rows in sel:
            t0 = time.time()
            _, _, st = do_part((shape, level, start, min(rows, 20000), data_file, None, a.chunk))
            print(f"{shape}/{level}: {st['rows']} rows in {time.time() - t0:.1f}s  "
                  f"xyz {st['res_xyz']:.1e}  geodesics+label {st['res_geo']:.1e}  "
                  f"h_rel {st['res_h_rel']:.1e}  chord-vs-2sin(d/2) {st['res_chord']:.1e}  "
                  f"2nd-best source gap {st['gap_second_min']:.1e}  retried {st['retried']}")
        return 0

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    mm = np.lib.format.open_memmap(OUT_FILE, mode="w+", dtype=np.float64, shape=(total, CAP + 1))
    del mm
    jobs = [(s, l, st, r, data_file, OUT_FILE, a.chunk) for s, l, st, r in parts]
    jobs.sort(key=lambda j: -j[3])
    t0 = time.time()
    from multiprocessing import get_context
    agg, done = {}, 0
    with get_context("spawn").Pool(a.workers) as pool:
        for shape, level, st in pool.imap_unordered(do_part, jobs):
            done += 1
            if st is None:
                continue
            g = agg.setdefault(level, dict(rows=0, res_xyz=0.0, res_geo=0.0, res_h_rel=0.0,
                                           res_chord=0.0, retried=0, near_ties=0,
                                           gap_second_min=np.inf, u1_max=0.0))
            g["rows"] += st["rows"]
            for key in ("res_xyz", "res_geo", "res_h_rel", "res_chord", "u1_max"):
                g[key] = max(g[key], st[key])
            g["retried"] += st["retried"]; g["near_ties"] += st["near_ties"]
            g["gap_second_min"] = min(g["gap_second_min"], st["gap_second_min"])
            if done % 40 == 0:
                print(f"  {done}/{len(jobs)} parts, {time.time() - t0:.0f}s", flush=True)
    out = np.load(OUT_FILE, mmap_mode="r")
    assert out.shape == (total, CAP + 1)
    fin = bool(np.isfinite(out[::997]).all())
    rows_done = sum(g["rows"] for g in agg.values())
    summary = {"dataset": OUT_NAME, "rows": total, "rows_identified": rows_done,
               "shape": list(out.shape), "dtype": "float64",
               "frame": "(e_i - e_T) / s per saved neighbour slot, then the target's value (0); "
                        "e = Euclidean distance to the source, s = mean edge length of the level",
               "tolerance_positions": TOL, "tolerance_geodesics": TOL_EXACT, "finite_sample": fin, "seconds": round(time.time() - t0, 1),
               "per_level": {k: agg[k] for k in sorted(agg, key=lambda l: int(l.split('_')[1]))},
               "config": str(write_config().relative_to(ROOT))}
    (OUT_DIR / "src_euclid_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary["per_level"], indent=1))
    print(f"identified {rows_done:,} / {total:,} rows in {summary['seconds']}s -> "
          f"{OUT_FILE.relative_to(ROOT)}")
    return 0 if rows_done == total and fin else 1


if __name__ == "__main__":
    raise SystemExit(main())

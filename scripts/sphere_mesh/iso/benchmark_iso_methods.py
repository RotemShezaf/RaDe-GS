#!/usr/bin/env python
"""Phase-1 benchmark for the sphere_iso track: icosphere+noise+pyacvd vs
approximate spherical CVT (plans/plan_sphere_iso_track_2026-07-25.md, Q1/Q50).

Modes
-----
--list                 print all combo tokens (one per line) for the launcher
--combo TOKEN          build ONE combo, write metrics JSON + mesh npz
--aggregate            read all combo JSONs -> cross-seed topology variance,
                       per-(method,level,knob) tables, sigma auto-tune and a
                       method recommendation (markdown + JSON)

Combo token: <method>:<level>:<seed>:<knob>
  iso_icosphere   knob = sigma_rel (noise, units of base mean edge length)
  iso_cvt         knob = n_iters   (Lloyd dual-cell relaxation iterations)
  iso_force_rand  knob = n_iters   (force relaxation from RANDOM init)
  iso_force_fib   knob = n_iters   (force relaxation from jittered-Fibonacci
                                    init, jitter 0.15 x mean NN spacing)

Run from the repo root (imports GenerateData.*). Output dir (gitignored, under
TrainData): TrainData/Sphere/_iso_benchmark/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from GenerateData.sphere_mesh import sphere_mesh_lib as lib  # noqa: E402

OUT_DIR = Path("TrainData/Sphere/_iso_benchmark")
LEVELS = (435200, 27200, 850, 212)
SEEDS = (0, 1, 2, 3, 4)
SIGMAS = (0.0, 0.1, 0.2, 0.35, 0.5)
CVT_ITERS = (50, 200)
FORCE_ITERS = (60, 200)
FIB_JITTER = 0.15
CV_GATE = 0.10          # the hard production gate (Q3/Q14)
CV_TUNE_MARGIN = 0.09   # auto-tune picks the max knob with worst-CV <= this
POLISH_ITERS = 30       # shared fixed-connectivity Lloyd polish (both methods)


def combos():
    for lvl in LEVELS:
        for seed in SEEDS:
            for s in SIGMAS:
                yield f"iso_icosphere:{lvl}:{seed}:{s}"
            for it in CVT_ITERS:
                yield f"iso_cvt:{lvl}:{seed}:{it}"
            for it in FORCE_ITERS:
                yield f"iso_force_rand:{lvl}:{seed}:{it}"
                yield f"iso_force_fib:{lvl}:{seed}:{it}"


def _combo_paths(token: str):
    safe = token.replace(":", "_")
    return OUT_DIR / f"{safe}.json", OUT_DIR / f"{safe}_mesh.npz"


def run_combo(token: str) -> dict:
    method, lvl, seed, knob = token.split(":")
    lvl, seed = int(lvl), int(seed)
    json_path, mesh_path = _combo_paths(token)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    rng = lib._rng(seed, lvl, 0xBE7C)
    t0 = time.time()
    if method == "iso_icosphere":
        base = lib.build_icosphere_base(lvl, float(knob), rng)
        base_points = int(base.n_points)
        V, F = lib.cluster_to_target(base, lvl)
    elif method == "iso_cvt":
        V, F = lib.build_cvt_sphere(lvl, rng, n_iters=int(float(knob)))
        base_points = lvl
    elif method in ("iso_force_rand", "iso_force_fib"):
        if method == "iso_force_rand":
            V0 = lib._project_unit(rng.normal(size=(lvl, 3)))
        else:
            from scipy.spatial import cKDTree
            fib = lib.fibonacci_sphere(lvl)
            h = float(np.mean(cKDTree(fib).query(fib, k=2)[0][:, 1]))
            V0 = lib._project_unit(
                fib + rng.normal(0.0, FIB_JITTER * h, size=fib.shape))
        V, F = lib.force_relax_sphere(V0, n_iters=int(float(knob)))
        base_points = lvl
    else:
        raise SystemExit(f"unknown method {method!r}")
    # Fixed-connectivity Lloyd polish for the clustering-based methods only:
    # pyacvd alone floors at CV~0.12 (measured) and benefits from it; the force
    # methods already relax to their fixed point (polish would re-equalize
    # AREAS and undo some edge-length uniformity).
    cv_before = lib.edge_length_metrics(V, F)["edge_cv"]
    if method in ("iso_icosphere", "iso_cvt"):
        V = lib.lloyd_polish(V, F, n_iters=POLISH_ITERS)
        V, F, _ = lib.untangle_and_orient(V, F)
    seconds = time.time() - t0

    rep = lib.check_level_quality(V, F, lvl)
    rep.update(lib.edge_length_metrics(V, F))
    rep.update({
        "token": token, "method": method, "level": lvl, "seed": seed,
        "knob": float(knob), "base_points": base_points,
        "seconds": round(seconds, 2),
        "edge_cv_before_polish": float(cv_before),
        "polish_iters": POLISH_ITERS,
        "valence_hist": lib.valence_histogram(V, F),
    })
    np.savez_compressed(mesh_path, V=V.astype(np.float32),
                        F=F.astype(np.int32))
    with open(json_path, "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[{token}] V={rep['n_vertices']} cv={rep['edge_cv']:.4f} "
          f"min_angle={rep['min_angle_deg']:.2f} pass={rep['pass']} "
          f"({rep['seconds']}s)")
    return rep


# ---------------------------------------------------------------------------
#  Aggregation
# ---------------------------------------------------------------------------

def _load_all():
    reps = []
    for token in combos():
        json_path, _ = _combo_paths(token)
        if json_path.exists():
            reps.append(json.loads(json_path.read_text()))
    return reps


def _topology_variance(method: str, lvl: int, knob: float) -> dict:
    """Cross-seed connectivity variance at one (method, level, knob):
    mean nearest-vertex edge-set overlap over consecutive seed pairs (lower =
    more random topology) + mean valence-histogram L1 distance."""
    meshes, hists = [], []
    for seed in SEEDS:
        # combo tokens carry the knob verbatim ("200", "0.0", "0.35") while the
        # loaded reports store floats (200.0) — try the plausible spellings
        candidates = {str(knob), f"{knob:g}"}
        if float(knob).is_integer():
            candidates.add(str(int(knob)))
        for k in sorted(candidates):
            json_path, mesh_path = _combo_paths(f"{method}:{lvl}:{seed}:{k}")
            if json_path.exists() and mesh_path.exists():
                break
        else:
            return {}
        with np.load(mesh_path) as z:
            meshes.append((z["V"].astype(np.float64), z["F"].astype(np.int64)))
        hists.append(json.loads(json_path.read_text())["valence_hist"])
    overlaps = [lib.edge_overlap_fraction(*meshes[i], *meshes[i + 1])
                for i in range(len(meshes) - 1)]
    l1s = [lib.valence_hist_l1(hists[i], hists[i + 1])
           for i in range(len(hists) - 1)]
    return {"edge_overlap_mean": float(np.mean(overlaps)),
            "valence_l1_mean": float(np.mean(l1s))}


def aggregate() -> None:
    reps = _load_all()
    total = len(list(combos()))
    print(f"loaded {len(reps)}/{total} combo reports")
    by_key: dict = {}
    for r in reps:
        by_key.setdefault((r["method"], r["level"], r["knob"]), []).append(r)

    rows = []
    for (method, lvl, knob), group in sorted(by_key.items()):
        agg = {
            "method": method, "level": lvl, "knob": knob,
            "n_seeds": len(group),
            "cv_mean": float(np.mean([g["edge_cv"] for g in group])),
            "cv_worst": float(np.max([g["edge_cv"] for g in group])),
            "max_dev_worst": float(np.max([g["edge_max_dev"] for g in group])),
            "max_min_worst": float(np.max([g["edge_max_min_ratio"]
                                           for g in group])),
            "min_angle_worst": float(np.min([g["min_angle_deg"]
                                             for g in group])),
            "frac_lt10_worst": float(np.max([g["frac_angle_lt10"]
                                             for g in group])),
            "val6_mean": float(np.mean([g["valence_hist"].get("6", 0.0)
                                        for g in group])),
            "gate_pass_all": bool(all(g["pass"] for g in group)),
            "seconds_mean": float(np.mean([g["seconds"] for g in group])),
        }
        agg.update(_topology_variance(method, lvl, knob))
        rows.append(agg)

    # sigma / iters auto-tune per (method, level): max knob whose WORST seed CV
    # stays under the tuning margin (production gate minus headroom).
    tuned = {}
    for method in ("iso_icosphere", "iso_cvt", "iso_force_rand",
                   "iso_force_fib"):
        for lvl in LEVELS:
            cand = [r for r in rows
                    if r["method"] == method and r["level"] == lvl
                    and r["n_seeds"] == len(SEEDS)
                    and r["cv_worst"] <= CV_TUNE_MARGIN and r["gate_pass_all"]]
            if not cand:
                continue
            if method == "iso_icosphere":   # most noise still under the gate
                best = max(cand, key=lambda r: r["knob"])
            else:                           # fewest Lloyd iters under the gate
                best = min(cand, key=lambda r: r["knob"])
            tuned[f"{method}:{lvl}"] = best["knob"]

    out = {"cv_gate": CV_GATE, "cv_tune_margin": CV_TUNE_MARGIN,
           "rows": rows, "tuned_knob": tuned,
           "n_reports": len(reps), "n_expected": total}
    with open(OUT_DIR / "benchmark_summary.json", "w") as f:
        json.dump(out, f, indent=2)

    hdr = ("| method | level | knob | cv mean | cv worst | maxdev | max/min | "
           "min∠ worst | %<10° | val6 | edge-overlap | val-L1 | s |")
    lines = ["# sphere_iso Phase-1 method benchmark", "", hdr,
             "|" + "---|" * 13]
    for r in rows:
        lines.append(
            f"| {r['method']} | {r['level']} | {r['knob']:g} "
            f"| {r['cv_mean']:.4f} | {r['cv_worst']:.4f} "
            f"| {r['max_dev_worst']:.3f} | {r['max_min_worst']:.3f} "
            f"| {r['min_angle_worst']:.2f} | {r['frac_lt10_worst']:.4f} "
            f"| {r['val6_mean']:.3f} "
            f"| {r.get('edge_overlap_mean', float('nan')):.3f} "
            f"| {r.get('valence_l1_mean', float('nan')):.4f} "
            f"| {r['seconds_mean']:.1f} |")
    lines += ["", f"Auto-tuned knobs (worst-seed CV <= {CV_TUNE_MARGIN}): "
              f"`{json.dumps(tuned)}`", ""]
    (OUT_DIR / "benchmark_summary.md").write_text("\n".join(lines))
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--combo")
    ap.add_argument("--aggregate", action="store_true")
    args = ap.parse_args()
    if args.list:
        for t in combos():
            print(t)
    elif args.combo:
        run_combo(args.combo)
    elif args.aggregate:
        aggregate()
    else:
        ap.error("choose --list, --combo or --aggregate")


if __name__ == "__main__":
    main()

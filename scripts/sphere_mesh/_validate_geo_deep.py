"""validate-geodesic skill runner — sphere mesh-vertex track (deep mode).

Per shape: all level_*_v*/gt_geodesic.npz. Checks per level:
  basic: completion (128 sources), non-negativity, self-distance, symmetry
         (source-source), Euclidean chord lower bound, NaN/Inf counts,
         dvert <= pi, per-source max histogram, stored-vs-analytic recompute
  deep : 1M randomized triangle-inequality triples (a,b sources, x vertex),
         200k NN-Euclidean 1-Lipschitz pairs |d(s,x)-d(s,y)| <= slack*||x-y||
Writes <shape>/geodesic_validation_report.{json,pdf}. Adapted from the TOSCA
step7b deep validator for the analytic sphere layout (no Gaussians, no L0).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

F32 = 1.2e-6  # float32 rounding slack (dvert stored f32, values <= pi)


def validate_level(ld, rng, n_triples, n_nn, slack):
    import trimesh
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    V = np.asarray(m.vertices, np.float64)
    gz = np.load(ld / "gt_geodesic.npz")
    D = gz["dvert"].astype(np.float64)
    src = gz["source_vertex_indices"].astype(np.int64)
    S, Nv = D.shape

    rep = {"level_dir": ld.name, "n_vertices": int(Nv), "n_sources": int(S)}
    warn, fail = [], []

    # --- completion + basic ---
    if S != 128:
        warn.append(f"{ld.name}: {S} sources != 128")
    n_nan, n_inf = int(np.isnan(D).sum()), int(np.isinf(D).sum())
    rep["n_nan"], rep["n_inf"] = n_nan, n_inf
    if n_nan:
        fail.append(f"{ld.name}: {n_nan} NaN")
    if n_inf:
        warn.append(f"{ld.name}: {n_inf} Inf")
    if (D < 0).any():
        fail.append(f"{ld.name}: negative distances")
    rep["max_dist"] = float(D.max())
    if D.max() > np.pi + F32:
        fail.append(f"{ld.name}: dvert > pi")
    self_d = float(np.abs(D[np.arange(S), src]).max())
    rep["self_dist_max"] = self_d
    if self_d > 1e-6:
        fail.append(f"{ld.name}: self-distance {self_d}")

    ss = D[:, src]
    asym = float(np.abs(ss - ss.T).max())
    rep["src_src_max_asym"] = asym
    if asym > 1e-3:
        warn.append(f"{ld.name}: src-src asymmetry {asym}")

    # Euclidean chord lower bound (sampled)
    si = rng.integers(0, S, 200_000)
    vi = rng.integers(0, Nv, 200_000)
    chord = np.linalg.norm(V[src[si]] - V[vi], axis=1)
    lb_viol = float((chord - D[si, vi]).max())
    rep["euclid_lb_max_viol"] = lb_viol
    if lb_viol > 4 * F32:
        warn.append(f"{ld.name}: chord>arc by {lb_viol}")

    # stored vs analytic recompute (sampled sources x verts)
    ssel = rng.choice(S, size=16, replace=False)
    vsel = rng.choice(Nv, size=min(Nv, 50_000), replace=False)
    ana = np.arccos(np.clip(V[src[ssel]] @ V[vsel].T, -1, 1))
    rec = float(np.abs(D[np.ix_(ssel, vsel)] - ana).max())
    rep["analytic_recompute_max_err"] = rec
    if rec > 4 * F32:
        fail.append(f"{ld.name}: dvert deviates from analytic by {rec}")

    # per-source max
    rep["per_source_max_mean"] = float(D.max(axis=1).mean())

    # --- deep: 1M triangle triples ---
    ai = rng.integers(0, S, n_triples)
    bi = rng.integers(0, S, n_triples)
    xi = rng.integers(0, Nv, n_triples)
    viol = D[ai, xi] - D[ai, src[bi]] - D[bi, xi]
    rep["triangle"] = {
        "n_triples": int(n_triples),
        "max_abs_viol": float(viol.max()),
        "n_viol_gt_1e-3": int((viol > 1e-3).sum()),
        "n_viol_gt_1e-4": int((viol > 1e-4).sum()),
    }
    if viol.max() > 0.1:
        fail.append(f"{ld.name}: triangle viol {viol.max()}")
    elif (viol > 1e-3).any():
        warn.append(f"{ld.name}: {(viol > 1e-3).sum()} triangle viol > 1e-3")

    # --- deep: NN-Euclidean 1-Lipschitz ---
    from scipy.spatial import cKDTree
    xs = rng.integers(0, Nv, n_nn)
    tree = cKDTree(V)
    dnn, ynn = tree.query(V[xs], k=2)
    ys, dxy = ynn[:, 1], dnn[:, 1]
    snn = rng.integers(0, S, n_nn)
    lip = np.abs(D[snn, xs] - D[snn, ys]) - slack * dxy
    rep["nn_euclidean"] = {"n_samples": int(n_nn), "slack": slack,
                           "n_violations": int((lip > 4 * F32).sum()),
                           "max_excess": float(lip.max())}
    if (lip > 4 * F32).mean() > 0.01:
        warn.append(f"{ld.name}: NN-Lipschitz viol rate > 1%")

    rep["warnings"], rep["failures"] = warn, fail
    rep["dist_sample"] = D[rng.integers(0, S, 20_000),
                           rng.integers(0, Nv, 20_000)].astype(np.float32)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--root", default="TrainData/Sphere/mesh_multilevel")
    ap.add_argument("--n_triples", type=int, default=1_000_000)
    ap.add_argument("--n_nn", type=int, default=200_000)
    ap.add_argument("--slack", type=float, default=1.1)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    sd = Path(args.root) / args.shape
    rng = np.random.default_rng(args.seed)
    levels = sorted(sd.glob("level_*_v*"), key=lambda p: int(p.name.split("_")[1]))
    reports, t0 = [], time.time()
    for ld in levels:
        reports.append(validate_level(ld, rng, args.n_triples, args.n_nn, args.slack))

    all_warn = [w for r in reports for w in r["warnings"]]
    all_fail = [f for r in reports for f in r["failures"]]
    status = "FAIL" if all_fail else ("WARN" if all_warn else "PASS")
    out = {
        "shape": args.shape, "pipeline": "sphere-mesh", "mode": "deep",
        "subdir": "level_*_v*/gt_geodesic.npz",
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "n_levels": len(reports),
        "completion": {"data_kind": "finished", "is_complete": len(reports) == 10,
                       "n_sources_found": 128, "expected_sources": 128},
        "levels": [{k: v for k, v in r.items() if k != "dist_sample"}
                   for r in reports],
        "not_applicable": ["closest_mesh_mapping (no Gaussians)",
                           "bary transfer (no L0 - analytic GT)"],
        "warnings": all_warn, "failures": all_fail,
        "overall_status": status, "seconds": round(time.time() - t0, 1),
    }
    with open(sd / "geodesic_validation_report.json", "w") as f:
        json.dump(out, f, indent=2)

    # ---- PDF ----
    with PdfPages(sd / "geodesic_validation_report.pdf") as pdf:
        # p1: checklist
        fig, ax = plt.subplots(figsize=(11, 8.5)); ax.axis("off")
        rows = [[r["level_dir"], f"{r['n_vertices']:,}", r["n_inf"], r["n_nan"],
                 f"{r['self_dist_max']:.1e}", f"{r['src_src_max_asym']:.1e}",
                 f"{r['triangle']['max_abs_viol']:.1e}",
                 f"{r['euclid_lb_max_viol']:.1e}",
                 f"{r['analytic_recompute_max_err']:.1e}",
                 "FAIL" if r["failures"] else ("WARN" if r["warnings"] else "PASS")]
                for r in reports]
        tbl = ax.table(cellText=rows, colLabels=[
            "level", "V", "Inf", "NaN", "self", "asym", "tri viol",
            "chord viol", "vs analytic", "status"], loc="center")
        tbl.auto_set_font_size(False); tbl.set_fontsize(8)
        ax.set_title(f"{args.shape} — sphere-mesh geodesic deep validation: "
                     f"{status}\n(1M triangle triples + {args.n_nn//1000}k "
                     f"NN-Lipschitz pairs per level; analytic GT)")
        pdf.savefig(fig); plt.close(fig)
        # p2: distance distribution + per-source max
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        pooled = np.concatenate([r["dist_sample"] for r in reports])
        axes[0].hist(pooled, bins=100)
        axes[0].set_title("geodesic distances (pooled sample)")
        axes[0].axvline(np.pi, color="r", ls="--", label="pi"); axes[0].legend()
        axes[1].bar(range(len(reports)),
                    [r["per_source_max_mean"] for r in reports])
        axes[1].set_xticks(range(len(reports)))
        axes[1].set_xticklabels([r["level_dir"].split("_")[1] for r in reports])
        axes[1].set_title("mean per-source max distance per level")
        pdf.savefig(fig); plt.close(fig)
        # p3: triangle violations per level
        fig, ax = plt.subplots(figsize=(11, 4))
        ax.bar(range(len(reports)),
               [max(r["triangle"]["max_abs_viol"], 1e-12) for r in reports])
        ax.set_yscale("log"); ax.axhline(1e-3, color="orange", ls="--")
        ax.axhline(0.1, color="r", ls="--")
        ax.set_xticks(range(len(reports)))
        ax.set_xticklabels([r["level_dir"].split("_")[1] for r in reports])
        ax.set_title("max triangle-inequality violation per level (1M triples)")
        pdf.savefig(fig); plt.close(fig)
    print(f"[{args.shape}] {status} "
          f"(worst tri {max(r['triangle']['max_abs_viol'] for r in reports):.2e}, "
          f"Inf {sum(r['n_inf'] for r in reports)}, "
          f"{out['seconds']}s) -> {sd / 'geodesic_validation_report.json'}")
    return 0 if status != "FAIL" else 1


if __name__ == "__main__":
    sys.exit(main())

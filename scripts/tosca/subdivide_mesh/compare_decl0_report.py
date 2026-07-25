#!/usr/bin/env python3
"""compare_decl0_report.py — side-by-side comparison report of the two decimate_l0
datasets (subset vs quadric_proj), reading the per-shape validate_decl0.json that
validate_decimate_l0.py writes under each method root. Produces a markdown report
covering the brief: Hausdorff, source-exactness, new holes, folds, degraded/sliver
triangles, non-manifold edges, and transferred-geodesic validity.

Usage:
    python scripts/tosca/subdivide_mesh/compare_decl0_report.py \
        --subset_root TrainData/TOSCA/mesh_multilevel_subset_poc \
        --quad_root   TrainData/TOSCA/mesh_multilevel_quadproj_poc \
        --out plans/report_decl0_compare_cat7.md
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def load(root):
    out = {}
    for p in Path(root).glob("*/validate_decl0.json"):
        d = json.loads(p.read_text())
        out[d["shape"]] = d
    return out


def agg(recs):
    """Aggregate a list of per-level row dicts -> worst/mean of key metrics."""
    if not recs:
        return {}
    g = lambda k: np.array([r[k] for r in recs], float)
    return {
        "n_levels": len(recs),
        "onL0_max_pct": float(g("onL0_max_pct").max()),
        "haus_max_pct": float(g("haus_max_pct").max()),
        "haus_mean_pct": float(g("haus_max_pct").mean()),
        "src_err_max": float(g("src_err").max()),
        "new_holes_tot": int(g("new_holes").sum()),
        "folds_tot": int(g("folds").sum()),
        "sliver10_max": float(g("sliver10_pct").max()),
        "sliver10_mean": float(g("sliver10_pct").mean()),
        "min_angle_min": float(g("min_angle").min()),
        "nm_tot": int(g("nm").sum()),
        "degen_tot": int(g("degen").sum()),
        "sc20_tot": int(g("sc20").sum()),
        "self0_max": float(g("self0").max()),
        "inf_max": float(g("inf_pct").max()),
        "symm_max": float(g("symm").max()),
        "triV_tot": int(g("tri_viol").sum()),
        "bary_err_max": float(g("bary_err").max()),
        "all_ok": all(r["ok"] for r in recs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset_root", required=True)
    ap.add_argument("--quad_root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    S = load(args.subset_root); Q = load(args.quad_root)
    shapes = sorted(set(S) | set(Q))

    # pool all per-level rows across shapes for each method
    s_rows = [r for sh in shapes if sh in S for r in S[sh]["levels"]]
    q_rows = [r for sh in shapes if sh in Q for r in Q[sh]["levels"]]
    A, B = agg(s_rows), agg(q_rows)

    L = []
    L.append("# decimate_l0 — subset vs quadric_proj comparison\n")
    L.append(f"Shapes: {len(shapes)} ({', '.join(shapes)})  ·  "
             f"levels/shape: subset {len(s_rows)//max(len(S),1)}, "
             f"quad {len(q_rows)//max(len(Q),1)}\n")

    def row(label, key, fmt, lower_better=True, unit=""):
        a, b = A.get(key, float('nan')), B.get(key, float('nan'))
        win = "subset" if ((a < b) == lower_better and a != b) else ("quad" if a != b else "tie")
        return f"| {label} | {fmt.format(a)}{unit} | {fmt.format(b)}{unit} | **{win}** |"

    L.append("## Aggregate (worst / pooled across all shapes & levels)\n")
    L.append("| metric | subset | quadric_proj | better |")
    L.append("|---|---|---|---|")
    L.append(row("Hausdorff max (% bbox-diag)", "haus_max_pct", "{:.4f}"))
    L.append(row("Hausdorff mean-of-levels (%)", "haus_mean_pct", "{:.4f}"))
    L.append(row("on-L0 max (% diag)", "onL0_max_pct", "{:.2e}"))
    L.append(row("source max error", "src_err_max", "{:.2e}"))
    L.append(row("new holes (total loops > L0)", "new_holes_tot", "{:.0f}"))
    L.append(row("folds (total)", "folds_tot", "{:.0f}"))
    L.append(row("non-manifold edges (total)", "nm_tot", "{:.0f}"))
    L.append(row("degenerate faces (total)", "degen_tot", "{:.0f}"))
    L.append(row("sliver <10deg max (%)", "sliver10_max", "{:.2f}"))
    L.append(row("sliver <10deg mean (%)", "sliver10_mean", "{:.2f}"))
    L.append(row("min angle (deg, higher better)", "min_angle_min", "{:.3f}", lower_better=False))
    L.append(row("shortcut edges >20 (total)", "sc20_tot", "{:.0f}"))
    L.append(row("geo source self-dist max", "self0_max", "{:.2e}"))
    L.append(row("geo Inf max (%)", "inf_max", "{:.2f}"))
    L.append(row("geo source-symmetry max", "symm_max", "{:.2e}"))
    L.append(row("geo triangle-ineq violations", "triV_tot", "{:.0f}"))
    L.append(row("geo bary-transfer err max", "bary_err_max", "{:.2e}"))
    L.append(f"\n**Validity:** subset all_ok={A.get('all_ok')}  ·  quad all_ok={B.get('all_ok')}\n")

    # per-shape, per-level detail tables
    for sh in shapes:
        L.append(f"\n## {sh}\n")
        L.append("| level | V | method | haus% | onL0% | srcErr | newHole | folds | "
                 "<10d% | minAng | nm | sc>20 | self0 | inf% | symm | triV | baryErr | OK |")
        L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for tag, data in (("subset", S.get(sh)), ("quad", Q.get(sh))):
            if not data:
                continue
            for r in data["levels"]:
                L.append(f"| {r['level'].split('_')[1]} | {r['V']} | {tag} | "
                         f"{r['haus_max_pct']:.4f} | {r['onL0_max_pct']:.1e} | {r['src_err']:.1e} | "
                         f"{r['new_holes']} | {r['folds']} | {r['sliver10_pct']:.2f} | "
                         f"{r['min_angle']:.3f} | {r['nm']} | {r['sc20']} | {r['self0']:.1e} | "
                         f"{r['inf_pct']:.1f} | {r['symm']:.1e} | {r['tri_viol']} | "
                         f"{r['bary_err']:.1e} | {'OK' if r['ok'] else 'XX'} |")

    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"[compare] wrote {args.out}")
    print("\n".join(L[:30]))


if __name__ == "__main__":
    main()

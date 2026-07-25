#!/usr/bin/env python3
"""aggregate_decl0_report.py — aggregate validation summary across ALL shapes of a
decimate_l0 dataset (reads the per-shape validate_decl0.json files). Produces a
markdown report: dataset-wide pass/fail, worst-case metrics, the list of any shapes
with shortcuts/folds/new-holes/non-manifold, and a per-shape table.

Usage:
    python scripts/tosca/subdivide_mesh/aggregate_decl0_report.py \
        --root TrainData/TOSCA/mesh_multilevel_subset \
        --out plans/report_decl0_all87_subset.md
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    recs = {}
    for p in sorted(Path(args.root).glob("*/validate_decl0.json")):
        recs[json.loads(p.read_text())["shape"]] = json.loads(p.read_text())
    shapes = sorted(recs)
    all_levels = [lv for s in shapes for lv in recs[s]["levels"]]
    if not all_levels:
        print("no validate_decl0.json found"); return

    def col(k):
        return np.array([lv[k] for lv in all_levels], float)

    n_ok = sum(recs[s]["all_ok"] for s in shapes)
    # offenders
    def offenders(key, thr=0):
        out = []
        for s in shapes:
            tot = sum((lv[key] > thr) for lv in recs[s]["levels"])
            v = sum(lv[key] for lv in recs[s]["levels"])
            if v > thr:
                out.append((s, v))
        return out
    sc_off = offenders("sc20"); fold_off = offenders("folds")
    hole_off = offenders("new_holes"); nm_off = offenders("nm")
    have_bnd = all("new_boundary_frac" in lv for lv in all_levels)
    bnd_off = []
    if have_bnd:
        for s in shapes:
            mx = max((lv["new_boundary_frac"] for lv in recs[s]["levels"]), default=0.0)
            if mx > 0.04:
                bnd_off.append((s, round(mx * 100, 2)))

    L = []
    L.append(f"# decimate_l0 (subset) — all-shapes validation summary\n")
    L.append(f"Dataset: `{args.root}`  ·  shapes: **{len(shapes)}**  ·  "
             f"levels: {len(all_levels)}  ·  **all_ok shapes: {n_ok}/{len(shapes)}**\n")
    L.append("## Dataset-wide worst-case / totals\n")
    L.append("| metric | value |")
    L.append("|---|---|")
    L.append(f"| Hausdorff max (% bbox-diag) | {col('haus_max_pct').max():.4f} |")
    L.append(f"| Hausdorff mean (% bbox-diag) | {col('haus_max_pct').mean():.4f} |")
    L.append(f"| on-L0 max (% diag) | {col('onL0_max_pct').max():.2e} |")
    L.append(f"| source error max | {col('src_err').max():.2e} |")
    L.append(f"| **shortcut edges >20 (total)** | {int(col('sc20').sum())} |")
    L.append(f"| **folds (total)** | {int(col('folds').sum())} |")
    L.append(f"| **new holes (total)** | {int(col('new_holes').sum())} |")
    if have_bnd:
        L.append(f"| **new boundary frac max (%)** | {col('new_boundary_frac').max()*100:.2f} |")
        L.append(f"| new boundary frac mean (%) | {col('new_boundary_frac').mean()*100:.3f} |")
    L.append(f"| non-manifold edges (total) | {int(col('nm').sum())} |")
    L.append(f"| degenerate faces (total) | {int(col('degen').sum())} |")
    L.append(f"| sliver <10deg max (%) | {col('sliver10_pct').max():.2f} |")
    L.append(f"| sliver <10deg mean (%) | {col('sliver10_pct').mean():.2f} |")
    L.append(f"| min angle (deg) | {col('min_angle').min():.3f} |")
    L.append(f"| geo source self-dist max | {col('self0').max():.2e} |")
    L.append(f"| geo Inf max (%) | {col('inf_pct').max():.3f} |")
    L.append(f"| geo source-symmetry max | {col('symm').max():.2e} |")
    L.append(f"| geo triangle-ineq violations (total) | {int(col('tri_viol').sum())} |")
    L.append(f"| geo bary-transfer err max | {col('bary_err').max():.2e} |")

    L.append("\n## Offenders (should all be empty)\n")
    L.append(f"- shapes with shortcut edges: {sc_off if sc_off else 'NONE'}")
    L.append(f"- shapes with folds: {fold_off if fold_off else 'NONE'}")
    L.append(f"- shapes with new holes: {hole_off if hole_off else 'NONE'}")
    if have_bnd:
        L.append(f"- shapes over 4% new boundary: {bnd_off if bnd_off else 'NONE'}")
    L.append(f"- shapes with non-manifold edges: {nm_off if nm_off else 'NONE'}")

    L.append("\n## Per-shape summary\n")
    L.append("| shape | levels | all_ok | hausMx% | onL0Mx% | srcErr | sc>20 | folds | newHole | nBndMx% | nm | sliverMx% |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in shapes:
        lv = recs[s]["levels"]; g = lambda k: np.array([x[k] for x in lv], float)
        nbnd = (g('new_boundary_frac').max() * 100) if have_bnd else 0.0
        L.append(f"| {s} | {len(lv)} | {'OK' if recs[s]['all_ok'] else '**XX**'} | "
                 f"{g('haus_max_pct').max():.3f} | {g('onL0_max_pct').max():.1e} | "
                 f"{g('src_err').max():.1e} | {int(g('sc20').sum())} | {int(g('folds').sum())} | "
                 f"{int(g('new_holes').sum())} | {nbnd:.2f} | {int(g('nm').sum())} | "
                 f"{g('sliver10_pct').max():.2f} |")

    Path(args.out).write_text("\n".join(L) + "\n")
    print(f"[aggregate] wrote {args.out}")
    print("\n".join(L[:22]))


if __name__ == "__main__":
    main()

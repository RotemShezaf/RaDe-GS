#!/usr/bin/env python3
"""compare_v2_remesh.py — Phase-3 gate report (plan_cascade_ladder_rf_v2_2026-07-08).

Reads the REMESH and NO-REMESH v2 builds of the experiment shapes (each shape's
manifest_decl0_v2.json + validate_v2.json in the two out_roots) and compiles a
side-by-side markdown: does isotropic-remeshing L0 improve decimation quality
(slivers, Hausdorff, shortcuts) and geodesic triangle-inequality?

Usage:
    python scripts/tosca/subdivide_mesh/compare_v2_remesh.py \
        --shapes cat0,victoria0,centaur0,horse0,shark0,david3 \
        --rem_root  TrainData/TOSCA/mesh_multilevel_v2_exp_rem \
        --norem_root TrainData/TOSCA/mesh_multilevel_v2_exp_norem \
        --report plans/report_remesh_vs_butterfly_v2_2026-07-08.md
"""
from __future__ import annotations
import argparse, json
from pathlib import Path


def _load(root, shape):
    d = Path(root) / shape
    man = d / "manifest_decl0_v2.json"; val = d / "validate_v2.json"
    return (json.loads(man.read_text()) if man.exists() else None,
            json.loads(val.read_text()) if val.exists() else None)


def _agg(val):
    """Worst-case over levels of a validate_v2.json."""
    if not val:
        return None
    lv = val["levels"]
    return {
        "n_levels": len(lv),
        "all_ok": val["all_ok"],
        "haus_max": max(r["haus_max_pct"] for r in lv),
        "sliv_max": max(r["sliver10_pct"] for r in lv),
        "sliv_mean": sum(r["sliver10_pct"] for r in lv) / len(lv),
        "minang": min(r["min_angle"] for r in lv),
        "sc20": sum(r["sc20"] for r in lv),
        "folds": sum(r["folds"] for r in lv),
        "nm": sum(r["nm"] for r in lv),
        "nest_esc": sum(r["nest_escapees"] for r in lv),
        "src_ok": all(r["sources_subset"] for r in lv),
        "triV": sum(r["tri_viol"] for r in lv),
        "symm": max(r["symm"] for r in lv),
        "nbnd_max": max(r["new_boundary_frac"] for r in lv) * 100,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", required=True)
    ap.add_argument("--rem_root", default="TrainData/TOSCA/mesh_multilevel_v2_exp_rem")
    ap.add_argument("--norem_root", default="TrainData/TOSCA/mesh_multilevel_v2_exp_norem")
    ap.add_argument("--report", default="plans/report_remesh_vs_butterfly_v2_2026-07-08.md")
    args = ap.parse_args()
    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]

    L = ["# Remesh-vs-butterfly decimation comparison — cascade_ladder_rf_v2 (Phase 3, 2026-07-08)",
         "",
         "For each experiment shape: build the v2 cascade from the **isotropically-remeshed L0** "
         "vs the **raw butterfly L0** (no remesh). Both use no-lock decimation + FPS-on-coarsest "
         "+ index transfer + 16-source VTP. Question: does remeshing L0 improve decimation "
         "quality (slivers / Hausdorff / shortcuts) and geodesic triangle-inequality?", "",
         "## L0 remesh effect (sliver removal + densify)", "",
         "| shape | L0 verts (butterfly→remesh) | densify% | L0 <10° slivers before→after |",
         "|---|---|---|---|"]
    for s in shapes:
        rman, _ = _load(args.rem_root, s)
        rs = rman.get("remesh_stats") if rman else None
        if rs:
            L.append(f"| {s} | {rs['n_verts_in']:,} → {rs['n_verts_out']:,} | "
                     f"+{rs['densify_frac_act']*100:.1f}% | "
                     f"{rs['sliver10_pct_in']:.2f}% → {rs['sliver10_pct_out']:.2f}% |")
        else:
            L.append(f"| {s} | (missing) | — | — |")

    L += ["", "## Decimated-levels quality (worst-case over levels)", "",
          "| shape | variant | lvls | ok | hausMx% | slivMx% | slivMean% | minAng° | sc>20 | folds | nm | nestEsc | srcOK | triV | symm |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in shapes:
        rman, rval = _load(args.rem_root, s)
        nman, nval = _load(args.norem_root, s)
        for tag, val in (("remesh", rval), ("butterfly", nval)):
            a = _agg(val)
            if not a:
                L.append(f"| {s} | {tag} | — | MISSING | | | | | | | | | | | |"); continue
            L.append(f"| {s} | {tag} | {a['n_levels']} | {'OK' if a['all_ok'] else 'XX'} | "
                     f"{a['haus_max']:.3f} | {a['sliv_max']:.2f} | {a['sliv_mean']:.3f} | "
                     f"{a['minang']:.3f} | {a['sc20']} | {a['folds']} | {a['nm']} | "
                     f"{a['nest_esc']} | {'Y' if a['src_ok'] else 'N'} | {a['triV']} | {a['symm']:.1e} |")

    # verdict heuristic
    L += ["", "## Verdict (auto-heuristic)", ""]
    wins = losses = 0
    for s in shapes:
        _, rval = _load(args.rem_root, s); _, nval = _load(args.norem_root, s)
        a, b = _agg(rval), _agg(nval)
        if not a or not b:
            continue
        better = (a["sliv_mean"] <= b["sliv_mean"] + 1e-9 and a["haus_max"] <= b["haus_max"] * 1.05
                  and a["sc20"] <= b["sc20"])
        wins += int(better); losses += int(not better)
        L.append(f"- **{s}**: remesh {'BETTER/EQUAL' if better else 'WORSE'} "
                 f"(sliverMean {a['sliv_mean']:.3f} vs {b['sliv_mean']:.3f}; "
                 f"hausMx {a['haus_max']:.3f} vs {b['haus_max']:.3f}; "
                 f"sc>20 {a['sc20']} vs {b['sc20']})")
    L += ["", f"**Remesh better/equal on {wins}/{wins+losses} shapes.**", "",
          "_Decision (user gate): whether to remesh ALL L0s (group 3 incl. clean high-res) or "
          "only slivery/new/corrupt shapes._", ""]
    Path(args.report).write_text("\n".join(L))
    print(f"[compare] wrote {args.report}  (remesh better/equal {wins}/{wins+losses})")


if __name__ == "__main__":
    main()

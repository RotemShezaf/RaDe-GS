#!/usr/bin/env python3
"""validate-geodesic skill — per-shape validation script (TOSCA / Polynomial).

Runs the skill's basic checks (validate_all_geodesics_tosca.validate_one) plus the
deep checks (step7b _validate_shape: 1M triangle triples + NN-euclidean +
source-source asymmetry), writes geodesic_validation_report.{json,pdf}, and prints
a compact PASS/WARN/FAIL line.
"""
import sys, os, json, argparse, importlib.util, datetime, traceback
ROOT = "/home/rotem.shezaf/RaDe-GS"
sys.path.insert(0, ROOT)
import numpy as np

STEP7B = f"{ROOT}/scripts/tosca/subdivide/geodesic/step7b_validate_2026-05-22.py"


def _load_step7b():
    spec = importlib.util.spec_from_file_location("step7b", STEP7B)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--geo_dir", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--pipeline", default="tosca")
    ap.add_argument("--shape", required=True)
    ap.add_argument("--subdir_tag", default="vtp")
    ap.add_argument("--mode", default="deep")
    ap.add_argument("--expected_sources", type=int, default=64)
    ap.add_argument("--n_triples", type=int, default=1_000_000)
    ap.add_argument("--n_nn", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inf_frac_threshold", type=float, default=5e-3)
    args = ap.parse_args()

    from pathlib import Path
    geo_dir = Path(args.geo_dir)
    base = geo_dir.parent                  # the sweep dir
    subdir = geo_dir.name                  # "geodesic_distance"

    from GenerateData.validate_all_geodesics_tosca import validate_one
    step7b = _load_step7b()

    rep = {
        "shape": args.shape, "pipeline": args.pipeline, "subdir": subdir,
        "subdir_tag": args.subdir_tag, "mode": args.mode,
        "timestamp": datetime.datetime.now().isoformat(),
        "geo_dir": str(geo_dir),
    }
    warnings, fails = [], []

    # ── basic ──────────────────────────────────────────────────────────────
    b = validate_one(geo_dir, args.inf_frac_threshold)
    rep["_basic_raw"] = {k: v for k, v in b.items() if k != "checks"}
    checks = b.get("checks", {})
    rep["basic"] = checks
    n_src = b.get("n_sources", 0)
    n_inf = checks.get("inf_leniency", {}).get("n_inf", 0)
    inf_frac = checks.get("inf_leniency", {}).get("inf_fraction", 0.0)
    n_nan = checks.get("distance_statistics", {}).get("n_nan", 0)
    rep["completion"] = {
        "data_kind": b.get("kind", "?"),
        "n_sources_found": int(n_src),
        "expected_sources": args.expected_sources,
        "is_complete": int(n_src) >= args.expected_sources,
    }
    if "error" in b:
        fails.append(f"basic error: {b['error'][:200]}")
    if not rep["completion"]["is_complete"]:
        warnings.append(f"incomplete: {n_src}/{args.expected_sources} sources")
    if checks.get("non_negativity", {}).get("passed") is False:
        fails.append("non_negativity")
    if checks.get("symmetry", {}).get("passed") is False:
        warnings.append("symmetry")
    if checks.get("euclidean_lower_bound", {}).get("passed") is False:
        warnings.append("euclidean_lower_bound")
    if checks.get("inf_leniency", {}).get("passed") is False:
        warnings.append(f"inf_leniency frac={inf_frac:.2e}")
    if n_nan > 0:
        fails.append(f"{n_nan} NaN")

    # ── deep ───────────────────────────────────────────────────────────────
    rep["deep"] = {}
    if args.mode == "deep":
        rng = np.random.default_rng(args.seed)
        try:
            d = step7b._validate_shape(base, subdir, args.n_triples, args.n_nn, rng)
            rep["deep"] = d
            tri = d.get("triangle", {})
            mav = tri.get("max_abs_viol", 0.0)
            n3 = tri.get("n_viol_abs>1e-3", 0)
            if n3 and n3 > 0:
                warnings.append(f"triangle n_viol>1e-3={n3} (max_abs={mav:.3g})")
            if mav is not None and mav > 0.1:
                fails.append(f"triangle max_abs_viol={mav:.3g}")
            nn = d.get("nn_eucl", {})
            vr = nn.get("violation_rate", 0.0)
            if vr and vr > 0.01:
                warnings.append(f"nn_euclidean viol_rate={vr:.3g}")
            asym = d.get("src_src_max_asym_before_sym", 0.0)
            if asym and asym > 1e-3:
                warnings.append(f"src_src asym={asym:.3g}")
        except Exception as e:
            rep["deep"] = {"error": f"{e!r}", "trace": traceback.format_exc()}
            warnings.append("deep checks errored")

    rep["warnings"] = warnings
    rep["fails"] = fails
    rep["overall_status"] = "FAIL" if fails else ("WARN" if warnings else "PASS")

    os.makedirs(args.output_dir, exist_ok=True)
    jpath = os.path.join(args.output_dir, "geodesic_validation_report.json")
    with open(jpath, "w") as fh:
        json.dump(rep, fh, indent=2, default=float)

    # ── PDF (best-effort) ───────────────────────────────────────────────────
    try:
        make_pdf(rep, os.path.join(args.output_dir, "geodesic_validation_report.pdf"))
    except Exception as e:
        print(f"  [pdf] skipped: {e!r}")

    tri = rep["deep"].get("triangle", {}) if isinstance(rep["deep"], dict) else {}
    print(f"{rep['overall_status']:5s} {args.shape:18s} "
          f"src={n_src}/{args.expected_sources} inf%={inf_frac*100:.3f} nan={n_nan} "
          f"tri_max={tri.get('max_abs_viol','?')} "
          f"asym={rep['deep'].get('src_src_max_asym_before_sym','?') if isinstance(rep['deep'],dict) else '?'} "
          f"nn_viol={rep['deep'].get('nn_eucl',{}).get('violation_rate','?') if isinstance(rep['deep'],dict) else '?'}")
    if warnings: print("   WARN:", "; ".join(warnings))
    if fails:    print("   FAIL:", "; ".join(fails))


def make_pdf(rep, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    deep = rep.get("deep", {}) if isinstance(rep.get("deep"), dict) else {}
    basic = rep.get("basic", {})
    with PdfPages(path) as pdf:
        # Page 1 — checklist
        fig = plt.figure(figsize=(8.5, 11)); fig.clf()
        lines = [f"geodesic validation — {rep['shape']} ({rep['subdir_tag']})",
                 f"status: {rep['overall_status']}   mode: {rep['mode']}   {rep['timestamp']}",
                 f"sources: {rep['completion']['n_sources_found']}/{rep['completion']['expected_sources']}"
                 f"  complete={rep['completion']['is_complete']}  kind={rep['completion']['data_kind']}", ""]
        def mark(c): return "PASS" if c.get("passed") is True else ("FAIL" if c.get("passed") is False else "n/a")
        for name in ["non_negativity", "self_distance", "triangle_inequality",
                     "euclidean_lower_bound", "symmetry", "distance_statistics",
                     "closest_mesh_mapping", "inf_leniency"]:
            if name in basic:
                lines.append(f"  [{mark(basic[name])}] {name}")
        il = basic.get("inf_leniency", {})
        lines += ["", f"  n_inf={il.get('n_inf','?')}  inf_frac={il.get('inf_fraction','?')}",
                  f"  n_gaussians_with_any_inf={il.get('n_gaussians_with_any_inf','?')}"]
        tri = deep.get("triangle", {})
        lines += ["", "deep:",
                  f"  triangle max_abs_viol={tri.get('max_abs_viol','?')}  n>1e-3={tri.get('n_viol_abs>1e-3','?')}",
                  f"  src_src_max_asym={deep.get('src_src_max_asym_before_sym','?')}",
                  f"  nn_eucl viol_rate={deep.get('nn_eucl',{}).get('violation_rate','?')}"]
        if rep["warnings"]: lines += ["", "WARNINGS:"] + [f"  - {w}" for w in rep["warnings"]]
        if rep["fails"]:    lines += ["", "FAILS:"] + [f"  - {w}" for w in rep["fails"]]
        fig.text(0.07, 0.95, "\n".join(lines), va="top", fontsize=9, family="monospace")
        pdf.savefig(fig); plt.close(fig)

        # Page 4 — triangle violation hist (if available)
        if tri and "max_abs_viol" in tri:
            fig = plt.figure(figsize=(8.5, 6))
            ax = fig.add_subplot(111)
            counts = [tri.get("n_viol_abs>1e-3", 0), tri.get("n_viol_abs>1e-4", 0),
                      tri.get("n_viol_abs>1e-5", 0)]
            ax.bar(["1e-3", "1e-4", "1e-5"], counts)
            ax.set_title(f"Triangle inequality — {tri.get('n_triples','?')} triples "
                         f"(max_abs={tri.get('max_abs_viol','?')})")
            ax.set_ylabel("n violations"); ax.set_xlabel("abs tolerance")
            pdf.savefig(fig); plt.close(fig)


if __name__ == "__main__":
    main()

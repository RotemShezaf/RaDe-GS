"""Per-shape v2 validation driver (Task 1 / Phase 1 of plan_clrf_v2_86_mmp_dataset).

Runs BOTH validators the wolf rebuild proved out and emits one PASS/FAIL verdict:
  1. validate_l0_v2.py           -> every level: nesting/onL0/folds/non-manifold/shortcuts
                                    /Hausdorff + geodesic self0/Inf/symmetry/tri-ineq/bary
  2. _validate_geo_mesh_l0.py    -> deep 1M-triangle-triple + Euclidean-LB on the L0 VTP ref

Writes <out_dir>/<shape>.json with both verdicts + a combined `overall`.
"""
import argparse, json, subprocess, sys
from pathlib import Path

ROOT = Path("/home/rotem.shezaf/RaDe-GS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--root", default="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2")
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args()

    sd = ROOT / a.root / a.shape
    res = {"shape": a.shape, "root": a.root}

    # ---- 1. validate_l0_v2 (all levels) ----
    p = subprocess.run(
        [sys.executable, "scripts/tosca/subdivide_mesh/validate_l0_v2.py",
         "--shape", a.shape, "--root", a.root],
        cwd=ROOT, capture_output=True, text=True)
    res["validate_l0_v2_rc"] = p.returncode
    res["validate_l0_v2_tail"] = "\n".join(p.stdout.strip().splitlines()[-4:])
    vj = sd / "validate_v2.json"
    if vj.exists():
        d = json.loads(vj.read_text())
        res["levels_ok"] = bool(d["all_ok"])          # schema key (verified on wolf0)
        res["validate_v2_json"] = str(vj)
        res["n_levels"] = len(d.get("levels", []))
        # surface the per-level failures + the specific metric that failed
        bad = [l for l in d.get("levels", []) if not l.get("ok", True)]
        res["failing_levels"] = [
            {"level": l.get("level"),
             **{k: l[k] for k in ("nest_escapees", "sources_subset", "folds", "nm",
                                  "sc20", "inf_pct", "symm", "tri_viol", "bary_err",
                                  "new_boundary_frac")
                if k in l}}
            for l in bad]
    else:
        res["levels_ok"] = False
        res["failing_levels"] = ["<validate_v2.json missing>"]

    # ---- 2. deep 1M-triple on L0 ----
    l0 = sorted(sd.glob("level_0_v*"))
    if l0:
        p2 = subprocess.run(
            [sys.executable, "scripts/tosca/subdivide_mesh/_validate_geo_mesh_l0.py",
             "--geo_dir", str(l0[0].relative_to(ROOT)), "--shape", a.shape],
            cwd=ROOT, capture_output=True, text=True)
        res["deep_rc"] = p2.returncode
        dj = l0[0] / "geodesic_validation_deep.json"
        if dj.exists():
            dd = json.loads(dj.read_text())
            res["deep_status"] = dd["overall_status"]
            res["deep"] = {k: dd[k] for k in
                           ("n_sources", "n_verts", "inf_fraction", "self_dist_max",
                            "src_src_max_asym", "deep_triangle", "euclid_lb")}
        else:
            res["deep_status"] = "MISSING"
    else:
        res["deep_status"] = "NO_L0"

    res["overall"] = "PASS" if (res.get("levels_ok") and res.get("deep_status") == "PASS") \
        else "FAIL"
    od = Path(ROOT / a.out_dir); od.mkdir(parents=True, exist_ok=True)
    (od / f"{a.shape}.json").write_text(json.dumps(res, indent=1))
    print(f"[v2val] {a.shape}: {res['overall']}  levels_ok={res.get('levels_ok')} "
          f"deep={res.get('deep_status')} failing={res.get('failing_levels')}", flush=True)
    return 0 if res["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

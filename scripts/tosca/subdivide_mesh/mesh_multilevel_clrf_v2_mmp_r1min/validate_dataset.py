"""Validate tosca_mm_clrf_v2_84_mmp_r1min (Task-4 checks + r1_min-specific plumbing).

Adds to the standard checks:
  * on-disk width == saved*ENTRY + POINT_FEATS + 1   (the +1 = r1_min_val column)
  * loader with use_r1_min=True routes r1_min_val to the dropout (non-None) while the
    MODEL item stays (model_cap, ENTRY) -> r1_min is NEVER a model feature
  * loader with use_r1_min=False on the SAME data ignores the column (dropout gets None)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")
ENTRY = 5          # xyz(3) + geodesic_center(1) + source_geo(1)
POINT_FEATS = 5    # trailing point-feature block in the NON-r1min layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--combined", required=True)
    ap.add_argument("--rings", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import yaml, torch
    from unittest.mock import patch
    from DataSets.gaussian_dataset import CombinedGaussianPatchDataset
    import DataSets.data_transformation as DT

    cfg = yaml.safe_load(Path(a.combined).read_text())
    saved_map = cfg["patch_max_neighbors"]["euclidean"]
    model_map = cfg["model_ring_size_mapping"]["euclidean"]
    assert cfg.get("use_r1_min_val") is True, "combined config must have use_r1_min_val: true"
    root = Path(a.root)
    animals = sorted(d.name for d in root.iterdir()
                     if d.is_dir() and not d.name.startswith("_"))
    res = {"root": a.root, "animals": animals, "rings": {}, "problems": []}

    # ---- 1. on-disk width == saved*ENTRY + POINT_FEATS + 1 (r1_min) ----
    for r in a.rings:
        saved = int(saved_map[r]); exp = saved * ENTRY + POINT_FEATS + 1
        rr = {"saved_cap": saved, "model_cap": int(model_map[r]),
              "expected_cols_with_r1min": exp, "total": 0, "per_animal": {},
              "n_nan": 0, "n_inf": 0}
        for an in animals:
            f = sorted((root / an).glob(f"gaussian_examples_ring{r}_n*.npy"))
            if not f:
                res["problems"].append(f"ring{r}/{an}: no npy"); continue
            arr = np.load(f[0], mmap_mode="r")
            n, cols = arr.shape
            if cols != exp:
                res["problems"].append(
                    f"ring{r}/{an}: width {cols} != {exp} (saved {saved} => "
                    f"culling OR missing r1_min column!)")
            k = min(n, 20000); idx = np.linspace(0, n - 1, k).astype(int)
            chunk = np.asarray(arr[idx])
            nn, ni = int(np.isnan(chunk).sum()), int(np.isinf(chunk).sum())
            rr["n_nan"] += nn; rr["n_inf"] += ni
            if nn or ni: res["problems"].append(f"ring{r}/{an}: NaN={nn} Inf={ni}")
            rr["per_animal"][an] = int(n); rr["total"] += int(n)
            print(f"  ring{r} {an:9s} n={n:>9,} cols={cols} (exp {exp}) NaN={nn} Inf={ni}")
        res["rings"][str(r)] = rr
        print(f"  ring{r} TOTAL = {rr['total']:,}  (saved {saved}->model {model_map[r]})\n")

    # ---- 2 & 3. loader plumbing (use a spy on _pre_norm_transform) ----
    print("=== loader r1_min plumbing ===")
    for r in a.rings:
        model = int(model_map[r])
        def probe(flag):
            ds = CombinedGaussianPatchDataset(config=a.combined, ring=r, use_r1_min=flag)
            seen = {}
            # spy the first sub-dataset's pre-norm transform
            sub = ds.datasets[0] if hasattr(ds, "datasets") else ds
            prev = sub._pre_norm_transform
            def spy(n, p, r1=None, **kw):
                seen["r1"] = r1 is not None; seen["w"] = int(n.shape[-1])
                return (n, p) if prev is None else prev(n, p, r1, **kw)
            sub._pre_norm_transform = spy
            nb, pf, tg, vm = ds[0]
            return seen, tuple(nb.shape), len(ds)
        s_true, shape_true, ln = probe(True)
        s_false, shape_false, _ = probe(False)
        ok = (s_true.get("r1") is True and s_false.get("r1") is False
              and shape_true == (model, ENTRY) and shape_false == (model, ENTRY)
              and s_true.get("w") == ENTRY)
        res["rings"][str(r)]["loader"] = {
            "dropout_gets_r1_when_true": s_true.get("r1"),
            "dropout_gets_r1_when_false": s_false.get("r1"),
            "nbr_entry_width_at_dropout": s_true.get("w"),
            "model_item_true": list(shape_true), "model_item_false": list(shape_false),
            "len": ln, "ok": bool(ok)}
        print(f"  ring{r}: dropout r1 (true/false)={s_true.get('r1')}/{s_false.get('r1')}  "
              f"model item={shape_true} (r1 NOT a feature: entry width at dropout="
              f"{s_true.get('w')}={ENTRY})  len={ln:,} -> {'OK' if ok else 'MISMATCH'}")
        if not ok:
            res["problems"].append(f"ring{r}: r1_min plumbing MISMATCH ({res['rings'][str(r)]['loader']})")

    res["overall"] = "PASS" if not res["problems"] else "FAIL"
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"\n=== {res['overall']} ===")
    for p in res["problems"][:20]:
        print("  PROBLEM:", p)
    print(f"wrote {a.out}")
    return 0 if res["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

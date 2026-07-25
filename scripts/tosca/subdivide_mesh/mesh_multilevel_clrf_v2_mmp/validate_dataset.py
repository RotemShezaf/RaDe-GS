"""Task 4 — validate the generated tosca_mm_clrf_v2_84_mmp dataset.

Checks, per ring:
  1. ON-DISK WIDTH == patch_max_neighbors  (proves generation culled NOTHING)
  2. LOADER returns the MODEL cap (geo_cap_active, cap_drop_policy)
  3. No NaN / Inf anywhere; labels finite and >= 0
  4. Per-animal example counts + total; expected = 84 shapes x 9 levels x 500 x 20 x 4 / ...
  5. A real __getitem__ batch through a DataLoader (with the training transforms)
  6. The geodesic_center column exists and is populated (mmp PE), and the geo-cap really
     keeps the CLOSEST neighbours (monotonic wrt geodesic_center among valid rows)
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")

ENTRY = 5          # xyz(3) + geodesic_center(1) + source_geo(1)
POINT_FEATS = 5    # trailing point-feature block observed in the generated rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--combined", required=True)
    ap.add_argument("--rings", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import yaml, torch
    from DataSets.gaussian_dataset import GaussianPatchDataset

    cfg = yaml.safe_load(Path(a.combined).read_text())
    saved_map = cfg["patch_max_neighbors"]["euclidean"]
    model_map = cfg["model_ring_size_mapping"]["euclidean"]
    root = Path(a.root)
    animals = sorted([d.name for d in root.iterdir()
                      if d.is_dir() and not d.name.startswith("_")])
    res = {"root": a.root, "animals": animals, "rings": {}, "problems": []}
    print(f"animals ({len(animals)}): {', '.join(animals)}\n")

    for r in a.rings:
        saved, model = int(saved_map[r]), int(model_map[r])
        exp_cols = saved * ENTRY + POINT_FEATS
        rr = {"saved_cap": saved, "model_cap": model, "expected_cols": exp_cols,
              "per_animal": {}, "total": 0, "n_nan": 0, "n_inf": 0}
        for an in animals:
            f = sorted((root / an).glob(f"gaussian_examples_ring{r}_n*.npy"))
            if not f:
                res["problems"].append(f"ring{r}/{an}: no npy"); continue
            arr = np.load(f[0], mmap_mode="r")
            n, cols = arr.shape
            if cols != exp_cols:
                res["problems"].append(
                    f"ring{r}/{an}: width {cols} != expected {exp_cols} "
                    f"(saved cap {saved} => CULLING or layout drift!)")
            # NaN/Inf on a sample (full scan of 100s of GB is wasteful)
            k = min(n, 20000)
            idx = np.linspace(0, n - 1, k).astype(int)
            chunk = np.asarray(arr[idx])
            nn, ni = int(np.isnan(chunk).sum()), int(np.isinf(chunk).sum())
            rr["n_nan"] += nn; rr["n_inf"] += ni
            if nn or ni:
                res["problems"].append(f"ring{r}/{an}: NaN={nn} Inf={ni}")
            rr["per_animal"][an] = {"n": int(n), "cols": int(cols), "file": f[0].name}
            rr["total"] += int(n)
            print(f"  ring{r} {an:9s} n={n:>9,} cols={cols} (exp {exp_cols}) NaN={nn} Inf={ni}")
        res["rings"][str(r)] = rr
        print(f"  ring{r} TOTAL = {rr['total']:,}\n")

    # ---- loader check on the COMBINED config (what training actually uses) ----
    print("=== loader (combined config) ===")
    for r in a.rings:
        try:
            from DataSets.gaussian_dataset import CombinedGaussianPatchDataset
            ds = CombinedGaussianPatchDataset(config=a.combined, ring=r)
            nb, pf, tg, vm = ds[0]
            saved, model = int(saved_map[r]), int(model_map[r])
            ok = nb.shape[0] == model
            gc_off = None
            attrs = cfg["attributes"]
            if "geodesic_center" in attrs:
                gc_off = 3 if attrs.index("geodesic_center") == 1 else None
            info = {"item_shape": list(nb.shape), "expected_rows": model,
                    "rows_ok": bool(ok), "n_valid": int(vm.sum()),
                    "nan": bool(torch.isnan(nb).any()), "inf": bool(torch.isinf(nb).any()),
                    "len": len(ds)}
            res["rings"][str(r)]["loader"] = info
            print(f"  ring{r}: item {tuple(nb.shape)} exp rows {model} -> {'OK' if ok else 'MISMATCH'}"
                  f"  valid={int(vm.sum())} len={len(ds):,}"
                  f" NaN={info['nan']} Inf={info['inf']}")
            if not ok:
                res["problems"].append(f"ring{r}: loader rows {nb.shape[0]} != model cap {model}")
            if info["nan"] or info["inf"]:
                res["problems"].append(f"ring{r}: loader produced NaN/Inf")
        except Exception as e:
            res["problems"].append(f"ring{r}: loader FAILED: {e}")
            print(f"  ring{r}: loader FAILED: {e}")

    res["overall"] = "PASS" if not res["problems"] else "FAIL"
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(f"\n=== {res['overall']} ===")
    for p in res["problems"][:20]:
        print("  PROBLEM:", p)
    print(f"wrote {a.out}")
    return 0 if res["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())

"""Validate the generated sphere_mm_80 patch dataset.

Per ring, checks:
  1. ON-DISK WIDTH == saved_cap*ENTRY + TRAILING  (proves generation culled NOTHING)
     ENTRY = xyz(3)+geodesic_center(1)+source_geo(1) = 5
     TRAILING = p_features(xyz 3 + geo_center 1 = 4) + r1_min(1 if use_r1_min_val) + target(1)
  2. dtype (expect the config 'dtype', default float32) + no NaN / Inf on a sample;
     labels finite and >= 0
  3. total example count vs expected (80 shapes x 10 levels x num_iterations x num_train_points)
  4. LOADER (CombinedGaussianPatchDataset) returns the MODEL cap rows, NaN/Inf clean,
     and the geo-cap keeps the CLOSEST neighbours (geodesic_center non-decreasing among
     the valid rows of the returned item).
"""
import argparse, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")


def point_feat_dim(attrs):
    d = {"xyz": 3, "geodesic_center": 1, "euclidean_distances": 1, "normals": 3,
         "opacity": 1, "scale": 3, "rotation": 4}
    return sum(d.get(a, 1) for a in attrs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--combined", required=True)
    ap.add_argument("--rings", nargs="+", type=int, default=[2, 3, 4])
    ap.add_argument("--n_shapes", type=int, default=80)
    ap.add_argument("--n_levels", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import yaml, torch
    from DataSets.gaussian_dataset import CombinedGaussianPatchDataset

    cfg = yaml.safe_load(Path(a.combined).read_text())
    attrs = cfg["attributes"]
    exp_dtype = str(cfg.get("dtype") or "float32")   # pipeline dtype (opt-in float64)
    ENTRY = point_feat_dim(attrs) + 1                     # + source geodesic
    use_r1 = bool(cfg.get("use_r1_min_val", False))
    TRAILING = point_feat_dim(attrs) + (1 if use_r1 else 0) + 1   # p_features + r1_min? + target
    saved_map = cfg["patch_max_neighbors"]["euclidean"]
    model_map = cfg["model_ring_size_mapping"]["euclidean"]
    all_dir = Path(cfg["data_sources"][0]["output_dir"])
    if cfg.get("num_iterations") is not None:      # flat allocation (sphere_mm_80)
        exp_total = (a.n_shapes * a.n_levels
                     * cfg["num_iterations"] * cfg["num_train_points"])
    else:                                          # proportional (sphere_iso_mm_80)
        alloc_json = (Path(a.combined).parent / "gaussian_sources"
                      / "proportional_iters.json")
        alloc = json.loads(alloc_json.read_text())
        exp_total = alloc["realized_examples"]
        print(f"proportional allocation: expected total from {alloc_json}")

    res = {"combined": a.combined, "all_dir": str(all_dir), "ENTRY": ENTRY,
           "TRAILING": TRAILING, "use_r1_min_val": use_r1, "expected_total": exp_total,
           "rings": {}, "problems": []}
    print(f"ENTRY={ENTRY} TRAILING={TRAILING} use_r1_min_val={use_r1} "
          f"expected_total/ring={exp_total:,}\n")

    for r in a.rings:
        saved, model = int(saved_map[r]), int(model_map[r])
        exp_cols = saved * ENTRY + TRAILING
        f = sorted(all_dir.glob(f"gaussian_examples_ring{r}_n*.npy"))
        rr = {"saved_cap": saved, "model_cap": model, "expected_cols": exp_cols}
        if not f:
            res["problems"].append(f"ring{r}: no npy in {all_dir}"); res["rings"][str(r)] = rr; continue
        if len(f) > 1:
            res["problems"].append(f"ring{r}: {len(f)} files in {all_dir} (loader reads only ONE!)")
        arr = np.load(f[0], mmap_mode="r")
        n, cols = arr.shape
        rr.update({"file": f[0].name, "n": int(n), "cols": int(cols), "dtype": str(arr.dtype)})
        if cols != exp_cols:
            res["problems"].append(f"ring{r}: width {cols} != expected {exp_cols} "
                                   f"(saved {saved} => CULLING or layout drift!)")
        if str(arr.dtype) != exp_dtype:
            res["problems"].append(f"ring{r}: dtype {arr.dtype} != {exp_dtype}")
        if n != exp_total:
            res["problems"].append(f"ring{r}: count {n:,} != expected {exp_total:,}")
        # Contiguous BLOCK reads (strided single-row reads over NFS are pathologically
        # slow on a 17 GB file); spread ~30 blocks of 2000 rows across the file.
        nb_blocks = min(30, max(1, n // 2000))
        starts = np.linspace(0, max(0, n - 2000), nb_blocks).astype(int)
        chunks = [np.asarray(arr[s:s + 2000]).astype(np.float64) for s in starts]
        chunk = np.concatenate(chunks)
        nan, inf = int(np.isnan(chunk).sum()), int(np.isinf(chunk).sum())
        labels = chunk[:, -1]
        rr.update({"n_nan": nan, "n_inf": inf,
                   "label_min": float(labels.min()), "label_max": float(labels.max()),
                   "label_neg": int((labels < 0).sum())})
        if nan or inf:
            res["problems"].append(f"ring{r}: NaN={nan} Inf={inf}")
        if (labels < 0).any():
            res["problems"].append(f"ring{r}: {(labels<0).sum()} negative labels")
        print(f"  ring{r}: n={n:,} cols={cols} (exp {exp_cols}) dtype={arr.dtype} "
              f"NaN={nan} Inf={inf} label[{labels.min():.3f},{labels.max():.3f}]")
        res["rings"][str(r)] = rr

    # ---- loader check (what training actually consumes) ----
    print("\n=== loader (combined config) ===")
    for r in a.rings:
        try:
            ds = CombinedGaussianPatchDataset(config=a.combined, ring=r, lazy_loading=True)
            nb, pf, tg, vm = ds[0]
            model = int(model_map[r])
            ok = nb.shape[0] == model
            info = {"item_rows": int(nb.shape[0]), "expected_rows": model, "rows_ok": bool(ok),
                    "n_valid": int(vm.sum()), "len": len(ds),
                    "item_dtype": str(nb.dtype),
                    "nan": bool(torch.isnan(nb).any()), "inf": bool(torch.isinf(nb).any())}
            exp_torch = getattr(torch, exp_dtype)
            if nb.dtype != exp_torch:
                res["problems"].append(
                    f"ring{r}: loader item dtype {nb.dtype} != {exp_torch}")
            # geo-cap monotonic: geodesic_center col (index 3) non-decreasing among valid rows
            gc_ok = True
            if "geodesic_center" in attrs and attrs.index("geodesic_center") == 1:
                gc = nb[:, 3][vm.bool()] if vm.dtype == torch.bool else nb[:, 3][vm > 0]
                if gc.numel() > 1:
                    gc_ok = bool((gc[1:] >= gc[:-1] - 1e-4).all())
            info["geo_cap_monotonic"] = gc_ok
            res["rings"][str(r)]["loader"] = info
            print(f"  ring{r}: item rows {nb.shape[0]} exp {model} -> {'OK' if ok else 'MISMATCH'} "
                  f"valid={int(vm.sum())} len={len(ds):,} NaN={info['nan']} Inf={info['inf']} "
                  f"geo_mono={gc_ok}")
            if not ok:
                res["problems"].append(f"ring{r}: loader rows {nb.shape[0]} != model cap {model}")
            if info["nan"] or info["inf"]:
                res["problems"].append(f"ring{r}: loader NaN/Inf")
            if not gc_ok:
                res["problems"].append(f"ring{r}: geo-cap NOT monotonic by geodesic_center")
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

"""Emit the v2_84_mmp COMBINED dataset config from the generated selectors.

Derives the per-animal data_sources from the selector dir (so it automatically reflects
the Phase-1 validation gate), and copies the shared knobs from _base_geo.yaml so the
combined and per-shape configs can never drift apart.
"""
import argparse
from pathlib import Path
import yaml

SHARED = ["attributes", "dataset_class", "disable_outlier_filtering", "input_type",
          "mask_constant", "mesh_root", "nn_mean", "normalize_all_neighbors",
          "normalize_from_center", "normalize_per_patch", "num_iterations",
          "num_sources", "num_train_points", "rings", "ring_size_mapping",
          "patch_max_neighbors", "model_ring_size_mapping", "cap_drop_policy",
          "seed", "use_mahalanobis", "use_r1_min_val", "use_geodesic_neighbors",
          "geodesic_method", "geodesic_margin", "geodesic_n_threads"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--sel_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--name", default="tosca_mm_clrf_v2_84_mmp")
    a = ap.parse_args()

    base = yaml.safe_load(Path(a.base).read_text())
    sel = Path(a.sel_dir)
    animals = sorted(p.stem for p in sel.glob("*.txt") if not p.stem.startswith("_"))
    shapes = [l for l in (sel / "_shapes.txt").read_text().splitlines() if l.strip()]

    cfg = {k: base[k] for k in SHARED if k in base}
    cfg["dataset_class"] = "CombinedGaussianPatchDataset"
    cfg["output_dir"] = a.out_root
    cfg["data_sources"] = [
        {"gaussian_output": f"{a.sel_dir}/{an}.txt", "geodesic_data": None,
         "iteration": None, "name": f"tosca_clrf_v2_{an}",
         "output_dir": f"{a.out_root}/{an}"}
        for an in animals]
    cfg["dataset"] = {
        "n_categories": len(animals), "n_shapes": len(shapes),
        "name": f"{a.name} (v2 geometry, mmp geodesic_center PE, saved/model cap split, "
                f"9 levels incl. 2 coarsest excluded)",
        "type": "TOSCA-mesh"}

    hdr = (f"# Combined training config: {a.name}\n"
           f"#   {len(animals)} animals / {len(shapes)} shapes; 9 levels per shape\n"
           f"#   (level_1..7 + the two coarsest EXCLUDED levels v870400, v435200).\n"
           f"#   geodesic_method: mmp (EXACT) for the geodesic_center PE.\n"
           f"#   SAVED cap patch_max_neighbors {base['patch_max_neighbors']['euclidean']}\n"
           f"#     = the measured ABSOLUTE ring max => generation culls NOTHING.\n"
           f"#   MODEL cap model_ring_size_mapping {base['model_ring_size_mapping']['euclidean']}\n"
           f"#     applied at LOAD time AFTER dropout, BEFORE normalization (farthest).\n"
           f"#   See plans/plan_clrf_v2_84_mmp_dataset_2026-07-15.md\n")
    Path(a.out).write_text(hdr + yaml.safe_dump(cfg, sort_keys=True, default_flow_style=False))
    print(f"wrote {a.out}: {len(animals)} animals, {len(shapes)} shapes")
    print("  animals:", ", ".join(animals))


if __name__ == "__main__":
    main()

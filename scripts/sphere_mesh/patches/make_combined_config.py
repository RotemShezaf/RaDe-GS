"""Build combined_sphere_mm_80.yaml from _base_geo.yaml (single source of truth).

The sphere track has ONE data source (all 80 shapes share one selector
``gaussian_sources/spheres_all.txt``), so the combined config is just the base
config with ``dataset_class: CombinedGaussianPatchDataset``, the single
``data_sources`` entry, and the dataset-metadata block layered on top. Keeping this
generated (not hand-edited) guarantees the caps / r1_min / geodesic_method can never
drift from the base the generator actually reads.

Usage:
  python scripts/sphere_mesh/patches/make_combined_config.py \
    [--base DataSets/configs/sphere/mesh_multilevel/_base_geo.yaml] \
    [--out  DataSets/configs/sphere/mesh_multilevel/combined_sphere_mm_80.yaml] \
    [--out_root TrainData/datasets/gaussian_patches/sphere_mm_80]
"""
import argparse
from pathlib import Path
import yaml

BASE = "DataSets/configs/sphere/mesh_multilevel/_base_geo.yaml"
OUT = "DataSets/configs/sphere/mesh_multilevel/combined_sphere_mm_80.yaml"
SEL = "DataSets/configs/sphere/mesh_multilevel/gaussian_sources/spheres_all.txt"
OUT_ROOT = "TrainData/datasets/gaussian_patches/sphere_mm_80"

HEADER = (
    "# Combined training config: sphere_mm_80  (GENERATED from _base_geo.yaml by\n"
    "# scripts/sphere_mesh/patches/make_combined_config.py -- DO NOT hand-edit; edit the\n"
    "# base and regenerate so caps / r1_min / geodesic_method cannot drift.)\n"
    "#   80 noisy unit spheres x 10 independent pyacvd levels (435200..850).\n"
    "#   ANALYTIC great-circle geodesic GT (128 sources/level), mmp geodesic_center PE.\n"
    "#   Saved caps 38/71/108 (exact ring maxima => 0 culling); model caps 16/34/58\n"
    "#   (~p99.9 of the VALID-neighbour distribution). use_r1_min_val: true.\n"
    "# See plans/plan_sphere_patches_2026-07-17.md.\n"
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=BASE)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--sel", default=SEL)
    ap.add_argument("--out_root", default=OUT_ROOT)
    ap.add_argument("--source_name", default="sphere_mm_all")
    ap.add_argument("--name", default="sphere_mm_80 (noisy unit spheres, "
                                      "analytic geodesic, mmp PE, 10 levels)",
                    help="dataset.name for the combined config")
    ap.add_argument("--n_shapes", type=int, default=80)
    ap.add_argument("--header", default=None,
                    help="override the generated-file header comment "
                         "(newlines allowed; '# ' prefixes added per line)")
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.base).read_text())

    # Combined-specific overlay.
    cfg["dataset_class"] = "CombinedGaussianPatchDataset"
    cfg["output_dir"] = a.out_root
    cfg["data_sources"] = [{
        "name": a.source_name,
        "gaussian_output": a.sel,
        "geodesic_data": None,
        "iteration": None,
        "output_dir": f"{a.out_root}/all",
    }]
    cfg["dataset"] = {
        "name": a.name,
        "type": "Sphere-mesh",
        "n_categories": 1,
        "n_shapes": a.n_shapes,
    }
    # Base-only per-shape launcher scalars are meaningless in the combined config.
    for k in ("gaussian_output", "geodesic_data", "iteration"):
        cfg.pop(k, None)

    header = HEADER if a.header is None else (
        "".join(f"# {line}\n" for line in a.header.splitlines()))
    out = Path(a.out)
    out.write_text(header + yaml.safe_dump(cfg, sort_keys=True, default_flow_style=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

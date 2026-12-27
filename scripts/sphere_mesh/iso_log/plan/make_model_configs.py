#!/usr/bin/env python3
"""Training configs of E2 and E3 (plan_experiment_run_E1_E3_2026-12-17).

Every config is the reference recipe `combined_sphere_iso_log_mm_80_k4_geo_ring4.yaml`
(2 layers, ring 4, 572k parameters, float64 data / float32 network, 150 epochs, seed 42;
identical for every allocation) with ONLY the keys listed per run changed:

  E2a  sphere_iso_log_mm_80_k4f1_hfmm_base_ring4     V^4 with a 1 % floor, no h
           dataset_config -> ..._k4f1_hfmm (row lists over two existing datasets)
  E2b  sphere_iso_log_mm_80_k4f1_hfmm_hemb_ring4     the same rows + h-embedding
           + model.h_embedding: sinusoidal_log
  E2c  sphere_iso_log_mm_80_uniform_hfmm_w4_ring4    uniform sampling, loss weight h^-4
           dataset_config -> ..._uniform_hfmm; training.loss_weight_file (V^2 / mean);
           best checkpoint and early stopping on the WEIGHTED validation MAE
  E3a  sphere_iso_log_mm_80_k4_hfmm_corrb_ring4      u = u_FMM + h * C * tanh(raw / C)
           dataset_config -> ..._k4_hfmm; model.formulation: fmm_correction;
           model.uc_bound: C = 1.5 x max |u_C| of the training rows
  E3b  sphere_iso_log_mm_80_k4_hfmm_addfac_ring4     u = |x - x0| + u1, u1 in / u1 out
           dataset_config -> ..._k4_hfmm_se (side-car column src_euclid);
           model.formulation: additive_factorization

Also: save_dir / log_file / wandb_run_name, infrastructure.num_workers (18, as in the
Haber round: several runs share one host).

    python scripts/sphere_mesh/iso_log/plan/make_model_configs.py
"""
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
SRC = ROOT / "models/configs/sphere/mesh_multilevel_iso_log"
DST = ROOT / "models/configs/sphere/mesh_multilevel_iso_log_plan"
CKPT = "./checkpoints/sphere/mesh_multilevel_iso_log_plan"
PARENT = "sphere_iso_log_mm_80_k4_geo_ring4"
DS = "DataSets/configs/sphere"
PATCHES = "TrainData/datasets/gaussian_patches"
UC_FACTOR = 1.5


def uc_bound() -> float:
    """C = 1.5 x the largest |u_C| over the training rows of the V^4 dataset.
    u_C = (u - u_FMM) / h is dimensionless — the same number in the data frame
    (validate_hfmm_dataset.py: (target - fmm) / h_rel of the stored row) and in the
    model's normalized frame (Stage 2 divides numerator and h_rel by the same max_dist)."""
    v = json.loads((ROOT / PATCHES / "sphere_iso_log_mm_80_k4_hfmm/_validate_hfmm.json").read_text())
    return UC_FACTOR * float(v["uc_abs_max"])


def runs():
    c = uc_bound()
    return [
        ("E2a", "sphere_iso_log_mm_80_k4f1_hfmm_base_ring4",
         f"{DS}/mesh_multilevel_iso_log_k4f1_hfmm/combined_sphere_iso_log_mm_80_k4f1_hfmm.yaml",
         dict(h_embedding="none", formulation="full"), {},
         "V^4 allocation with a 1 % floor per level, no h"),
        ("E2b", "sphere_iso_log_mm_80_k4f1_hfmm_hemb_ring4",
         f"{DS}/mesh_multilevel_iso_log_k4f1_hfmm/combined_sphere_iso_log_mm_80_k4f1_hfmm.yaml",
         dict(h_embedding="sinusoidal_log", formulation="full"), {},
         "the rows of E2a + sinusoidal embedding of log h"),
        ("E2c", "sphere_iso_log_mm_80_uniform_hfmm_w4_ring4",
         f"{DS}/mesh_multilevel_iso_log_uniform_hfmm/combined_sphere_iso_log_mm_80_uniform_hfmm.yaml",
         dict(h_embedding="none", formulation="full"),
         dict(loss_weight_file=f"{PATCHES}/sphere_iso_log_mm_80_uniform_hfmm_w4/loss_weights_v2.npy",
              loss_weight_selection="weighted_mae"),
         "uniform sampling, loss weight h^-4 = V^2 / mean (mean weight 1)"),
        ("E3a", "sphere_iso_log_mm_80_k4_hfmm_corrb_ring4",
         f"{DS}/mesh_multilevel_iso_log_k4_hfmm/combined_sphere_iso_log_mm_80_k4_hfmm.yaml",
         dict(h_embedding="none", formulation="fmm_correction", uc_bound=round(c, 12)), {},
         f"u = u_FMM + h * C * tanh(raw / C), C = {UC_FACTOR} x max|u_C| = {c:.6f}"),
        ("E3b", "sphere_iso_log_mm_80_k4_hfmm_addfac_ring4",
         f"{DS}/mesh_multilevel_iso_log_k4_hfmm_se/combined_sphere_iso_log_mm_80_k4_hfmm_se.yaml",
         dict(h_embedding="none", formulation="additive_factorization"), {},
         "u = |x - x0| + u1; the network sees and predicts u1"),
    ]


def main():
    DST.mkdir(parents=True, exist_ok=True)
    base = yaml.safe_load((SRC / f"combined_{PARENT}.yaml").read_text())
    for tag, name, ds_cfg, model_opts, train_opts, what in runs():
        cfg = yaml.safe_load(yaml.safe_dump(base))             # deep copy
        cfg["dataset"]["dataset_config"] = ds_cfg
        cfg["model"].update(model_opts)
        cfg["training"].update(train_opts)
        cfg["infrastructure"]["save_dir"] = f"{CKPT}/{name}"
        cfg["infrastructure"]["num_workers"] = 18
        cfg["logging"]["log_file"] = f"{CKPT}/{name}/train.log"
        cfg["logging"]["wandb_run_name"] = name.replace("_", "-")
        changed = ", ".join(f"{k}: {v}" for k, v in {**model_opts, **train_opts}.items())
        header = (
            f"# {name} — {tag} of plan_experiment_run_E1_E3_2026-12-17.\n"
            f"#   {what}\n"
            f"# GENERATED by scripts/sphere_mesh/iso_log/plan/make_model_configs.py from\n"
            f"# combined_{PARENT}.yaml; only dataset_config, the keys below and the\n"
            f"# save / log names (and num_workers 18) differ.\n"
            f"#   {changed}\n")
        (DST / f"combined_{name}.yaml").write_text(header + yaml.safe_dump(cfg, sort_keys=False))
        print(f"written: {tag}  combined_{name}.yaml")


if __name__ == "__main__":
    main()

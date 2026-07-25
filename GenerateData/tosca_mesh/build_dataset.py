"""Build a complete TOSCA mesh-track dataset: selection + txts + configs + scripts.

Given a target size, this:
  1. selects a category-balanced shape set (shape_selection),
  2. writes shape/level/per-category source txts,
  3. emits a CombinedGaussianPatchDataset config (input_type: mesh, one data_source
     per category) + a GaussianPatchTransformer model config,
  4. emits a scripts folder (thin wrappers over the generic mesh-track launchers).

This is the engine wrapped by the ``create_new_dataset`` skill.

Example::

    python -m GenerateData.tosca_mesh.build_dataset --name tosca_mesh90 --total 90 --ring 3
"""

from __future__ import annotations

import argparse
import os
import stat
from pathlib import Path
from typing import Dict, List

import yaml

from GenerateData.tosca_mesh.shape_selection import scan_pool, select_balanced, write_outputs

REPO = Path(__file__).resolve().parents[2]


def _rel(p) -> str:
    return os.path.relpath(str(p), str(REPO))


def write_dataset_config(path, *, name: str, categories: List[str], sources_dir: str,
                         mesh_root: str, patches_root: str, attributes: List[str],
                         rings: List[int], num_iterations: int, num_sources: int,
                         num_train_points: int, ring_size_mapping: Dict) -> None:
    data_sources = []
    for c in categories:
        data_sources.append({
            "name": f"{name}_{c}",
            "gaussian_output": f"{sources_dir}/{name}_{c}.txt",
            "geodesic_data": None,
            "output_dir": f"{patches_root}/{c}",
            "weight": 1.0,
            "iteration": None,
        })
    cfg = {
        "dataset_class": "CombinedGaussianPatchDataset",
        "input_type": "mesh",
        "mesh_root": mesh_root,
        "output_dir": patches_root,
        "data_sources": data_sources,
        "num_iterations": num_iterations,
        "num_sources": num_sources,
        "num_train_points": num_train_points,
        "seed": 42,
        "use_mahalanobis": False,
        "disable_outlier_filtering": True,
        "normalize_per_patch": False,
        "rings": rings,
        "ring_size_mapping": ring_size_mapping,
        "attributes": attributes,
        "nn_mean": 1,
        "use_r1_min_val": True,
        "mask_constant": -10.0,
        "dataset": {"name": f"{name} (mesh vertices, {'+'.join(attributes)})",
                    "type": "TOSCA-mesh", "n_categories": len(categories)},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# Auto-generated mesh-track dataset config: {name}\n")
        f.write("# input_type: mesh -> mesh-topology rings, xyz-only.\n")
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)


def write_model_config(path, *, name: str, dataset_config: str, ring: int) -> None:
    cfg = {
        "dataset": {"dataset_config": dataset_config, "ring": ring, "train_split": 0.8,
                    "use_r1_min": True,
                    "transforms": [{"name": "GaussianPatchCanonicalRotate"},
                                   {"name": "SparseContextDropout", "min_valid": 1,
                                    "max_valid_ratio": 1.0, "p": 0.5, "p_dropout": 1,
                                    "max_dropout_ratio": 1.0}],
                    "subset_seed": 42, "max_examples": None},
        "model": {"embed_dim": 128, "encoder_depth": 4, "num_heads": 8, "mlp_ratio": 4.0,
                  "dropout": 0.0005, "attn_dropout": 0.0005, "drop_path_rate": 0.0005,
                  "point_attributes": None, "pool": "max", "pos_encoding_type": "index",
                  "encoder_type": "linear"},
        "training": {"num_epochs": 100, "batch_size": 256, "learning_rate": 3.0e-4,
                     "min_learning_rate": 1.0e-6, "weight_decay": 5.0e-5, "loss_type": "mse",
                     "blended_mse_lambda": 1, "huber_delta": 1.0, "gradient_clip_norm": 1.0,
                     "seed": 42},
        "early_stopping_cfg": {"early_stopping": True, "patience": 8, "min_delta": 0.0},
        "infrastructure": {"save_dir": f"./checkpoints/subdivide_mesh/{name}_ring{ring}",
                           "save_every": 10, "num_workers": 6},
        "logging": {"use_wandb": True, "wandb_project": "gaussian-patch-transformer",
                    "wandb_run_name": f"{name}-ring{ring}",
                    "log_file": f"./checkpoints/subdivide_mesh/{name}_ring{ring}/train.log"},
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        f.write(f"# Auto-generated mesh-track model config: {name} ring {ring}\n")
        yaml.dump(cfg, f, default_flow_style=False, sort_keys=False)


def _chmod_x(p):
    os.chmod(p, os.stat(p).st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def write_scripts(scripts_dir, *, name: str, shapes_txt: str, dataset_config: str,
                  model_config: str, num_sources: int, current_sources: int) -> None:
    scripts_dir = Path(scripts_dir)
    scripts_dir.mkdir(parents=True, exist_ok=True)
    mesh_scripts = "scripts/tosca/subdivide_mesh"
    files = {
        "build_meshes.sh":
            f"#!/bin/bash\n# Build multi-level meshes for the {name} dataset (parallel srun).\n"
            f"set -eo pipefail\ncd {_rel(REPO)} 2>/dev/null || cd \"$(git rev-parse --show-toplevel)\"\n"
            f"bash {mesh_scripts}/create_mesh_levels_all.sh --shapes_file {shapes_txt} \"$@\"\n",
        "compute_geodesic.sh":
            f"#!/bin/bash\n# Compute geodesic GT for {name} ({num_sources} sources, {current_sources} current).\n"
            f"set -eo pipefail\ncd \"$(git rev-parse --show-toplevel)\"\n"
            f"bash {mesh_scripts}/compute_mesh_geodesic_all.sh --shapes_file {shapes_txt} "
            f"--num_sources {num_sources} --current_sources {current_sources} \"$@\"\n",
        "generate_patches.sh":
            f"#!/bin/bash\n# Generate mesh training patches for {name}.\n"
            f"set -eo pipefail\ncd \"$(git rev-parse --show-toplevel)\"\n"
            f"python DataSets/create_tosca_training_patches.py --config {dataset_config} \"$@\"\n",
        "train.sh":
            f"#!/bin/bash\n# Train the {name} mesh transformer.\n"
            f"set -eo pipefail\ncd \"$(git rev-parse --show-toplevel)\"\n"
            f"python models/train_gaussian_patch_transformer.py --train_config {model_config} \"$@\"\n",
        "README.md":
            f"# {name} — mesh-track dataset pipeline\n\n"
            f"1. `bash build_meshes.sh` — multi-level meshes (parallel; add `--dry` to preview).\n"
            f"2. `bash compute_geodesic.sh` — geodesic GT ({num_sources} sources, {current_sources}/run; resumable).\n"
            f"3. `bash generate_patches.sh` — mesh patches.\n"
            f"4. `bash train.sh` — train.\n\n"
            f"Shapes: `{shapes_txt}` · Dataset cfg: `{dataset_config}` · Model cfg: `{model_config}`\n",
    }
    for fn, content in files.items():
        p = scripts_dir / fn
        p.write_text(content)
        if fn.endswith(".sh"):
            _chmod_x(p)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Build a TOSCA mesh-track dataset (configs+scripts).")
    ap.add_argument("--name", default="tosca_mesh90")
    ap.add_argument("--total", type=int, default=90)
    ap.add_argument("--ring", type=int, default=3)
    ap.add_argument("--attributes", nargs="+", default=["xyz"])
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--rings", type=int, nargs="+", default=[2, 3])
    ap.add_argument("--num_iterations", type=int, default=1000)
    ap.add_argument("--num_sources_patch", type=int, default=4)
    ap.add_argument("--num_train_points", type=int, default=50)
    ap.add_argument("--geo_num_sources", type=int, default=64)
    ap.add_argument("--geo_current_sources", type=int, default=32)
    ap.add_argument("--data_root", default="TrainData/TOSCA")
    ap.add_argument("--mesh_root", default="TrainData/TOSCA/mesh_multilevel")
    args = ap.parse_args(argv)

    base = REPO / "DataSets/configs/tosca/subdivide_mesh/dataset_90"
    sources_dir = base / "gaussian_sources"
    patches_root = f"TrainData/datasets/gaussian_patches/{args.name}"
    dataset_cfg = base / f"combined_{args.name}.yaml"
    model_cfg = REPO / f"models/configs/subdivide_mesh/combined_{args.name}_ring{args.ring}.yaml"
    scripts_dir = REPO / "scripts/tosca/subdivide_mesh/dataset_90"
    ring_size_mapping = {"euclidean": {2: 64, 3: 256, 4: 512}}

    pool = scan_pool(args.data_root)
    selected, _ = select_balanced(pool, args.total)
    summary = write_outputs(selected, sources_dir, args.name, args.levels)
    categories = list(summary["per_category"].keys())

    write_dataset_config(dataset_cfg, name=args.name, categories=categories,
                         sources_dir=_rel(sources_dir), mesh_root=args.mesh_root,
                         patches_root=patches_root, attributes=args.attributes,
                         rings=args.rings, num_iterations=args.num_iterations,
                         num_sources=args.num_sources_patch,
                         num_train_points=args.num_train_points,
                         ring_size_mapping=ring_size_mapping)
    write_model_config(model_cfg, name=args.name, dataset_config=_rel(dataset_cfg), ring=args.ring)
    write_scripts(scripts_dir, name=args.name, shapes_txt=_rel(sources_dir / f"{args.name}_shapes.txt"),
                  dataset_config=_rel(dataset_cfg), model_config=_rel(model_cfg),
                  num_sources=args.geo_num_sources, current_sources=args.geo_current_sources)

    print(f"[build_dataset] {args.name}: {summary['n_shapes']} shapes / "
          f"{len(categories)} categories")
    print(f"  dataset config: {_rel(dataset_cfg)}")
    print(f"  model config:   {_rel(model_cfg)}")
    print(f"  scripts:        {_rel(scripts_dir)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

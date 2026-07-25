#!/usr/bin/env python3
"""Generate dataset/training configs for the subdivide TOSCA variant.

Supports both the legacy √3 (Kobbelt 2000) scheme and the MBASS butterfly
scheme (Jeong, Kim, Yoon, Appl. Math. Lett. 154 (2024) 109087). The
default is **butterfly with ω = 0.4**, the smallest tension parameter for
which Theorem 4.1 of the paper guarantees C² continuity of the limit
surface; with the per-step 4× vertex growth this lands every TOSCA shape
at V ∈ [1M, 4M] (~2M) with at most 4 subdivision steps.

For every TOSCA shape that has a ``mesh_high_res_*.ply`` mesh, this script:

1. Computes the number of subdivision steps required for the cached GT mesh
   to reach ``--target_vertex_count`` vertices.
2. Writes per-shape, per-animal, and combined gaussian-source ``.txt`` lists
   under ``DataSets/configs/tosca/subdivide/gaussian_sources/`` with paths
   of the form
   ``TrainData/TOSCA/SyntheticColmapData/blue_texture/<shape>/high_res_subdivide[_butterfly]_<N>/decoupled_appearance/output``.
3. Writes mirrored per-shape, per-animal, and ``combined_tosca_all.yaml``
   dataset configs under ``DataSets/configs/tosca/subdivide/``.
4. Writes a flat ``subdivide_steps.txt`` map (``shape <ws> steps``) used by
   the render and train wrappers to look up per-shape step counts.

Re-run any time the set of available high-res shapes, the scheme, or the
target vertex count changes. Output paths and step counts are deterministic.

Usage:
    # Default (butterfly ω=0.4, target ~1M → V ∈ [1M, 4M] ≈ 2M)
    python scripts/tosca/generate_subdivide_configs.py

    # Legacy √3 scheme:
    python scripts/tosca/generate_subdivide_configs.py \
        --scheme sqrt3 --target_vertex_count 2000000

Outputs are overwritten in place; commit deliberately.
"""
from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trimesh  # noqa: E402

from GenerateData.utils.mesh_subdivision import compute_subdivision_steps  # noqa: E402

DATA_ROOT = PROJECT_ROOT / "TrainData" / "TOSCA" / "processed"
SUBDIV_DIR = PROJECT_ROOT / "DataSets" / "configs" / "tosca" / "subdivide"
SOURCES_DIR = SUBDIV_DIR / "gaussian_sources"
SYNTH_BASE = "TrainData/TOSCA/SyntheticColmapData"

_SHAPE_RE = re.compile(r"^([a-zA-Z]+)\d+$")


def shape_to_animal(shape: str) -> str:
    m = _SHAPE_RE.match(shape)
    if not m:
        raise ValueError(f"Cannot parse animal from shape '{shape}'")
    return m.group(1)


def collect_high_res_shapes() -> List[Tuple[str, int]]:
    """Return [(shape, vertex_count), ...] for all shapes with high_res mesh."""
    out = []
    for shape_dir in sorted(DATA_ROOT.iterdir()):
        if not shape_dir.is_dir():
            continue
        candidates = sorted(shape_dir.glob("mesh_high_res_*.ply"))
        # Drop any cached subdivided variants
        candidates = [p for p in candidates if "_subdivide_" not in p.name]
        if not candidates:
            continue
        v = trimesh.load(str(candidates[0]), process=False).vertices
        out.append((shape_dir.name, len(v)))
    return out


def gaussian_path(
    shape: str,
    steps: int,
    scheme: str = "butterfly",
    texture_label: str = "blue",
    lighting_dir: str = "decoupled_appearance",
) -> str:
    tag = "_butterfly" if scheme == "butterfly" else ""
    return (
        f"{SYNTH_BASE}/{texture_label}_texture/{shape}/high_res_subdivide{tag}_{steps}/"
        f"{lighting_dir}/output"
    )


def write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)
    print(f"  wrote {path.relative_to(PROJECT_ROOT)}")


# ---------------------------------------------------------------------------
#  Source list (.txt) writers
# ---------------------------------------------------------------------------

def write_gaussian_sources(
    steps_by_shape: Dict[str, int],
    scheme: str,
    omega: float,
    texture_label: str = "blue",
    lighting_dir: str = "decoupled_appearance",
) -> None:
    by_animal: Dict[str, List[str]] = defaultdict(list)
    all_shapes: List[str] = []
    scheme_label = (
        f"butterfly ω={omega:g}" if scheme == "butterfly" else "√3"
    )
    res_tag = "_butterfly" if scheme == "butterfly" else ""

    # Per-shape *_<label>_all.txt
    for shape, steps in steps_by_shape.items():
        animal = shape_to_animal(shape)
        line = gaussian_path(shape, steps, scheme=scheme,
                             texture_label=texture_label, lighting_dir=lighting_dir)
        by_animal[animal].append(line)
        all_shapes.append(line)

        content = (
            f"# Gaussian output paths for TOSCA shape: {shape}, texture: {texture_label} ({scheme_label}-subdivide, {steps} steps)\n"
            f"# Resolutions: high_res_subdivide{res_tag}_{steps}, lighting: {lighting_dir}\n"
            f"{line}\n"
        )
        write_text(SOURCES_DIR / f"tosca_{shape}_{texture_label}_all.txt", content)

    # Per-animal aggregates
    for animal, paths in sorted(by_animal.items()):
        lines = "\n".join(paths)
        content = (
            f"# Gaussian output paths for TOSCA {animal} - {texture_label}_texture, {scheme_label}-subdivide, {lighting_dir}\n"
            f"# {len(paths)} pose(s) available in high_res\n"
            f"{lines}\n"
        )
        write_text(SOURCES_DIR / f"tosca_{animal}_{texture_label}.txt", content)

    # Combined all
    lines = "\n".join(all_shapes)
    content = (
        f"# Gaussian output paths for ALL TOSCA shapes ({scheme_label}-subdivide variant)\n"
        f"# {texture_label}_texture, high_res_subdivide{res_tag}_<N> per shape, {lighting_dir}\n"
        f"# {len(all_shapes)} pose(s) across {len(by_animal)} animal(s)\n"
        f"{lines}\n"
    )
    write_text(SOURCES_DIR / f"tosca_all_{texture_label}.txt", content)


def write_subdivide_steps_map(steps_by_shape: Dict[str, int], scheme: str, omega: float) -> None:
    """Flat ``shape <ws> steps`` map consumed by render/train shell wrappers.

    The header records the scheme + ω so the wrappers can construct the
    correct on-disk resolution dir name (``high_res_subdivide_<N>`` for √3,
    ``high_res_subdivide_butterfly_<N>`` for butterfly).
    """
    lines = [
        "# Per-shape subdivision step plan for TOSCA.",
        "# Generated by: scripts/tosca/generate_subdivide_configs.py",
        f"# scheme: {scheme}",
        f"# butterfly_omega: {omega}" if scheme == "butterfly" else "# butterfly_omega: -",
        "# Format: <shape> <steps>",
        "",
    ]
    for shape, steps in sorted(steps_by_shape.items()):
        lines.append(f"{shape} {steps}")
    write_text(SUBDIV_DIR / "subdivide_steps.txt", "\n".join(lines) + "\n")


# ---------------------------------------------------------------------------
#  Dataset YAML writers (mirror of DataSets/configs/tosca/*.yaml)
# ---------------------------------------------------------------------------

_PER_SHAPE_TEMPLATE = """# Auto-generated subdivide config for TOSCA shape: {shape}, texture: {texture_label}
# {scheme_label} subdivision steps: {steps} (target vertex count: {target})
#
# Generated by: scripts/tosca/generate_subdivide_configs.py
#
# Usage:
#   python DataSets/create_gaussian_training_patches.py \\
#       --config DataSets/configs/tosca/subdivide/tosca_{shape}_{texture_label}.yaml

dataset_class: GaussianPatchDataset

gaussian_output: "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_{shape}_{texture_label}_all.txt"
geodesic_data: null
output_dir: "TrainData/datasets/gaussian_patches/tosca_{shape}_{texture_label}_subdivide"
tosca_data_root: "TrainData/TOSCA/processed"
shape: "{shape}"
iteration: null

num_iterations: 1000
num_sources: 4
num_train_points: 50
seed: 42

use_mahalanobis: false
n_neighbors: 6
adaptive_target_ring: 3
adaptive_target_neighbors: 192
adaptive_k_boost: 16
adaptive_max_mean_cut: 0.00
adaptive_max_steps: 10
disable_outlier_filtering: true
normalize_per_patch: false

rings: [2, 3]

ring_size_mapping:
  euclidean:
    2: 64
    3: 192
    4: 512
  mahalanobis:
    2: 90
    3: 250
    4: 600

attributes:
  - xyz

nn_mean: 1
use_r1_min_val: true
mask_constant: -10.0

dataset:
  name: "TOSCA {shape} ({texture_label} texture, {scheme_label}-subdivide {steps} steps)"
  type: "TOSCA"
  description: "Training patches for TOSCA shape '{shape}' with {texture_label} texture, GT mesh subdivided {steps} times via {scheme_label} to ≈{target} verts and downsampled back to colmap-res."
"""

_PER_ANIMAL_TEMPLATE = """# TOSCA {animal} - {texture_label}_texture, {scheme_label}-subdivide, {lighting_dir}
#
# {n_poses} pose(s) of {animal} mesh
#
# Usage:
#   python DataSets/create_gaussian_training_patches.py \\
#       --config DataSets/configs/tosca/subdivide/tosca_{animal}_{texture_label}.yaml

dataset_class: GaussianPatchDataset

gaussian_output: "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_{animal}_{texture_label}.txt"
geodesic_data: null
output_dir: "TrainData/datasets/gaussian_patches/tosca_{animal}_{texture_label}_subdivide"
iteration: null

num_iterations: 1000
num_sources: 2
num_train_points: 50
seed: 42

use_mahalanobis: false
n_neighbors: 6
adaptive_target_ring: 3
adaptive_target_neighbors: 192
adaptive_k_boost: 16
adaptive_max_mean_cut: 0.00
adaptive_max_steps: 10
disable_outlier_filtering: true
normalize_per_patch: false

rings: [2, 3]

ring_size_mapping:
  euclidean:
    2: 64
    3: 192
    4: 512
  mahalanobis:
    2: 90
    3: 250
    4: 600

attributes:
  - xyz

nn_mean: 1
use_r1_min_val: true
mask_constant: -10.0

dataset:
  name: "TOSCA {animal} ({n_poses} poses, {texture_label} {scheme_label}-subdivide)"
  type: "TOSCA"
  description: "Training examples from TOSCA {animal} mesh, {texture_label}_texture, {scheme_label}-subdivide variant"
"""

_COMBINED_TEMPLATE_HEAD = """# Auto-generated combined config for ALL TOSCA shapes ({scheme_label}-subdivide variant)
# Generated by: scripts/tosca/generate_subdivide_configs.py
#
# Usage:
#   from DataSets.gaussian_dataset import CombinedGaussianPatchDataset
#   dataset = CombinedGaussianPatchDataset(
#       config='DataSets/configs/tosca/subdivide/combined_tosca_all.yaml',
#       attributes=['xyz'], ring=2
#   )

dataset_class: CombinedGaussianPatchDataset

output_dir: "TrainData/datasets/gaussian_patches/tosca_combined_all_{texture_label}_subdivide"

data_sources:
"""

_COMBINED_OUTPUT_DIR_TEMPLATE = (
    'output_dir: "TrainData/datasets/gaussian_patches/tosca_combined_all_{texture_label}_subdivide"\n'
)

_COMBINED_TEMPLATE_TAIL = """
# Data generation parameters (shared across all sources)
num_iterations: 1000
num_sources: 4
num_train_points: 50
seed: 42

use_mahalanobis: false
n_neighbors: 6
adaptive_target_ring: 3
adaptive_target_neighbors: 192
adaptive_k_boost: 16
adaptive_max_mean_cut: 0.00
adaptive_max_steps: 10
disable_outlier_filtering: true
normalize_per_patch: false

rings: [2, 3]

ring_size_mapping:
  euclidean:
    2: 64
    3: 192
    4: 512

attributes:
  - xyz

nn_mean: 1
use_r1_min_val: true
mask_constant: -10.0
"""


def write_dataset_configs(
    steps_by_shape: Dict[str, int],
    target,
    scheme: str,
    omega: float,
    texture_label: str = "blue",
    lighting_dir: str = "decoupled_appearance",
) -> None:
    by_animal: Dict[str, List[str]] = defaultdict(list)
    scheme_label = (
        f"butterfly ω={omega:g}" if scheme == "butterfly" else "√3"
    )

    # Per-shape configs
    for shape, steps in steps_by_shape.items():
        write_text(
            SUBDIV_DIR / f"tosca_{shape}_{texture_label}.yaml",
            _PER_SHAPE_TEMPLATE.format(
                shape=shape, steps=steps, target=target,
                scheme_label=scheme_label, texture_label=texture_label,
            ),
        )
        by_animal[shape_to_animal(shape)].append(shape)

    # Per-animal configs
    for animal, shapes in sorted(by_animal.items()):
        write_text(
            SUBDIV_DIR / f"tosca_{animal}_{texture_label}.yaml",
            _PER_ANIMAL_TEMPLATE.format(
                animal=animal, n_poses=len(shapes), scheme_label=scheme_label,
                texture_label=texture_label, lighting_dir=lighting_dir,
            ),
        )

    # Combined config
    sources_yaml = []
    for animal in sorted(by_animal):
        sources_yaml.append(
            f'  - name: "tosca_{animal}"\n'
            f'    gaussian_output: null\n'
            f'    geodesic_data: null\n'
            f'    output_dir: "TrainData/datasets/gaussian_patches/tosca_{animal}_{texture_label}_subdivide"\n'
            f'    weight: 1.0\n'
            f'    iteration: null\n'
        )
    combined = (
        _COMBINED_TEMPLATE_HEAD.format(scheme_label=scheme_label, texture_label=texture_label)
        + "\n".join(sources_yaml)
        + _COMBINED_TEMPLATE_TAIL
    )
    write_text(SUBDIV_DIR / f"combined_tosca_all_{texture_label}.yaml", combined)


# ---------------------------------------------------------------------------
#  Main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--scheme", choices=("butterfly", "sqrt3"), default="butterfly",
        help="Subdivision scheme. Default: butterfly (MBASS, Jeong et al. 2024).",
    )
    ap.add_argument(
        "--butterfly_omega", type=float, default=0.4,
        help="Butterfly tension parameter ω (default: 0.4 = smallest C² value "
             "per Theorem 4.1 of Jeong et al. 2024). Ignored when --scheme sqrt3.",
    )
    ap.add_argument(
        "--target_vertex_count", type=int, default=1_000_000,
        help="Target vertex count for the subdivided GT mesh (default: 1000000). "
             "With butterfly's per-step 4× growth this lands every shape at "
             "V ∈ [1M, 4M] ≈ 2M (√3 factor 3 → V ∈ [1M, 3M]). "
             "Each shape uses just enough steps to exceed this value. "
             "Mutually exclusive with --num_subdivide_steps.",
    )
    ap.add_argument(
        "--num_subdivide_steps", type=int, default=0,
        help="If > 0, apply this exact number of subdivision steps to every "
             "shape (uniform, ignores --target_vertex_count).",
    )
    ap.add_argument(
        "--texture_label", type=str, default="blue",
        help="Texture label used in output paths and filenames "
             "(e.g. 'blue', 'ncc_3d'). Output dirs become "
             "<label>_texture/... and YAMLs become tosca_<shape>_<label>.yaml.",
    )
    ap.add_argument(
        "--lighting_dir", type=str, default="decoupled_appearance",
        help="Lighting subdirectory under each render output "
             "(e.g. 'decoupled_appearance' for blue, 'light_0' for ncc_3d).",
    )
    args = ap.parse_args()

    print(f"Scheme: {args.scheme}" + (f"  ω={args.butterfly_omega}" if args.scheme == "butterfly" else ""))
    factor = 4 if args.scheme == "butterfly" else 3
    print(f"Per-step vertex growth factor: ×{factor}")

    print(f"Scanning {DATA_ROOT} for high_res TOSCA meshes…")
    shapes = collect_high_res_shapes()
    if not shapes:
        print("No high_res shapes found.")
        sys.exit(1)

    steps_by_shape: Dict[str, int] = {}
    if args.num_subdivide_steps > 0:
        n = int(args.num_subdivide_steps)
        print(f"\nUniform subdivision plan ({n} {args.scheme} steps for every shape):")
        for shape, nv in shapes:
            steps_by_shape[shape] = n
            print(f"  {shape:12s} V={nv:6d}  steps={n}  → ≈{nv * factor ** n:,}")
        target_label = f"steps={n}"
    else:
        print(f"\nPer-shape subdivision plan (target ≥{args.target_vertex_count:,} verts):")
        for shape, nv in shapes:
            steps = compute_subdivision_steps(nv, args.target_vertex_count, scheme=args.scheme)
            steps_by_shape[shape] = steps
            print(f"  {shape:12s} V={nv:6d}  steps={steps}  → ≈{nv * factor ** steps:,}")
        target_label = args.target_vertex_count

    print(f"\nWriting subdivide_steps.txt under {SUBDIV_DIR.relative_to(PROJECT_ROOT)}/ …")
    write_subdivide_steps_map(steps_by_shape, args.scheme, args.butterfly_omega)

    print(f"\nWriting gaussian sources under {SOURCES_DIR.relative_to(PROJECT_ROOT)}/ …")
    write_gaussian_sources(
        steps_by_shape, args.scheme, args.butterfly_omega,
        texture_label=args.texture_label, lighting_dir=args.lighting_dir,
    )

    print(f"\nWriting dataset configs under {SUBDIV_DIR.relative_to(PROJECT_ROOT)}/ …")
    write_dataset_configs(
        steps_by_shape, target_label, args.scheme, args.butterfly_omega,
        texture_label=args.texture_label, lighting_dir=args.lighting_dir,
    )

    print(f"\nDone. {len(shapes)} shape(s) processed.")


if __name__ == "__main__":
    main()

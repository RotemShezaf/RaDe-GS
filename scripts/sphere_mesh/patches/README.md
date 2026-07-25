# sphere_mesh/patches — `sphere_mm_80` training-patch generation (2026-07-17)

Turns the sphere GEOMETRY (`TrainData/Sphere/mesh_multilevel/`, 80 noisy unit spheres ×
10 pyacvd levels, analytic great-circle geodesic GT, 128 sources/level; see the sphere
mesh-vertex track in the root CLAUDE.md) into the mesh-vertex training-patch dataset
`sphere_mm_80`, mirroring the active TOSCA `mesh_multilevel_clrf_v2_mmp(_r1min)` pipeline.

Plan/report: [plans/plan_sphere_patches_2026-07-17.md](../../../plans/plan_sphere_patches_2026-07-17.md).

## What this dataset is

Same `input_type: mesh` + `use_geodesic_neighbors` pipeline as the TOSCA mesh track:
- neighbours by **mesh topology** (ring-1 = 1-ring, ring-k = k-hop BFS),
- per-neighbour **geodesic-from-center** by **EXACT MMP** (`geodesic_method: mmp`) →
  drives sort/cull + the `geodesic_center` PE (zeroed as a model feature),
- `normalize_from_center: true`, `use_r1_min_val: true` (dropout protects the geo-min
  anchor; r1_min is NOT a model input),
- **saved cap = exact ring maxima 38/71/108 ⇒ 0 culling at generation**; the **model cap
  {2:16, 3:34, 4:58}** (~p99.9 of the measured VALID-neighbour distribution) is applied at
  LOAD time, AFTER dropout, BEFORE normalization (`cap_drop_policy: farthest`).

Row layout (per ring): `saved_cap × 5 + 6` — per-neighbour ENTRY = xyz(3)+geo_center(1)+
source_geo(1); trailing = p_features(4) + r1_min(1) + target(1). Widths 196/361/546.
~**8.0 M** examples/ring (80 × 10 × 500 × 20), **float32** on disk (~35 GB total).

Configs: `DataSets/configs/sphere/mesh_multilevel/{_base_geo.yaml,
combined_sphere_mm_80.yaml}` (the combined is GENERATED from the base by
`make_combined_config.py` — edit the base, never the combined). Models:
`models/configs/sphere/mesh_multilevel/combined_sphere_mm_80_geo_ring{3,4}.yaml`.

## Scripts

| Script | Purpose |
|---|---|
| `make_combined_config.py` | Regenerate `combined_sphere_mm_80.yaml` from `_base_geo.yaml` (single source of truth) |
| `_valid_count_topo.py` | PRE-generation VALID-neighbour-count distribution (topology rings + 128-source dvert) → sizes the model cap |
| `_sliver_mmp_test.py` | Task-3 smoke test: is localized MMP OK on the worst-sliver levels (no hang, finite, ≈fmm)? |
| `generate_patches_perlevel.sh` | One srun per (shape,level) — 800 jobs, maximally parallel + resumable, then `combine_to_all.py` |
| `combine_to_all.py` | vstack all `_parts/<shape>/<level>/` → ONE `all/gaussian_examples_ring{r}_*.npy` per ring, cast f64→**f32** |
| `validate_dataset.py` | Task-9 validator: on-disk width==saved (0-culling proof), loader==model cap, NaN/Inf, counts, geo-cap monotonic |

## Run

```bash
# 0. (only if _base_geo.yaml changed) regenerate the combined config
python scripts/sphere_mesh/patches/make_combined_config.py

# 1. (optional) re-measure the valid-neighbour distribution for the model cap
python scripts/sphere_mesh/patches/_valid_count_topo.py --out /tmp/vc.json

# 2. generate (per-level srun on free mounted nodes; MMP dominates the fine levels).
#    gipdeep1 is NOT repo-mounted; gipdeep7 IS. Tune --node_slots to `free_cpu/8`.
bash scripts/sphere_mesh/patches/generate_patches_perlevel.sh \
  --skip_existing --delete_parts \
  --node_slots "gipdeep7:10 gipdeep9:6 gipdeep12:6 gipdeep10:4"
# logs: _sphere_patches_logs/  markers: _PERLEVEL_DONE / _COMBINE_DONE
#   -> TrainData/datasets/gaussian_patches/sphere_mm_80/all/gaussian_examples_ring{2,3,4}_n*.npy

# 3. validate
python scripts/sphere_mesh/patches/validate_dataset.py \
  --combined DataSets/configs/sphere/mesh_multilevel/combined_sphere_mm_80.yaml \
  --out /tmp/sphere_validate.json

# 4. train (scripts under scripts/sphere_mesh/train/ ; NOT auto-launched)
bash scripts/sphere_mesh/train/train_geo_ring4_tmux.sh --node gipdeep9
```

## Gotchas
- The loader reads exactly ONE `gaussian_examples_ring{r}_*.npy` per ring from the source
  dir, so ALL 80 shapes MUST be merged into a single `all/` file per ring (that is what
  `combine_to_all.py` does). Never leave per-shape files in `all/`.
- `/tmp` is node-local; write srun outputs under `/home` (NFS-shared) — the sliver test
  learned this the hard way.
- MMP is the runtime bottleneck at the 435k/217k levels (~50s ring4/level); the light
  levels finish in seconds. `--skip_existing` keys on the per-level ring `.npy`, so the
  run resumes cleanly.

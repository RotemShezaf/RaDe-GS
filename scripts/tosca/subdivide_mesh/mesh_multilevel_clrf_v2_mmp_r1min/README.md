# mesh_multilevel_clrf_v2_mmp_r1min — `tosca_mm_clrf_v2_84_mmp_r1min` (2026-07-16)

**Sibling of `tosca_mm_clrf_v2_84_mmp` with ONE data change: `use_r1_min_val: true`.**
The appended `r1_min_val` column lets `SparseContextDropout` protect the closest-visited
(geo-min) neighbour so it is never dropped — matching FM inference (where nearest
neighbours are always visited first). Everything else is identical (v2 geometry, 84
shapes, 9 levels, EXACT mmp `geodesic_center` PE, caps 59/119/200 saved → 16/32/64 model,
`geo_center_mode: drop`). The current dataset is left untouched.

**r1_min is used for the DROPOUT ONLY — never a model input feature.** The loader
extracts it as a separate scalar and passes it to the dropout; `feature_size` subtracts it,
and the model item stays `(cap, 5)`. Toggling `use_r1_min` (model config) only changes
whether the dropout *uses* it; the model input is identical either way (verified).

| vs `tosca_mm_clrf_v2_84_mmp` | change |
|---|---|
| `use_r1_min_val` | false → **true** (adds the r1_min_val column; on-disk width +1, e.g. ring4 1005 → 1006) |
| model `use_r1_min` | false → **true** (dropout protects the geo-min anchor) |
| dropout | `p:0.3, ratio:0.9` → **`p:0.5, ratio:1.0`** (`p_dropout:1`, `min_valid:1`) |
| everything else | identical (geometry, shapes, levels, caps, mmp, geo_center_mode drop) |

## Why the MMP cost is unchanged

r1_min is derived from the ring-1 geodesic-from-SOURCE (already in `gt_geodesic`); the
expensive geodesic-from-center MMP solve is byte-identical to the current dataset. The
speedup here comes only from the **per-(shape,level) fan-out** (below), not from r1_min.

## 1. Configs (already generated)
- dataset: `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/`
  (`_base_geo.yaml` with `use_r1_min_val: true`, `combined_tosca_mm_clrf_v2_84_mmp_r1min.yaml`,
  copied `gaussian_sources/` — identical 84-shape/9-level scope).
- model: `models/configs/subdivide_mesh/v2_mmp_r1min/combined_tosca_mm_clrf_v2_84_mmp_r1min_geo_ring4.yaml`
  (`use_r1_min: true`, `geo_center_mode: drop`, ring4, cap 64, dropout p0.5/1.0).

## 2. Generate — per-(shape,level) fan-out (MAX parallel)
One srun per (shape, LEVEL) = 84×9 = **756 small jobs**, each computing ONE level's MMP
geodesic with `--geodesic_n_threads` threads. All levels run in parallel GLOBALLY, packing
into every free CPU. **Byte-equivalent** to per-shape gen (Stage-1 `normalization_factor`
is per-level). After the jobs: combine per shape → reuse `merge_per_shape.py` → per-animal,
each POST step gated on the previous succeeding.
```bash
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/generate_patches_perlevel.sh \
  --geo_threads 8 --skip_existing --delete_staging \
  --node_slots "gipdeep6:3 gipdeep12:6 gipdeep9:5 gipdeep10:3"   # slots = usable_free_cpu / geo_threads
```
- `--node_slots "node:N ..."`: N concurrent 8-CPU jobs per node (reserve CPUs by lowering N).
- `--delete_staging`: remove `_parts` + `_per_shape` after a **validated** merge.
- **Gotcha (fixed here):** the generated worker script must NOT `set -u` before
  `conda activate` — conda's init hits unbound vars under `set -u` and aborts before any
  srun (silently → combine/merge on empty). Keep `set -o pipefail` only.

## 3. Validate
```bash
python scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/validate_dataset.py \
  --root TrainData/datasets/gaussian_patches/tosca_mm_clrf_v2_84_mmp_r1min \
  --combined DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/combined_tosca_mm_clrf_v2_84_mmp_r1min.yaml \
  --out _mesh_patches_clrf_v2_r1min_logs/dataset_validation.json
```
Checks: on-disk width == `saved*5 + 6` (r1_min present), loader routes r1_min to the dropout
(non-None) while the model item stays `(cap,5)`, NaN/Inf, per-animal counts.

## 4. Train
```bash
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/train_geo_ring4_tmux.sh --node <N> --cpus 16
```
Checkpoints: `checkpoints/subdivide_mesh/tosca_mm_clrf_v2_84_mmp_r1min_geo_ring4`.

## Scripts
| file | purpose |
|---|---|
| `generate_patches_perlevel.sh` | per-(shape,level) fan-out → combine → merge (gated), resumable |
| `combine_levels.py` | vstack `_parts/<shape>/<level>/` → `_per_shape/<shape>/` (constant width) |
| `validate_dataset.py` | Task-4 + r1_min width/plumbing checks |
| `train_geo_ring4{,_tmux}.sh` | train the r1min geo_ring4 model |

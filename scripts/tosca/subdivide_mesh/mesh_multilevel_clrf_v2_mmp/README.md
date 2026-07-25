# mesh_multilevel_clrf_v2_mmp — `tosca_mm_clrf_v2_84_mmp` dataset + geo_ring4 model (2026-07-15)

Successor to `mesh_multilevel_clrf_tight`. Same mesh-vertex track (xyz + `geodesic_center`
PE, `normalize_from_center`, no per-animal weights), rebuilt on the **v2** geometry with
three substantive changes. Plan + measured evidence:
[plans/plan_clrf_v2_84_mmp_dataset_2026-07-15.md](../../../../plans/plan_clrf_v2_84_mmp_dataset_2026-07-15.md).

| | `tosca_mm_clrf_81_tight` (old) | `tosca_mm_clrf_v2_84_mmp` (this) |
|---|---|---|
| mesh root | `..._cascade_ladder_rf` (v1) | `..._cascade_ladder_rf_v2` |
| shapes | 81 (no shark) | **84** (v2 minus shark0 + horse5/michael5; validation-gated) |
| levels/shape | 7 (`level_1..7`) | **9** (+ the two coarsest EXCLUDED: `v870400`, `v435200`) |
| geodesic-from-center | `fmm` (approximate) | **`mmp` (EXACT)** |
| neighbour cap | **culled to {2:22,3:60,4:80} at GENERATION** | **saved at the absolute max {2:59,3:119,4:200}**, model geo-caps to **{2:24,3:48,4:83}** at load |

## Why this exists — the measured bias

Exact ring-size stats over **all 149,416,400 vertices** of the 86-shape / 9-level scope
(`scripts/tosca/subdivide_mesh/_ring_size_{exact,aggregate}_v2.py`; sparse k-hop
reachability, verified identical to per-vertex BFS):

| ring | MAX | p99.9 | p99 | p95 | p50 | **old cap** | **% patches the OLD cap truncated** |
|------|-----|-------|-----|-----|-----|-------------|--------------------------------------|
| 2 | **59** | 28 | 25 | 23 | 19 | 22 | **9.3 %** |
| 3 | **119** | 58 | 52 | 47 | 39 | 60 | 0.2 % |
| 4 | **200** | 100 | 88 | 81 | 67 | 80 | **7.7 %** |

The old caps silently discarded the farthest neighbours of ~8–9 % of ring-2/ring-4 patches
**at generation time** — irreversibly. Now generation saves the absolute max (culls
nothing) and the tight cap is a **load-time, model-side** choice applied
**after dropout, before normalization**, keeping the CLOSEST by geodesic-from-center
(`cap_drop_policy: farthest`) so ring-1 + the geo-min anchor always survive. At the chosen
model caps only 1.7 % / 3.1 % / ~2.8 % of patches are touched (≥99.74 % of neighbours kept).

**Do not lower `patch_max_neighbors` from a sampled estimate:** a 9-shape sample said
38/81/146 — the true maxima are 59/119/200 (a sampled cap would re-introduce culling).
With shark0 included the ring-4 max jumps to 228 (`shark0/level_2`).

## Layout notes

- The two excluded levels exist in **87/87** shapes, but their `ex` **index varies**
  (14 shapes have 2 excluded levels, 39 have 3, 34 have 4) while the vertex **count** is
  universal ⇒ selectors list the **fully-resolved** dir (e.g. `cat0/level_ex3_v435200`).
  `make_selectors.py` handles this; never hand-write a bare `level_ex3` token.
- The excluded levels do NOT raise the ring max (they are finer *and smoother*: ring-4 max
  151/145 vs `level_2`'s 200).

## 1. Selectors (encodes the validation gate)
```bash
python scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/make_selectors.py \
  --out_dir DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/gaussian_sources \
  --exclude shark0 --gate_dir _v2_validation
```
Then the combined config:
```bash
python scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/make_combined_config.py \
  --base DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/_base_geo.yaml \
  --sel_dir DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/gaussian_sources \
  --out DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/combined_tosca_mm_clrf_v2_84_mmp.yaml \
  --out_root TrainData/datasets/gaussian_patches/tosca_mm_clrf_v2_84_mmp
```

## 2. Generate patches (CPU, parallel per-shape + per-animal merge)
```bash
tmux new-session -d -s v2mmppatch \
  "bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/generate_patches_parallel.sh \
     --skip_existing --delete_per_shape --nodes 'gipdeep6 gipdeep9 gipdeep10 gipdeep12'; sleep infinity"
```
`--skip_existing` keys on the per-shape ring `.npy` files, so it resumes cleanly.
**MMP is the dominant cost** at the fine levels — expect this to be slower than the old
FMM runs. ~120 GB total (the saved absolute-max width + 2 extra levels).

## 3. Train (GPU, detached tmux)
```bash
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/train_geo_ring4_tmux.sh --node <N>
```
Checkpoints: `checkpoints/subdivide_mesh/tosca_mm_clrf_v2_84_mmp_geo_ring4`.
Seq-len = 1 (CLS) + **83** (was 1 + 80). `point_attributes: []` ⇒ CLS PE = 0.

## Known issue (deferred by the user, 2026-07-15)
`_denormalize_results` (`DataSets/gaussian_dataset.py`) has an xyz-offset bug: its local
dim map omits `xyz:3`, so `geodesic_center`'s offset resolves to the y-column ⇒ inference
denorm double-scales y and never scales `geodesic_center`. It does **not** affect patch
generation, training data, or the geo-cap (which uses its own correct offsets), but it
**does** corrupt reconstructed neighbour xyz at eval/FM time. See
`plans/report_pipeline_bias_fixes_2026-07-14.md`.

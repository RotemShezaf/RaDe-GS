# Plan: TOSCA Mesh-Track 90-Shape Dataset + Geodesic + Skills

---

## Metadata

| field | value |
|-------|-------|
| author | Claude (agent session) |
| created | 2026-06-07 |
| status | DRAFT — awaiting approval (launch in stages) |
| builds on | `plan_tosca_mesh_multilevel_transformer_2026-06-06.md` (mesh track, validated on cat0) |
| env | conda `geo_splat`; SLURM `srun` round-robin across gipdeep nodes |

---

## TL;DR

Stand up a ~**90-shape** TOSCA **mesh-vertex** dataset (xyz-only) on top of the
validated mesh track: balanced across the 12 animal categories, using the 17
high-res shapes plus low-res-only shapes (subdivided further to ~2M) to fill the
gap. Generate multi-level meshes (parallel) → validate → compute geodesic GT
with **64 FPS sources, 32 "current"** (FPS-subset, resumable) → generate mesh
patches → train. Then ask 30 detailed questions and create two skills
(`create_new_dataset`, `launch_geodesic`). **Heavy compute is gated**: launch in
stages with confirmation before the geodesic stage.

---

## Decisions (from Q&A)

| Topic | Decision |
|-------|----------|
| Shape pool | 17 high-res + low-res-only shapes to fill toward ~90; low-res subdivided further to ~2M |
| Category split | Balanced as much as possible (cap by availability for small cats) |
| Mesh levels | Same as cat0: L0 ~2M (cap 3.3M); L1-6 = 160k/80k/40k/20k/10k/5k |
| Dataset config | Mesh track: `input_type: mesh`, `attributes: [xyz]`; reuse SDF config's structure |
| Train levels | All levels 1-6 combined |
| Geodesic | `--num_sources 64 --current_sources 32`: FPS 64 on lowest level; 32 = FPS-subset of the 64; compute the 32 now, resumable for the rest |
| Scripts | `scripts/tosca/subdivide_mesh/dataset_90/` |
| Launch | Plan first; stage A/B (code+configs) → C (mesh, parallel) → validate → **confirm** → D (geodesic) → E (patches) |
| Holes | Validation now checks holes match the original (boundary preserved across levels) — done |

---

## Balanced 90-shape selection

Pool (high+low per category): cat 2+7, centaur 3+3, david 1+14, dog 1+10,
gorilla 2+19, horse 2+15, lioness 0+15, michael 3+17, seahorse 0+6, shark 0+1,
victoria 2+22, wolf 1+2  (= 17 high + 131 low = 148 usable).

Largest-remainder balancing to 90 (cap = availability; high-res included first):

| category | take | (high+low) |
|----------|-----:|-----------|
| cat | 9 | 2+7 (all) |
| centaur | 6 | 3+3 (all) |
| david | 10 | 1+9 |
| dog | 9 | 1+8 |
| gorilla | 10 | 2+8 |
| horse | 9 | 2+7 |
| lioness | 9 | 0+9 |
| michael | 9 | 3+6 |
| seahorse | 6 | 0+6 (all) |
| shark | 1 | 0+1 (all) |
| victoria | 9 | 2+7 |
| wolf | 3 | 1+2 (all) |
| **total** | **90** | **17 high + 73 low** |

Implemented as a deterministic `select_balanced_shapes(pool, total=90)` (in the
prep script) so it is reproducible and re-runnable; the exact list is written to
`gaussian_sources/tosca_mesh90_shapes.txt` + per-category txts.

---

## Stage A — Incremental-source geodesic (`--num_sources`/`--current_sources`)

Match the existing `compute_gaussian_geodesic_distances_tosca.py` param
semantics for the mesh track.

- `mesh_geodesic_lib.select_sources(levels, num_sources, current_sources, seed)`:
  FPS `num_sources` (64) on the lowest-res level → 64 candidate L0 indices; then
  FPS `current_sources` (32) **from those 64** (nested subset) → the batch to
  compute now. Returns both sets.
- `compute_and_save`: compute VTP for the **current 32**; store `dvert (32, V)`
  + `source_level0_indices` (the 32) + `all_source_level0_indices` (the 64) +
  `current_source_mask`. Resumable: a later run computes the remaining 32 and
  merges into `dvert (64, V)`.
- CLI `compute_mesh_geodesic.py`: add `--num_sources 64 --current_sources 32`
  (+ `--resume`/merge). Update tests (`test_mesh_geodesic.py`) for FPS-subset
  selection + merge.

## Stage B — Configs + scripts (no heavy compute)

- `select_balanced_shapes` prep script → `tosca_mesh90_shapes.txt` (90 shapes) +
  12 per-category txts + `tosca_mesh90.txt` (90×6 `<shape>/level_<N>` entries).
- **Dataset config** `DataSets/configs/tosca/subdivide_mesh/dataset_90/combined_tosca_mesh90.yaml`
  — `CombinedGaussianPatchDataset`, `input_type: mesh`, `attributes: [xyz]`, 12
  `data_sources` (one per category, each a per-category mesh txt + patches dir),
  mirroring `combined_tosca_all_ncc_3d_sdf.yaml`'s structure.
- **Model config** `models/configs/subdivide_mesh/combined_tosca_mesh90_ring3.yaml`.
- **Scripts** `scripts/tosca/subdivide_mesh/dataset_90/`: `prepare_dataset.sh`
  (selection + txts + configs), `build_meshes_all.sh`, `compute_geodesic_all.sh`,
  `generate_patches.sh`, `train.sh`, `README.md`.

## Stage C — Mesh generation (parallel) + validate

- Round-robin `srun` `create_mesh_levels.py --shape <s> --validate` across free
  nodes for all 90 shapes (auto node pick via `snode`). Low-res shapes subdivide
  up (butterfly default, √3 auto) to ~2M.
- Auto-aggregate `manifest.json` + `mesh_validation.json`; produce a summary
  table (nesting/sliver/components/holes per shape). **Stop & report** any shape
  that fails nesting / holes-match / components.

## Stage D — Geodesic (GATED, parallel)

- After mesh validation passes + your go-ahead: round-robin `srun`
  `compute_mesh_geodesic.py --shape <s> --num_sources 64 --current_sources 32
  --validate` across nodes. Per-shape `geodesic_validation.json` (self=0,
  non-neg, Euclidean LB, index-translation). VTP on ~2M is the cost driver.

## Stage E — Patches + train

- `create_tosca_training_patches.py --config combined_tosca_mesh90.yaml`
  (input_type mesh) → per-category patches; combined dataset loads all.
- Train via the model config (your call to launch).

## Stage F — 30 detailed questions (after the above).

## Stage G — Skills (skill-creator)

- **`create_new_dataset`**: given a shape list / selection rule, emits dataset
  config + model config + scripts folder (parameterizes Stage B).
- **`launch_geodesic`**: given a dataset (mesh_root + shapes/levels), launches
  the geodesic stage (num_sources/current_sources, parallel across nodes).

---

## Compute estimate (rough, gated)

- Mesh gen: ~90 × (~13 min) parallel over N nodes → a few hours wall-clock.
- Geodesic: VTP ~290 s/source on 2M → 32 sources ≈ 2.6 h/shape × 90, parallel
  over N nodes. This is the dominant cost — **confirm before launching**; can
  reduce current_sources or shapes for a first pass.

## Risks / notes

- Low-res-only tiny shapes (e.g. shark0 ~?, some davids ~2-3k) need many
  subdivide steps to ~2M — pure-Python butterfly/√3 is slow at the last steps;
  one-time per shape, parallelized. √3 auto-fallback gives better vertex control.
- Some categories (shark=1, wolf=3) cap the balance; logged.
- Open meshes (holes) are expected and fine; validation confirms holes match.

---

## Status Log
- 2026-06-07: Drafted from Q&A (rounds 1-2). Awaiting approval to start Stage A/B.

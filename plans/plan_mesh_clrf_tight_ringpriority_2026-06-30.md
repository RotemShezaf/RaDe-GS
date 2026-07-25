# Plan — tight-cap mesh dataset (regenerated, ring-priority truncation) + 3 CPU trainings

**Date:** 2026-06-30
**Owner:** rotem.shezaf
**Status:** APPROVED 2026-06-30 (with correction: training = GPU; CPU is only for the
dataset regeneration). → implementing.

## Goal
From the comprehensive visited-neighbor statistic, build **tighter-cap** mesh-vertex
datasets (smaller patches), using a **new ring-priority truncation policy**, then train
**three** INDEX-PE models **on GPU**: ring-3 (4-layer), ring-4 (4-layer), ring-3 (2-layer
"quick"). Dataset **regeneration runs on CPU** (patch generation). Existing
`tosca_mm_clrf_82` (100/156) + its two running GPU trainings stay.

Requirements gathered via 20 questions.

---

## Comprehensive statistic (done)
Tail-hunt over all 82 shapes × 7 levels × all 64 sources + 8.6M-sample distribution,
cross-checked by EXACT percentiles over the 5.74M stored patches/ring:

| ring | mean | p99 | p99.9 | p99.99 | true max |
|------|------|-----|-------|--------|----------|
| 3 | 20.1 | 36 | **46** | **60** | 109 (horse5) |
| 4 | 34.7 | 63 | **80** | 103 | 199 (horse6) |

Truncation incidence: ring3 cap60 → 509 patches (0.009%); ring3 cap46 → 5,295 (0.092%);
ring4 cap80 → 5,185 (0.090%). (geo-min always preserved on truncation.)

## Chosen caps (from the 20-Q intake)
- **ring4 = 80** (p99.9) — used by the ring-4 model.
- **ring3 = 60** (p99.99) — used by the ring-3 **4-layer** model.
- **ring3 = 46** (p99.9) — used by the ring-3 **2-layer** "quick" model.
- **ring2 = p99.9** (to be measured in Step 1; expected ~24) — carried per the
  "ring 2+3+4" choice, though no model uses it.

> ⚠️ **Consequence to confirm:** the 2-layer ring-3 model now trains on a *tighter*
> dataset (cap 46) than the 4-layer ring-3 (cap 60). This overrides the earlier
> "same ring-3 data" answer — so the 2-layer run is a *quick variant*, not a pure
> depth ablation. Tell me if you'd rather both ring-3 models share cap 60.

## Two regenerated datasets (new dirs; existing data untouched)
1. **`tosca_mm_clrf_82_tight`** — rings [2,3,4], caps `{2:~24, 3:60, 4:80}`.
   Serves the ring-4 model + ring-3 4-layer model.
2. **`tosca_mm_clrf_82_tight_r3q`** — ring [3], cap `{3:46}`.
   Serves the ring-3 2-layer model.

Both **regenerated from meshes** with the new ring-priority policy (hand-transform
can't do ring-priority: hop level isn't stored in patches, and the existing data is
already truncated at 100/156 < true max 109/199 by the OLD distance-only policy).

---

## Code change — opt-in ring-priority truncation (+ unit test)
`DataSets/utils/training_patches_helpers.py:create_train_example`, the
`len(valid_neighborhood) > max_num_nbrs` branch (~L1283):

- New `patch_config.truncate_ring_priority` (default **False** ⇒ existing behavior
  unchanged for polynomial/Gaussian tracks). Added to the `PatchConfig` dataclass +
  config plumbing (`save_metadata`/args) like other opt-in flags.
- When **True**: removal order = **outer ring first, then farthest** — keep the
  `max_num_nbrs` neighbors by `np.lexsort((euclidean, hop))` (primary hop asc,
  secondary euclidean asc); then **force-keep the geo-min neighbor** (min_input)
  exactly as today (replace the last/most-removable kept slot).
- **Hop level** computed lazily (only when the branch fires, ~0.09% of patches ⇒
  negligible cost) by a small BFS from the target over `ring1_nbrs` up to `ring`
  hops (a new helper `_bfs_hop_levels`). `create_train_example` already receives
  `ring1_nbrs`, so no signature change.
- Assumes `add_reverse_ring1_neighbors` is off (it is for the mesh configs); guard
  if injected neighbors are present (treat as hop 1).
- **Inference parity**: `geodesic_propagation/input_builder.py` calls the same
  `create_train_example`, so FM inference inherits the policy automatically. The
  tight model configs/checkpoint will carry `truncate_ring_priority` for consistency.

**Unit test** `DataSets/tests/test_mesh_patches.py`:
- Small synthetic mesh; a target whose valid set exceeds a tiny cap.
- Assert: (a) geo-min neighbor always kept; (b) with `truncate_ring_priority=True`
  inner-ring neighbors are kept and outer-ring removed first; (c) default
  (distance-only) path unchanged; (d) isolated-vertex target → None.

---

## Model configs (`models/configs/subdivide_mesh/`)
Clone the clrf index template; identical hparams (embed 128, heads 8, depth 4,
epochs 100, batch 512, lr 3e-4, index PE) except where noted:
- `combined_tosca_mm_clrf_82_tight_index_ring3.yaml` — ring 3, depth 4, dataset = tight.
- `combined_tosca_mm_clrf_82_tight_index_ring4.yaml` — ring 4, depth 4, dataset = tight.
- `combined_tosca_mm_clrf_82_tight_index_ring3_2layer.yaml` — ring 3, **encoder_depth 2**,
  dataset = tight_r3q.
Checkpoints/wandb: `tosca_mm_clrf_82_tight_index_ring3` / `_ring4` / `_ring3_2layer`.

## Scripts (`scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/`)
- `_base_tight.yaml` driving + per-shape selectors reused from clrf (same 82 shapes,
  levels 1-7) — only caps + `truncate_ring_priority: true` differ.
- `generate_patches_parallel.sh` (clone; rings/caps/out_root for the two datasets),
  `merge_per_shape.py`.
- `train_ring3.sh/_tmux`, `train_ring4.sh/_tmux`, `train_ring3_2layer.sh/_tmux` —
  **GPU** (1 GPU each, like the existing clrf trainings), split across open GPU nodes
  (avoid gipdeep11/13 occupied by the running jobs). **Patch regeneration is CPU.**

---

## Execution steps
0. (done) Comprehensive statistic.
1. Measure ring-2 stored percentile → finalize ring2 cap.
2. Code: `truncate_ring_priority` + `_bfs_hop_levels` + config plumbing.
3. Unit test `DataSets/tests/test_mesh_patches.py` → run, must pass.
4. Dataset configs (tight + tight_r3q) + scripts.
5. Smoke (1 shape) for each dataset → verify ring-priority on a saturated patch +
   widths/NaN.
6. Regenerate full 82 (both datasets) via parallel per-shape srun (CPU) → merge.
7. Validate (counts/widths/NaN/cap-sat; confirm geo-min + inner-ring kept).
8. **STOP, report, await go-ahead** (per intake).
9. Launch 3 CPU trainings (split across open nodes), wandb on, from scratch.
10. Wrap-up: update CLAUDE.md/README + final report.

## Risks / watch-items
- **Two ring-3 caps** ⇒ 4-layer vs 2-layer differ in data too (flagged above).
- Ring-priority hop-BFS assumes no reverse-ring1 injection (true for mesh configs).
- Regeneration cost ~1 h CPU total (two passes); disk +~40 GB (38 T free).

## Rollback
All new files in new dirs (`mesh_multilevel_clrf_tight*` configs/scripts,
`tosca_mm_clrf_82_tight*` patches, `*_tight_*` checkpoints). The code change is a
**default-off** opt-in flag ⇒ all existing tracks unchanged.

---

## Progress log
_(to be filled during execution)_

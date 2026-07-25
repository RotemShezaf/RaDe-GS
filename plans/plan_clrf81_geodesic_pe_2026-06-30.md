# Plan — clrf-81 geodesic-neighbor datasets + 4 GPU trainings (geo-PE + none ablation)

**Date:** 2026-06-30
**Owner:** rotem.shezaf
**Status:** AWAITING APPROVAL → (then implement)
**Branch:** feat/geodesic-neighbors

## Goal
Recreate the tight mesh datasets with **geodesic-from-center sorting/culling +
`geodesic_center` positional encoding** (PE-only, not a learned feature), on **81
shapes (shark dropped)**, **no per-animal weights** (proportional sampling),
**`normalize_from_center: true`**. Then train **4** models on GPU:
ring3-geo-4L, ring4-geo-4L, ring3-geo-2L (quick), ring4-**none** (PE ablation).

Supersedes the interrupted `tosca_mm_clrf_82_tight` (index-PE, ring-priority) build.

## Decisions (from intake Q&A)
| # | Decision |
|---|----------|
| 4 configs | r3-geo-4L (cap60), r4-geo-4L (cap80), r3-geo-2L (cap46), r4-none (cap80) |
| Scheduler | warmup 3→**10**, lr 3e-4→**2e-4**, early-stop patience 16→**20**, num_epochs 100 (T_max) |
| Data | drop **shark** (→81 shapes / 9 animals); **remove all weight keys** (proportional); `normalize_from_center: true`; `use_geodesic_neighbors: true` + `geodesic_center` PE; keep caps {2:22, 3:60, 4:80} + r3q {3:46} |
| Nodes | auto-pick 4 free-GPU nodes, prefer **highest gipdeep index** (avoid down/busy) |
| Process | plan → approve → execute → **stop is NOT requested this time**: launch the 4 trainings at the end |

## Log analysis (step 4)
- **ring3** early-stopped ep28 (best 0.0029 @ ep12); train≈val (0.0053 vs 0.0035) ⇒
  not classic overfit — a **high-LR plateau** (cosine T_max=100, LR still ~2.5e-4 at
  stop). → lower peak LR (2e-4) + more patience (20) so it anneals/settles lower.
- **ring4** still improving @ ep60 (0.0014). Long schedule is fine; warmup 10 OK.
- (The shark-overfit motivation for dropping weights/shark is addressed by the data
  change, independent of the scheduler.)

## Code change (models/GaussianPatchTransformer.py)
Make the `geodesic_center` column **zeroed unconditionally when present** (currently
only for `pos_encoding_type == geodesic_center`, lines ~492-496). This upholds the
invariant "geodesic_center is PE/sort-only, never a learned feature" for the **none**
config too (ring4-none on the same geodesic data ⇒ clean PE ablation). `geo_center_vals`
still peeled for the PE when `pos_encoding_type == geodesic_center`. + smoke assertion.

## Datasets (regenerate; CPU; NEW dir names, _81 = no shark)
Config dir `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/`:
- `_base_geo.yaml` — rings [2,3,4], caps {22,60,80}, `use_geodesic_neighbors: true`,
  `geodesic_margin: 2`, `geodesic_n_threads: 4`, `attributes: [xyz, geodesic_center]`,
  `normalize_from_center: true`, `truncate_ring_priority` OFF (geodesic cull replaces it).
- `_base_geo_r3q.yaml` — ring [3], cap {3:46}, same geo settings.
- `combined_tosca_mm_clrf_81_tight.yaml` — 9 animals (NO shark), **NO weight keys**,
  out `TrainData/datasets/gaussian_patches/tosca_mm_clrf_81_tight`, geo + norm settings.
- `combined_tosca_mm_clrf_81_tight_r3q.yaml` — ring3 cap46, out `..._81_tight_r3q`.

## Model configs (4, new)
`models/configs/subdivide_mesh/`, cloned from the clrf index template, warmup10/lr2e-4/pat20:
1. `combined_tosca_mm_clrf_81_tight_geo_ring3.yaml` — ring3, depth4, `pos_encoding_type: geodesic_center`, `sort_by: geodesic`, attrs [xyz, geodesic_center], ds=_81_tight.
2. `..._geo_ring4.yaml` — ring4, depth4, geodesic_center, ds=_81_tight.
3. `..._geo_ring3_2layer.yaml` — ring3, **depth2**, geodesic_center, ds=_81_tight_r3q.
4. `..._none_ring4.yaml` — ring4, depth4, **`pos_encoding_type: none`**, `sort_by: none`, attrs [xyz, geodesic_center] (zeroed), ds=_81_tight.
Checkpoints/wandb: `tosca_mm_clrf_81_tight_{geo_ring3,geo_ring4,geo_ring3_2layer,none_ring4}`.

## Scripts (`scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/`)
- Update `generate_patches_parallel.sh`: default base = `_base_geo.yaml`; add `--exclude shark0`;
  nodes exclude any down node (check `sinfo` at launch).
- 4 GPU train wrappers + tmux launchers (`train_{geo_ring3,geo_ring4,geo_ring3_2layer,none_ring4}{,_tmux}.sh`).

## Execution steps
0. (done) read report; cancel stuck jobs; C++ solver imports OK.
1. Code change + smoke assertion (none-PE zeroes geodesic_center).
2. Delete old `tosca_mm_clrf_82_tight*` patches + stale `_82_tight` configs/model-configs.
3. Write dataset configs (4) + model configs (4) + scripts.
4. Smoke 1 shape (both datasets): geodesic_center column finite+ascending, widths
   (ring2 5-wide/nbr…), NaN=0, timing; load all 4 model configs incl none-zeroing.
5. Regenerate full 81 (main + r3q), CPU parallel per-shape (exclude shark0, avoid dead nodes) → merge.
6. Validate (counts=81·7·10k−isolated, widths, NaN, geodesic_center stats; combined-loader for all 4).
7. Launch 4 GPU trainings on the 4 highest-index free-GPU nodes.
8. Update CLAUDE.md/README + final report.

## Risks / watch-items
- **dead gipdeep13** caused the prior hang — generation/training must skip down nodes (check `sinfo`).
- Geodesic-neighbor gen is slower than Euclidean (C++ FMM per vertex) — smoke measures per-shape time; 8h limit.
- `none` config on 5-wide geodesic data relies on the zeroing code change (validated in smoke).
- Two ring3 caps (60 vs 46) ⇒ 2 datasets (main + r3q), as before.
- `normalize_from_center` is load-time (Stage-2); set in the combined configs (train↔FM consistent).

## Rollback
New `_81` dirs/configs; the code change is guarded (zeroing only when geodesic_center present ⇒
non-geo tracks byte-identical). Old `_82` (non-tight, with shark, index PE) untouched.

## Progress log
**DONE (2026-07-01).** Code change + none-PE zeroing test (12 tests pass); deleted old
`_82_tight`; regenerated both geo datasets (81 shapes, 5.67M/ring, NaN=0, geodesic_center
finite/ascending); 4 model configs + scripts; full validation PASS; **all 4 trainings
running** (geo_ring3@gd11, geo_ring4@gd9, geo_ring3_2layer@gd6, none_ring4@gd6).
Generation needed several `--skip_existing` reruns (transient SLURM contention; 0 code
errors). See [report_clrf81_geodesic_pe_2026-06-30.md](report_clrf81_geodesic_pe_2026-06-30.md).

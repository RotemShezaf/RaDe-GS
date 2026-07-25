# mesh_multilevel_clrf_tight — tight geodesic-neighbor datasets + 4 models (2026-07-01)

Tight-cap mesh datasets with **geodesic-from-center sort/cull + `geodesic_center`
positional encoding** (`use_geodesic_neighbors: true`; the column is PE/sort-only,
zeroed at the encoder). **81 shapes** (shark dropped), **no per-animal weights**
(proportional sampling), **`normalize_from_center: true`**. Requires the C++
`distance/external/local_geodesic` solver (built for cp39).

| Dataset | rings / caps | serves |
|---------|--------------|--------|
| `tosca_mm_clrf_81_tight`     | [2,3,4] @ {2:22, 3:60, 4:80} | geo_ring3, geo_ring4, none_ring4 |
| `tosca_mm_clrf_81_tight_r3q` | [3] @ {3:46} | geo_ring3_2layer (quick) |

Patch generation is **CPU**; training is **GPU**. Reuses the
`mesh_multilevel_clrf/gaussian_sources` selectors (same 82 shapes; `--exclude shark0`).

## 1. Regenerate patches (CPU, parallel per-shape + per-animal merge)
```bash
# MAIN (rings 2 3 4) — avoid down nodes; use --skip_existing to resume after transient failures
tmux new-session -d -s clrftpatch \
  "bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/generate_patches_parallel.sh \
     --exclude shark0 --skip_existing --delete_per_shape \
     --nodes 'gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep14'; sleep infinity"

# R3Q (ring 3, cap 46)
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/generate_patches_parallel.sh \
  --base_config DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/_base_geo_r3q.yaml \
  --out_root TrainData/datasets/gaussian_patches/tosca_mm_clrf_81_tight_r3q \
  --log_dir _mesh_patches_clrf_tight_r3q_logs --rings 3 --exclude shark0 --skip_existing --delete_per_shape \
  --nodes 'gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep14'
```

## 2. Train (GPU, detached tmux) — pass a free-GPU node with --node
```bash
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/train_geo_ring3_tmux.sh        --node <N>  # d4 cap60
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/train_geo_ring4_tmux.sh        --node <N>  # d4 cap80
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/train_geo_ring3_2layer_tmux.sh --node <N>  # d2 cap46
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/train_none_ring4_tmux.sh       --node <N>  # d4 cap80, NO PE
```
Checkpoints: `checkpoints/subdivide_mesh/tosca_mm_clrf_81_tight_{geo_ring3,geo_ring4,geo_ring3_2layer,none_ring4}`.
Scheduler: warmup 10, lr 2e-4, patience 20, 100 epochs, batch 512.
Per-user GPU quota is 4 (`QOSMaxGRESPerUser`) — the 4th job queues until a slot frees.
Add `--extra "--resume"` to continue from each checkpoint's `best_model.pth`.

## 3. Evaluate FM propagation (GPU, SRUN_GPU_SPLIT)

clrf_tight twins of the `../mesh_multilevel_clrf/run_eval_propagation_mesh_*.sh` scripts,
pointed at the same cascade_ladder_rf mesh dataset (`TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/`,
82 shapes incl. shark0 — the mesh geometry didn't change, only the tight patch
caps/geodesic-neighbor culling used for training) + the `tosca_mm_clrf_81_tight`
checkpoints. `--model {geo_ring3,geo_ring3_2layer,geo_ring4,none_ring4}` selects
both the config (`combined_tosca_mm_clrf_81_tight_<model>.yaml`) **and** the ring
depth forwarded to `run_eval_propagation.py --ring` (3 for geo_ring3/geo_ring3_2layer,
4 for geo_ring4/none_ring4 — this must match the model's trained ring since
`run_eval_propagation.py` does not auto-detect it from the checkpoint). model_path
auto-resolves from the config `save_dir/best_model.pth`. Levels default to `1,2,3`.
Pass `--exclude shark0` to match the shapes the tight models were actually trained on.

| Script | What |
|--------|------|
| `run_eval_propagation_mesh_all.sh` | Worker: splits per-(shape,level) jobs across the N allocated GPUs (one job/GPU). Does NOT call srun. |
| `run_eval_propagation_mesh_tmux.sh` | Single-node srun launcher in a detached tmux session. Invoke once per node (disjoint `--shapes`) to span nodes. |

```bash
# single node, 4 GPUs, none_ring4 model, coarsest levels
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_tight/run_eval_propagation_mesh_tmux.sh \
  --model none_ring4 --node gipdeep10 --gpus 4 --levels "5,6,7" --skip_existing

# multi-node split (one srun per node, disjoint shapes): gipdeep9×1 + gipdeep7×2
... --model geo_ring4 --node gipdeep9 --gpus 1 --session ev_clrft_gr4_a --shapes "cat0,cat2,..."
... --model geo_ring4 --node gipdeep7 --gpus 2 --session ev_clrft_gr4_b --shapes "cat1,cat3,..."
```

**Quoting:** `--levels`/`--shapes`/`--exclude` must be **comma-separated** (e.g. `"5,6,7"`) —
they pass through `srun ... bash -c '...'` as single tokens; the worker converts
commas→spaces. Space-separated levels break worker arg-parsing. Results:
`geodesic_propagation/eval_propagation_debug/subdivide_mesh/
tosca_mm_clrf_81_tight_<model>/.../propagation_debug.{csv,npz,_plots.png}`; logs in
`_logs_mm_clrf_tight_<model>_prop/`.

### Node choice (2026-07-04)
**Use A40 / A6000 nodes; AVOID gipdeep6 (old 1080ti GPUs).** These trainings are
GPU-bound: on gipdeep6's 1080ti they ran ~13× slower (nr4: 0.79 it/s vs 10.4 it/s
on an A6000; ~3.4 hr vs ~15 min/epoch). **2 jobs per node is fine** — e.g. 2 on
gipdeep9 (A40) + 2 on gipdeep10 (A6000) run with no contention (throughput ≥
running alone), since these nodes have 96–104 cores and 505 GB–1 TB RAM.
Validation loads **eager** (into RAM), so there are no per-item NFS reads during
training — the earlier "slow disk" symptom was really the 1080ti GPU.
See `plans/plan_clrf81_val_eager_relaunch_2026-07-04.md`.

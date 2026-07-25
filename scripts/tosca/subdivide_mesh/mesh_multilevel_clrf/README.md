# mesh_multilevel_clrf — patches + ring-3/ring-4 training (tosca_mm_clrf_82)

Pipeline for the **cascade_ladder_rf** mesh-vertex dataset:
`TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf/` (82 shapes, levels 1-7,
xyz-only, mesh-topology rings). Two INDEX-PE models — **ring-3** and **ring-4** — that
are identical except for ring depth.

| Path | What |
|------|------|
| Dataset configs | `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf/` |
| Model config (ring3) | `models/configs/subdivide_mesh/combined_tosca_mm_clrf_82_index_ring3.yaml` |
| Model config (ring4) | `models/configs/subdivide_mesh/combined_tosca_mm_clrf_82_index_ring4.yaml` |
| Patches | `TrainData/datasets/gaussian_patches/tosca_mm_clrf_82/` |
| Checkpoints | `checkpoints/subdivide_mesh/tosca_mm_clrf_82_index_ring{3,4}/` |

Caps (auto-measured, `ring_size_mapping.euclidean`): **{2:44, 3:100, 4:156}** —
sized to the max visited-neighbor count (~+15% margin). num_sources 4,
num_iterations 500, num_train_points 20, mask_constant -10, use_r1_min_val false.

## 1. Generate patches (CPU, parallel per-shape srun + per-animal merge)

```bash
# dry-run plan
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/generate_patches_parallel.sh --dry

# one-shape smoke test
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/generate_patches_parallel.sh --shapes cat10 --no_merge

# full run in a detached tmux (rings 2,3,4 -> merge -> delete per-shape)
tmux new-session -d -s clrfpatch \
  "bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/generate_patches_parallel.sh --delete_per_shape; sleep infinity"
```

Per-shape patches land in `tosca_mm_clrf_82/_per_shape/<shape>/`; `merge_per_shape.py`
vstacks each animal's shapes into `tosca_mm_clrf_82/<animal>/gaussian_examples_ring{2,3,4}_n<N>.npy`.
Default nodes: gipdeep 9-14 (gipdeep7/1 are NOT mounted). max_parallel 14, cpus 4, time 8h.

## 2. Train (1 GPU each, detached tmux)

```bash
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/train_ring3_tmux.sh   # gipdeep9, session train_clrf_r3
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/train_ring4_tmux.sh   # gipdeep11, session train_clrf_r4
```

Both: 100 epochs, batch 512, lr 3e-4, wandb on (runs `tosca-mm-clrf-82-index-ring{3,4}`).

## 3. Evaluate FM propagation (GPU, SRUN_GPU_SPLIT)

clrf twins of the `../mesh_multilevel/run_eval_propagation_mesh_*.sh` scripts, pointed at the
cascade_ladder_rf dataset + `tosca_mm_clrf_82` checkpoints. `--ring {3,4}` selects the config
(`combined_tosca_mm_clrf_82_index_ring{3,4}.yaml`); model_path auto-resolves from the config
`save_dir/best_model.pth`. Levels default to `1,2,3`.

| Script | What |
|--------|------|
| `run_eval_propagation_mesh_all.sh` | Worker: splits per-(shape,level) jobs across the N allocated GPUs (one job/GPU). Does NOT call srun. |
| `run_eval_propagation_mesh_tmux.sh` | Single-node srun launcher in a detached tmux session. Invoke once per node (disjoint `--shapes`) to span nodes. |

```bash
# single node, 3 GPUs, ring 4, coarsest levels
bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/run_eval_propagation_mesh_tmux.sh \
  --ring 4 --node gipdeep9 --gpus 3 --levels "5,6,7" --skip_existing

# multi-node split (one srun per node, disjoint shapes): gipdeep9×1 + gipdeep7×2
... --ring 4 --node gipdeep9 --gpus 1 --session ev_clrf_r4_a --shapes "cat0,cat2,..."
... --ring 4 --node gipdeep7 --gpus 2 --session ev_clrf_r4_b --shapes "cat1,cat3,..."
```

**Quoting:** `--levels`/`--shapes` must be **comma-separated** (e.g. `"5,6,7"`) — they pass through
`srun ... bash -c '...'` as single tokens; the worker converts commas→spaces. Space-separated levels
break worker arg-parsing. Results: `geodesic_propagation/eval_propagation_debug/subdivide_mesh/
tosca_mm_clrf_82_index_ring<R>/.../propagation_debug.{csv,npz,_plots.png}`; logs in
`_logs_mm_clrf_ring<R>_prop/`.

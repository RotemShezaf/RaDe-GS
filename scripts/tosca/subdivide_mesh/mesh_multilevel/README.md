# scripts/tosca/subdivide_mesh/mesh_multilevel/ — 87-shape no-PE patch generation

Parallel generation of the **`tosca_mesh_multilevel_87`** training-patches dataset
(all 87 mesh-multilevel shapes, levels 2-6, ring 2+3, xyz-only) used by the
**no-positional-encoding** model config.

## Pipeline

```
1. generate_patches_parallel.sh   one srun per shape (round-robin nodes, bounded by
                                  --max_parallel) -> per-shape outputs in
                                  TrainData/.../tosca_mesh_multilevel_87/_per_shape/<shape>/
2. merge_per_shape.py             vstack each animal's shapes -> one file per ring in
   (auto-run by the launcher)     .../tosca_mesh_multilevel_87/<animal>/
```

Each shape job runs:
```
python DataSets/create_tosca_training_patches.py \
    --config DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/_base.yaml \
    --gaussian_output .../gaussian_sources/per_shape/<shape>.txt \
    --output_dir .../tosca_mesh_multilevel_87/_per_shape/<shape>
```

## Usage

```bash
# Plan only (no jobs)
bash generate_patches_parallel.sh --dry

# Smoke test: one shape, then validate it
bash generate_patches_parallel.sh --shapes cat0 --no_merge

# Full run (detached tmux), skip already-done shapes, then auto-merge
tmux new-session -d -s mmpatch \
  "bash scripts/tosca/subdivide_mesh/mesh_multilevel/generate_patches_parallel.sh --skip_existing; sleep infinity"
tmux attach -t mmpatch

# Merge only (if you ran with --no_merge), optionally reclaim disk
python scripts/tosca/subdivide_mesh/mesh_multilevel/merge_per_shape.py --delete_per_shape
```

## Notes
- CPU-only jobs — one `srun` per shape is correct (the GPU-split rule does not apply).
- Row width is constant per ring (patches padded to `ring_size_mapping` cap
  {2: 40, 3: 62}), so the merge is a straight per-ring `vstack`.
- 8 shapes (david3, horse8/9/12/13/16, shark0, victoria19) have only levels 2-5
  (no level_6); the selectors include whatever exists.
- Config: `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/`.
  Model config: `models/configs/subdivide_mesh/combined_tosca_mesh_multilevel_none_ring3.yaml`.

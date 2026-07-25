# scripts/tosca/subdivide_mesh/ — Multi-Level Mesh Track Orchestration

SLURM launchers for the **mesh-vertex geodesic track** (pure geometry; no
Gaussian splatting). Unlike `scripts/tosca/subdivide/`, this track has **no
`benchmark/`, `protected_remesh/`, or `render/`** stages — it operates directly
on meshes.

## Pipeline

```
1. Build meshes      create_mesh_levels_all.sh
   per shape: anisotropic CGAL remesh -> level 0 (~2M verts, <=3.3M),
   then nested vtkDecimatePro -> levels 1..6 (160k/80k/40k/20k/10k/5k).
   Each level's vertices are a strict subset of the level above.
   Output: TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>_v<count>/
           {mesh.ply, normals.npz, level_map.npz} + manifest.json + mesh_validation.json

2. Geodesic GT       compute_mesh_geodesic_all.sh   [HEAVY — VTP on ~2M verts]
   per shape: 32 FPS sources on the lowest-res level -> exact VTP on level 0 ->
   transfer to all levels by index subsetting.
   Output: gt_geodesic.npz per level + geodesic_validation.json

3+. Patches / training / propagation
   NOT separate scripts — mesh support is built into the EXISTING pipeline via
   the dataset config flag `input_type: mesh`. See:
     - DataSets/create_tosca_training_patches.py  (mesh loading + topology rings)
     - DataSets/configs/tosca/subdivide_mesh/combined_tosca_mesh.yaml
     - models/configs/subdivide_mesh/combined_tosca_mesh.yaml
```

## Usage

```bash
# Plan only (no jobs launched)
bash scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh --dry

# Build meshes for all active shapes (round-robin srun)
bash scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh

# One shape
bash scripts/tosca/subdivide_mesh/create_mesh_levels_all.sh --shape cat0

# Geodesic GT (after meshes exist) — heavy, choose nodes/time carefully
bash scripts/tosca/subdivide_mesh/compute_mesh_geodesic_all.sh --dry
bash scripts/tosca/subdivide_mesh/compute_mesh_geodesic_all.sh --shape cat0 --time 06:00:00
```

Shape list: `DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh_shapes.txt`.
Logs: `_mesh_levels_logs/` and `_mesh_geodesic_logs/`.

The underlying Python CLIs (also runnable directly, both support `--dry_run`):
- `python -m GenerateData.tosca_mesh.create_mesh_levels --shape <shape> --validate`
- `python -m GenerateData.tosca_mesh.compute_mesh_geodesic --shape <shape> --validate`

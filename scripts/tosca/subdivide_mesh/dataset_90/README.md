# tosca_mesh90 — mesh-track dataset pipeline

1. `bash build_meshes.sh` — multi-level meshes (parallel; add `--dry` to preview).
2. `bash compute_geodesic.sh` — geodesic GT (64 sources, 32/run; resumable).
3. `bash generate_patches.sh` — mesh patches.
4. `bash train.sh` — train.

Shapes: `DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh90_shapes.txt` · Dataset cfg: `DataSets/configs/tosca/subdivide_mesh/dataset_90/combined_tosca_mesh90.yaml` · Model cfg: `models/configs/subdivide_mesh/combined_tosca_mesh90_ring3.yaml`

# Dataset-creation diagram assets

Transparent, tightly cropped icons (PNG @600 dpi + SVG) of
`models/GeodesicDataset_creation.png`, drawn at the same physical
scale. Regenerate: `python models/generate_architecture_diagrams.py assets`
(run from the repo root).

Sources: sphere = `TrainData/Sphere/mesh_multilevel_iso_log/sphere0`;
cat = `TrainData/TOSCA/matlab/low_res/cat0` (raw) and
`TrainData/TOSCA/mesh_multilevel/cat0/level_6_v3465`, quadric-decimated
to the face count in the name (`f<N>`) so edges stay legible.

- `sphere_isotropic_vertices_v110`
- `sphere_level_16_v14`
- `sphere_level_14_v32`
- `sphere_level_12_v73`
- `sphere_level_10_v166`
- `sphere_level_8_v379`
- `tosca_cat0_raw_scan`
- `tosca_cat0_fine_level`
- `tosca_cat0_coarse_1_f1100`
- `tosca_cat0_coarse_2_f700`
- `tosca_cat0_coarse_3_f450`
- `tosca_cat0_coarse_4_f250`
- `training_patch`
- `tosca_cat0_geo_fine_level`
- `tosca_cat0_geo_coarse_1_f1100`
- `tosca_cat0_geo_coarse_2_f700`
- `tosca_cat0_geo_coarse_3_f450`
- `tosca_cat0_geo_coarse_4_f250`
- `sphere_geo_level_8_v379`
- `sphere_geo_level_10_v166`
- `sphere_geo_level_12_v73`
- `sphere_geo_level_14_v32`
- `sphere_geo_level_16_v14`
- `colorbar_turbo_geodesic`
- `patch_geodesic_from_center`
- `patch_geodesic_from_center_labeled`
- `patch_pca_before`
- `patch_pca_before_labeled`
- `patch_pca_after`
- `patch_pca_after_labeled`
- `patch_norm_stage1`
- `patch_norm_stage1_labeled`
- `patch_norm_stage2`
- `patch_norm_stage2_labeled`
- `patch_dropout_r1min`
- `patch_dropout_r1min_labeled`
- `colorbar_turbo_dsource_normalized`

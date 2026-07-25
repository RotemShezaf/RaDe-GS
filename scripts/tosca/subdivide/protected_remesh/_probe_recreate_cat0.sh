set -e
SW="/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u16"
echo "[1] backup"
[ -d "$SW/geodesic_distance" ] && mv "$SW/geodesic_distance" "$SW/geodesic_distance.sdf_bak_2026-06-28"
echo "[2] fresh pristine embed"
/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3 -u GenerateData/compute_gaussian_geodesic_distances_tosca.py --gaussian_output "$SW" --shape cat0 --mesh_type gt --embed_gaussians --mesh_only --force_mesh --seed 42
echo "[3] remesh"
bash scripts/tosca/subdivide/protected_remesh/batch_remesh_one.sh cat0 sweep_u16 isotropic 1
echo "[4] check"
/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3 -c "import numpy as np; d=np.load('$SW/geodesic_distance/embedded_mesh/geodesic_mesh_data.npz'); print('keys',list(d.files)); print('orphan_mask','orphan_gaussian_mask' in d.files,'verts',d['vertices'].shape[0])"
echo PROBE_DONE

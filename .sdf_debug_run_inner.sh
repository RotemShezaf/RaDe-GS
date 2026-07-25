source $(conda info --base)/etc/profile.d/conda.sh
conda activate geo_splat
cd /home/rotem.shezaf/RaDe-GS
echo "=== Mode A (fixed) ==="
bash scripts/sdf/calculate_sdf_sources_txt.sh \
  --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_cat0_sweep_u17.txt \
  --search_mode alpha \
  --output_suffix mode_a_fixed
echo "=== Mode C (fixed) ==="
bash scripts/sdf/calculate_sdf_sources_txt.sh \
  --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_cat0_sweep_u17.txt \
  --search_mode laplacian \
  --output_suffix mode_c_fixed
echo "=== Both runs complete. ==="

#!/bin/bash
# _launch_geodesic_87.sh — launch geodesic GT (VTP L0 + transfer) for all 87
# clean no-wrap shapes, one srun per shape, round-robin nodes, then WAIT so the
# srun clients persist for the full run. Run inside a detached tmux session.
#   tmux new-session -d -s geo87 "bash scripts/tosca/subdivide_mesh/_launch_geodesic_87.sh; sleep infinity"
set -uo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
LIST="$ROOT/DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh87_clean_shapes.txt"
MESH_ROOT="$ROOT/TrainData/TOSCA/mesh_multilevel"
LOG="$ROOT/_mesh_geodesic_logs"
mkdir -p "$LOG"
NODES=(gipdeep12 gipdeep9 gipdeep7 gipdeep10 gipdeep6)
mapfile -t SHAPES < <(grep -v '^#' "$LIST" | sed 's/#.*//' | awk 'NF')
echo "Launching geodesic for ${#SHAPES[@]} shapes over ${NODES[*]} (num_sources=64 current=64 time=24h)"
i=0
for s in "${SHAPES[@]}"; do
  node="${NODES[$((i % ${#NODES[@]}))]}"
  srun --nodelist="$node" --cpus-per-task=4 --time=24:00:00 --job-name="geo_$s" \
    bash -lc "source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY -m GenerateData.tosca_mesh.compute_mesh_geodesic --shape $s --mesh_root $MESH_ROOT --num_sources 64 --current_sources 64 --method vtp --seed 0 --validate" \
    &> "$LOG/$s.log" &
  i=$((i+1))
done
echo "dispatched $i geodesic srun clients; waiting for completion..."
wait
echo "ALL GEODESIC JOBS DONE"

#!/bin/bash
# compute_mesh_geodesic_all.sh — compute geodesic GT (level 0 VTP) + transfer to
# all levels for every shape, round-robin across nodes via srun.
#
# For each shape this runs (CPU; VTP is single-threaded heavy):
#   python -m GenerateData.tosca_mesh.compute_mesh_geodesic --shape <shape> --validate
# writing gt_geodesic.npz into every TrainData/TOSCA/mesh_multilevel/<shape>/level_*/.
#
# PREREQUISITE: create_mesh_levels_all.sh must have produced the meshes first.
# WARNING: VTP on a ~2M-vertex level-0 mesh is heavy (minutes + RAM per source).
#
# Usage:
#   bash compute_mesh_geodesic_all.sh --dry            # plan only
#   bash compute_mesh_geodesic_all.sh --shape cat0     # one shape
#   bash compute_mesh_geodesic_all.sh --num_sources 32 --time 06:00:00
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SHAPES_TXT="$ROOT/DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh_shapes.txt"
MESH_ROOT="$ROOT/TrainData/TOSCA/mesh_multilevel"
LOG_DIR="$ROOT/_mesh_geodesic_logs"

NODES=(gipdeep7 gipdeep9 gipdeep11 gipdeep12 gipdeep13 gipdeep14)
CPUS_PER_JOB=4
TIME=06:00:00
NUM_SOURCES=64
CURRENT_SOURCES=32
METHOD=vtp
SEED=0
DRY=0
ONE_SHAPE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry) DRY=1; shift ;;
    --shape) ONE_SHAPE="$2"; shift 2 ;;
    --shapes_file) SHAPES_TXT="$2"; shift 2 ;;
    --mesh_root) MESH_ROOT="$2"; shift 2 ;;
    --num_sources) NUM_SOURCES="$2"; shift 2 ;;
    --current_sources) CURRENT_SOURCES="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --nodes) read -ra NODES <<< "$2"; shift 2 ;;
    --cpus) CPUS_PER_JOB="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$LOG_DIR"

SHAPES=()
if [[ -n "$ONE_SHAPE" ]]; then
  SHAPES=("$ONE_SHAPE")
else
  while IFS= read -r line; do
    s="${line%%#*}"; s="$(echo "$s" | xargs)"
    [[ -z "$s" ]] && continue
    SHAPES+=("$s")
  done < "$SHAPES_TXT"
fi

echo "Shapes: ${#SHAPES[@]} | Nodes: ${NODES[*]} | sources=$NUM_SOURCES current=$CURRENT_SOURCES method=$METHOD time=$TIME"
i=0
for s in "${SHAPES[@]}"; do
  node="${NODES[$((i % ${#NODES[@]}))]}"
  log="$LOG_DIR/${s}.log"
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY -m GenerateData.tosca_mesh.compute_mesh_geodesic --shape $s --mesh_root $MESH_ROOT --num_sources $NUM_SOURCES --current_sources $CURRENT_SOURCES --method $METHOD --seed $SEED --validate"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS_PER_JOB --time=$TIME --job-name=geo_${s} bash -lc '$inner' &> $log"
  if [[ "$DRY" == 1 ]]; then
    echo "[$i] $node  $s"; echo "    $cmd"
  else
    echo "[$i] launching $s on $node -> $log"
    eval "$cmd &"
  fi
  i=$((i + 1))
done
echo "Dispatched $i job(s)."

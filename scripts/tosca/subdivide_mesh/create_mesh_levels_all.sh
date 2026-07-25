#!/bin/bash
# create_mesh_levels_all.sh — build the multi-level MESH hierarchy for every
# shape in the mesh shapes list, round-robin across nodes via srun.
#
# For each shape this runs (CPU-only; no GPU needed):
#   python -m GenerateData.tosca_mesh.create_mesh_levels --shape <shape> --validate
# which produces TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>_v<count>/.
#
# This is the DOWNSAMPLING stage only (anisotropic CGAL remesh -> level 0, then
# nested vtkDecimatePro -> levels 1..6). Geodesic GT is a separate stage
# (compute_mesh_geodesic_all.sh).
#
# Usage:
#   bash create_mesh_levels_all.sh                 # launch everything async
#   bash create_mesh_levels_all.sh --dry           # print the planned srun commands
#   bash create_mesh_levels_all.sh --shape cat0    # just one shape
#   bash create_mesh_levels_all.sh --nodes "gipdeep7 gipdeep9" --time 02:00:00
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SHAPES_TXT="$ROOT/DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh_shapes.txt"
LOG_DIR="$ROOT/_mesh_levels_logs"

NODES=(gipdeep7 gipdeep9 gipdeep11 gipdeep12 gipdeep13 gipdeep14)
CPUS_PER_JOB=8
TIME=02:00:00
MAX_PARALLEL=12
DRY=0
ONE_SHAPE=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry) DRY=1; shift ;;
    --shape) ONE_SHAPE="$2"; shift 2 ;;
    --shapes_file) SHAPES_TXT="$2"; shift 2 ;;
    --nodes) read -ra NODES <<< "$2"; shift 2 ;;
    --cpus) CPUS_PER_JOB="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2 ;;
    --mem) MEM="$2"; shift 2 ;;
    --overwrite) OVERWRITE="--overwrite"; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$LOG_DIR"

# Build shape list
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

echo "Shapes: ${#SHAPES[@]} | Nodes: ${NODES[*]} | cpus=$CPUS_PER_JOB time=$TIME"
i=0
for s in "${SHAPES[@]}"; do
  node="${NODES[$((i % ${#NODES[@]}))]}"
  log="$LOG_DIR/${s}.log"
  # butterfly builder (ACTIVE): clean stale dirs first, then build with the
  # finalized defaults (no legacy --validate; butterfly is validated separately).
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && rm -rf TrainData/TOSCA/mesh_multilevel/$s && $PY -m GenerateData.tosca_mesh.create_mesh_levels --shape $s ${OVERWRITE:-}"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS_PER_JOB --mem=${MEM:-48G} --time=$TIME --job-name=mesh_${s} bash -lc '$inner' &> $log"
  if [[ "$DRY" == 1 ]]; then
    echo "[$i] $node  $s"; echo "    $cmd"
  else
    # throttle to MAX_PARALLEL concurrent srun clients. `|| true` so a single
    # failed job (alloc error / timeout) does NOT abort the dispatch under set -e.
    while (( $(jobs -rp | wc -l) >= MAX_PARALLEL )); do wait -n 2>/dev/null || true; done
    echo "[$i] launching $s on $node -> $log"
    eval "$cmd &"
  fi
  i=$((i + 1))
done
if [[ "$DRY" == 0 ]]; then
  echo "Dispatched $i job(s); waiting for completion (max_parallel=$MAX_PARALLEL)..."
  wait 2>/dev/null || true
  echo "All $i mesh-build job(s) finished."
fi

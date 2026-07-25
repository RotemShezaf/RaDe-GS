#!/bin/bash
# project_levels_onto_L0_all.sh — PREPROCESS stage: cascade-project every non-L0
# level of each shape's mesh hierarchy onto the L0 surface, round-robin across
# nodes via srun (CPU-only). Runs AFTER create_mesh_levels_all.sh.
#
# For each shape this runs:
#   python -m GenerateData.tosca_mesh.project_levels_onto_L0 --shape <shape>
# which OVERWRITES TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>/mesh.ply +
# normals.npz in place (originals backed up once to mesh.orig.ply/normals.orig.npz),
# and writes <shape>/project_onL0.json. L0 (level 0) is never modified. Idempotent.
#
# Two independent butterfly chains (high-rooted, low-rooted) are each rebuilt as a
# cascade: seed = coarsest level projected on L0, then butterfly+project the
# PROJECTED mesh toward finer. See plans/plan_project_levels_onto_L0_2026-06-17.md.
#
# Usage:
#   bash project_levels_onto_L0_all.sh                 # all shapes, async
#   bash project_levels_onto_L0_all.sh --dry           # print planned srun commands
#   bash project_levels_onto_L0_all.sh --shape horse5  # one shape
#   bash project_levels_onto_L0_all.sh --shapes_file <txt> --nodes "gipdeep10 gipdeep12"
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SHAPES_TXT="$ROOT/DataSets/configs/tosca/subdivide_mesh/gaussian_sources/tosca_all_mesh_shapes.txt"
LOG_DIR="$ROOT/_project_onL0_logs"

NODES=(gipdeep10 gipdeep12 gipdeep9 gipdeep7)
CPUS_PER_JOB=4
MEM=64G
TIME=01:30:00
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
    --mem) MEM="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2 ;;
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

echo "Shapes: ${#SHAPES[@]} | Nodes: ${NODES[*]} | cpus=$CPUS_PER_JOB mem=$MEM time=$TIME"
i=0
for s in "${SHAPES[@]}"; do
  node="${NODES[$((i % ${#NODES[@]}))]}"
  log="$LOG_DIR/${s}.log"
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY -m GenerateData.tosca_mesh.project_levels_onto_L0 --shape $s"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS_PER_JOB --mem=$MEM --time=$TIME --job-name=projL0_${s} bash -lc '$inner' &> $log"
  if [[ "$DRY" == 1 ]]; then
    echo "[$i] $node  $s"; echo "    $cmd"
  else
    while (( $(jobs -rp | wc -l) >= MAX_PARALLEL )); do wait -n 2>/dev/null || true; done
    echo "[$i] launching $s on $node -> $log"
    eval "$cmd &"
  fi
  i=$((i + 1))
done
if [[ "$DRY" == 0 ]]; then
  echo "Dispatched $i job(s); waiting (max_parallel=$MAX_PARALLEL)..."
  wait 2>/dev/null || true
  echo "All $i project-onL0 job(s) finished. Reports: <shape>/project_onL0.json"
fi

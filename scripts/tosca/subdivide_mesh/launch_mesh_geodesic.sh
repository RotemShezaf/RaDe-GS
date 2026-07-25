#!/bin/bash
# launch_mesh_geodesic.sh — launch geodesic GT (VTP L0 + barycentric transfer +
# EXACT pinned sources) for every shape in a list, one srun per shape, round-robin
# nodes, then WAIT (so the srun clients persist). Reuses the existing
# `GenerateData.tosca_mesh.compute_mesh_geodesic` functionality.
#
# Two modes:
#   --mode new     : delete existing gt_geodesic.npz + geodesic_validation.json first,
#                    then FPS-subselect <current_sources> from the <num_sources> pool.
#   --mode resume  : keep existing GT; compute the next <current_sources> not-yet-done
#                    pinned sources and merge (resumable). (default)
#
# The pinned-source guarantee is enforced inside compute_mesh_geodesic
# (aborts a shape if a chosen source is not an exact pinned pool source).
#
# Run inside a detached tmux session so it survives your shell:
#   tmux new-session -d -s geo "bash scripts/tosca/subdivide_mesh/launch_mesh_geodesic.sh <args>; sleep infinity"
#
# Usage:
#   bash launch_mesh_geodesic.sh --shapes_file <list> --mode new --current_sources 32
#   bash launch_mesh_geodesic.sh --dry ...   # print plan only
set -uo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python

SHAPES_TXT="$ROOT/DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh87_clean_shapes.txt"
MESH_ROOT="$ROOT/TrainData/TOSCA/mesh_multilevel"
LOG_DIR="$ROOT/_mesh_geodesic_logs"
NODES=(gipdeep7 gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep13 gipdeep14)
CPUS=8
TIME=12:00:00
NUM_SOURCES=64
CURRENT_SOURCES=32
METHOD=vtp
SEED=0
MODE=resume
DRY=0
SAVE_LEVEL0=0
DELETE_BARY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --shapes_file) SHAPES_TXT="$2"; shift 2 ;;
    --mesh_root) MESH_ROOT="$2"; shift 2 ;;
    --nodes) read -ra NODES <<< "$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --num_sources) NUM_SOURCES="$2"; shift 2 ;;
    --current_sources) CURRENT_SOURCES="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --seed) SEED="$2"; shift 2 ;;
    --mode) MODE="$2"; shift 2 ;;
    --save_level0) SAVE_LEVEL0=1; shift ;;
    --delete_bary) DELETE_BARY=1; shift ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$LOG_DIR"

mapfile -t SHAPES < <(grep -v '^#' "$SHAPES_TXT" | sed 's/#.*//' | awk 'NF')
echo "Geodesic launch | shapes=${#SHAPES[@]} mode=$MODE num_sources=$NUM_SOURCES current=$CURRENT_SOURCES"
echo "  nodes=${NODES[*]} cpus=$CPUS time=$TIME method=$METHOD seed=$SEED mesh_root=$MESH_ROOT"

if [[ "$MODE" == "new" && "$DRY" == 0 ]]; then
  bary_note="keeping bary_map caches"; [[ "$DELETE_BARY" == 1 ]] && bary_note="DELETING bary_map caches too"
  echo "[mode=new] deleting existing gt_geodesic.npz + geodesic_validation.json ($bary_note) ..."
  for s in "${SHAPES[@]}"; do
    find "$MESH_ROOT/$s" -name gt_geodesic.npz -delete 2>/dev/null
    rm -f "$MESH_ROOT/$s/geodesic_validation.json" 2>/dev/null
    [[ "$DELETE_BARY" == 1 ]] && find "$MESH_ROOT/$s" -name bary_map.npz -delete 2>/dev/null
  done
fi

i=0
for s in "${SHAPES[@]}"; do
  node="${NODES[$((i % ${#NODES[@]}))]}"
  log="$LOG_DIR/${s}.log"
  extra=""; [[ "$SAVE_LEVEL0" == 1 ]] && extra="--save_level0"
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY -m GenerateData.tosca_mesh.compute_mesh_geodesic --shape $s --mesh_root $MESH_ROOT --num_sources $NUM_SOURCES --current_sources $CURRENT_SOURCES --method $METHOD --seed $SEED --validate $extra"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME --job-name=geo_${s} bash -lc '$inner' &> $log"
  if [[ "$DRY" == 1 ]]; then
    echo "[$i] $node  $s"; [[ $i -lt 2 ]] && echo "    $cmd"
  else
    echo "[$i] launching $s on $node -> $log"
    eval "$cmd &"
  fi
  i=$((i + 1))
done
if [[ "$DRY" == 0 ]]; then
  echo "dispatched $i geodesic srun clients; waiting for completion..."
  wait
  echo "ALL GEODESIC JOBS DONE ($i shapes)"
fi

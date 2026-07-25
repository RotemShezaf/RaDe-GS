#!/usr/bin/env bash
# generate_iso_tmux.sh — srun fan-out for the sphere_iso track (80 shapes x
# 12 levels, iso_force_rand @200 iters, hard CV/min-angle gates).
# One CPU srun per shape, round-robined over free gipdeep nodes (auto via
# snode), max 16 parallel (Q42), detached tmux, resumable (--skip_existing).
#
#   bash scripts/sphere_mesh/iso/generate_iso_tmux.sh [--num_shapes 80]
#       [--session sphere_iso_gen] [--max_parallel 16] [--cpus 8]
#       [--time 04:00:00] [--nodes "gipdeep6 gipdeep9"] [--dry_run]
set -euo pipefail
cd "$(dirname "$0")/../../.."            # repo root

NUM_SHAPES=80
SESSION="sphere_iso_gen"
MAX_PARALLEL=16
CPUS=8
TIME="04:00:00"
NODES=""
DRY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --num_shapes)   NUM_SHAPES="$2"; shift 2;;
    --session)      SESSION="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --cpus)         CPUS="$2"; shift 2;;
    --time)         TIME="$2"; shift 2;;
    --nodes)        NODES="$2"; shift 2;;
    --dry_run)      DRY="--dry_run"; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

LOGDIR="TrainData/Sphere/mesh_multilevel_iso/_gen_logs"
SHAPES_FILE=$(mktemp)
for i in $(seq 0 $((NUM_SHAPES - 1))); do echo "sphere$i"; done > "$SHAPES_FILE"

EXTRA=()
[[ -n "$NODES" ]] && EXTRA+=(--nodes "$NODES")
[[ -n "$DRY" ]] && EXTRA+=($DRY)

bash scripts/tosca/subdivide_mesh/srun_parallel.sh \
  --shapes_file "$SHAPES_FILE" \
  --session "$SESSION" --max_parallel "$MAX_PARALLEL" \
  --cpus "$CPUS" --time "$TIME" --logdir "$LOGDIR" --no_cat_first \
  --cmd 'python -m GenerateData.sphere_mesh.create_sphere_levels --shape @SHAPE@ --base_mode iso_force_rand --skip_existing' \
  "${EXTRA[@]}"

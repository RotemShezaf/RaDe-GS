#!/usr/bin/env bash
# validate_spheres_tmux.sh — srun fan-out of validate_sphere.py over a set of
# shapes, then aggregate. --ring_sizes adds the EXACT max ring-size scan (for caps).
#
#   # uv track, 80 shapes, all levels (original usage):
#   bash scripts/sphere_mesh/validate_spheres_tmux.sh [--num_shapes 80]
#       [--session sphere_val] [--max_parallel 16] [--ring_sizes] [--dry_run]
#
#   # iso track, the 20 NEW eval shapes, all levels:
#   bash scripts/sphere_mesh/validate_spheres_tmux.sh \
#       --root TrainData/Sphere/mesh_multilevel_iso \
#       --shape_start 80 --num_shapes 100 --session sph_val_new20
#
#   # iso track, ONLY the 3 new coarse levels of the original 80 shapes:
#   bash scripts/sphere_mesh/validate_spheres_tmux.sh \
#       --root TrainData/Sphere/mesh_multilevel_iso --levels 13,14,15 \
#       --num_shapes 80 --session sph_val_ext
#
# SHAPE SELECTION (pick one): --num_shapes N [--shape_start S]  |  --shapes "a b"
#                             |  --shapes_file FILE
set -euo pipefail
cd "$(dirname "$0")/../.."               # repo root

NUM_SHAPES=80
SHAPE_START=0
SHAPES=""
SHAPES_FILE=""
ROOT="TrainData/Sphere/mesh_multilevel"
LEVELS=""
SESSION="sphere_val"
MAX_PARALLEL=16
CPUS=4
TIME="02:00:00"
NODES=""
EXCLUDE_NODES=""
RING=""
DRY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --num_shapes)   NUM_SHAPES="$2"; shift 2;;
    --shape_start)  SHAPE_START="$2"; shift 2;;
    --shapes)       SHAPES="$2"; shift 2;;
    --shapes_file)  SHAPES_FILE="$2"; shift 2;;
    --root)         ROOT="$2"; shift 2;;
    --levels)       LEVELS="$2"; shift 2;;
    --session)      SESSION="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --cpus)         CPUS="$2"; shift 2;;
    --time)         TIME="$2"; shift 2;;
    --nodes)        NODES="$2"; shift 2;;
    --exclude_nodes) EXCLUDE_NODES="$2"; shift 2;;
    --ring_sizes)   RING="--ring_sizes"; shift;;
    --dry_run)      DRY="--dry_run"; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

LOGDIR="$ROOT/_val_logs"
VAL_SHAPES_FILE=$(mktemp)
if [[ -n "$SHAPES_FILE" ]]; then
  cp "$SHAPES_FILE" "$VAL_SHAPES_FILE"
elif [[ -n "$SHAPES" ]]; then
  for s in $SHAPES; do echo "$s"; done > "$VAL_SHAPES_FILE"
else
  for i in $(seq "$SHAPE_START" $((NUM_SHAPES - 1))); do echo "sphere$i"; done > "$VAL_SHAPES_FILE"
fi
N_SEL=$(wc -l < "$VAL_SHAPES_FILE")
echo "[validate_spheres_tmux] $N_SEL shape(s), root=$ROOT levels=${LEVELS:-all}"

LEVEL_ARG=""
[[ -n "$LEVELS" ]] && LEVEL_ARG="--levels $LEVELS"

EXTRA=()
[[ -n "$NODES" ]] && EXTRA+=(--nodes "$NODES")
[[ -n "$EXCLUDE_NODES" ]] && EXTRA+=(--exclude_nodes "$EXCLUDE_NODES")
[[ -n "$DRY" ]] && EXTRA+=($DRY)

bash scripts/tosca/subdivide_mesh/srun_parallel.sh \
  --shapes_file "$VAL_SHAPES_FILE" \
  --session "$SESSION" --max_parallel "$MAX_PARALLEL" \
  --cpus "$CPUS" --time "$TIME" --logdir "$LOGDIR" --no_cat_first \
  --cmd "python scripts/sphere_mesh/validate_sphere.py --shape @SHAPE@ --root $ROOT $LEVEL_ARG $RING" \
  "${EXTRA[@]}"

echo "After the tmux session finishes, aggregate with:"
echo "  python scripts/sphere_mesh/aggregate_sphere_report.py --expected $N_SEL --root $ROOT"

#!/usr/bin/env bash
# generate_iso_log_tmux.sh — srun fan-out for the sphere_iso_log track
# (plan_sphere_iso_log16_2026-08-04): 16 LOG-spaced levels between the old
# level-7 resolution (6800 verts) and the old level-16 resolution (14 verts),
# ratio r = (6800/14)^(1/15) ~= 1.510, INCLUSIVE endpoints (decision L1).
# iso_force_rand + hard CV/min-angle gates, dvert FLOAT64 from the start
# (decision L4 — no upgrade pass), 128 analytic-FPS sources/level (capped at V).
#
# One CPU srun per shape, round-robined over the given nodes, detached tmux,
# resumable (--skip_existing).
#
#   # production (100 shapes: sphere0..79 train + sphere80..99 EVAL-ONLY):
#   bash scripts/sphere_mesh/iso_log/generate_iso_log_tmux.sh \
#       [--num_shapes 100] [--session sphere_isolog_gen] [--max_parallel 20] \
#       [--nodes "gipdeep7 gipdeep9 gipdeep12"] [--dry_run]
#
# SHAPE SELECTION (pick one): --num_shapes N [--shape_start S]  |  --shapes "a b"
#                             |  --shapes_file FILE
set -euo pipefail
cd "$(dirname "$0")/../../.."            # repo root

# Decision L1 ladder (finest -> coarsest), level_1..level_16:
TARGETS="6800,4502,2981,1973,1306,865,573,379,251,166,110,73,48,32,21,14"
OUT_ROOT="TrainData/Sphere/mesh_multilevel_iso_log"

NUM_SHAPES=100
SHAPE_START=0
SHAPES=""
SHAPES_FILE=""
SESSION="sphere_isolog_gen"
MAX_PARALLEL=20
CPUS=8
TIME="04:00:00"
NODES="gipdeep7 gipdeep9 gipdeep12"
EXCLUDE_NODES=""
DRY=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --num_shapes)   NUM_SHAPES="$2"; shift 2;;
    --shape_start)  SHAPE_START="$2"; shift 2;;
    --shapes)       SHAPES="$2"; shift 2;;
    --shapes_file)  SHAPES_FILE="$2"; shift 2;;
    --session)      SESSION="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --cpus)         CPUS="$2"; shift 2;;
    --time)         TIME="$2"; shift 2;;
    --nodes)        NODES="$2"; shift 2;;
    --exclude_nodes) EXCLUDE_NODES="$2"; shift 2;;
    --targets)      TARGETS="$2"; shift 2;;
    --out_root)     OUT_ROOT="$2"; shift 2;;
    --dry_run)      DRY="--dry_run"; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

LOGDIR="$OUT_ROOT/_gen_logs"
GEN_SHAPES_FILE=$(mktemp)
if [[ -n "$SHAPES_FILE" ]]; then
  cp "$SHAPES_FILE" "$GEN_SHAPES_FILE"
elif [[ -n "$SHAPES" ]]; then
  for s in $SHAPES; do echo "$s"; done > "$GEN_SHAPES_FILE"
else
  for i in $(seq "$SHAPE_START" $((NUM_SHAPES - 1))); do echo "sphere$i"; done > "$GEN_SHAPES_FILE"
fi
echo "[generate_iso_log_tmux] $(wc -l < "$GEN_SHAPES_FILE") shape(s) -> $OUT_ROOT"
echo "[generate_iso_log_tmux] targets: $TARGETS"

EXTRA=()
[[ -n "$NODES" ]] && EXTRA+=(--nodes "$NODES")
[[ -n "$EXCLUDE_NODES" ]] && EXTRA+=(--exclude_nodes "$EXCLUDE_NODES")
[[ -n "$DRY" ]] && EXTRA+=($DRY)

bash scripts/tosca/subdivide_mesh/srun_parallel.sh \
  --shapes_file "$GEN_SHAPES_FILE" \
  --session "$SESSION" --max_parallel "$MAX_PARALLEL" \
  --cpus "$CPUS" --time "$TIME" --logdir "$LOGDIR" --no_cat_first \
  --cmd "python -m GenerateData.sphere_mesh.create_sphere_levels --shape @SHAPE@ --base_mode iso_force_rand --out_root $OUT_ROOT --targets $TARGETS --dvert_dtype float64 --skip_existing" \
  "${EXTRA[@]}"

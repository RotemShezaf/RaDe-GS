#!/usr/bin/env bash
# generate_iso_tmux.sh — srun fan-out for the sphere_iso track (iso_force_rand
# @200 iters, hard CV/min-angle gates).
# One CPU srun per shape, round-robined over free gipdeep nodes (auto via
# snode), max 16 parallel (Q42), detached tmux, resumable (--skip_existing).
#
#   # the original 80 shapes x 12 levels (2026-07-26 production):
#   bash scripts/sphere_mesh/iso/generate_iso_tmux.sh [--num_shapes 80]
#       [--session sphere_iso_gen] [--max_parallel 16] [--cpus 8]
#       [--time 04:00:00] [--nodes "gipdeep6 gipdeep9"] [--dry_run]
#
#   # ADD the 3 extra coarse levels (108/54/27 -> level_13/14/15) to shapes that
#   # already have levels 1..12 (2026-07-30):
#   bash scripts/sphere_mesh/iso/generate_iso_tmux.sh --ext_coarse \
#       --shapes "sphere4 sphere16 sphere37 sphere39 sphere42" --session sph_ext5
#
#   # NEW eval-only shapes sphere80..99, all 15 levels:
#   bash scripts/sphere_mesh/iso/generate_iso_tmux.sh --ext_coarse \
#       --shape_start 80 --num_shapes 100 --session sph_new20
#
#   # ADD level_16 (14 verts) on top of an existing 15-level ladder (2026-07-31):
#   bash scripts/sphere_mesh/iso/generate_iso_tmux.sh --ext_coarse14 \
#       --shape_start 80 --num_shapes 100 --session sph_l16_new20
#
# SHAPE SELECTION (pick one): --num_shapes N [--shape_start S]  |  --shapes "a b"
#                             |  --shapes_file FILE
set -euo pipefail
cd "$(dirname "$0")/../../.."            # repo root

NUM_SHAPES=80
SHAPE_START=0
SHAPES=""
SHAPES_FILE=""
SESSION="sphere_iso_gen"
MAX_PARALLEL=16
CPUS=8
TIME="04:00:00"
NODES=""
EXCLUDE_NODES=""
EXT_COARSE=""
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
    --ext_coarse)   EXT_COARSE="--ext_coarse"; shift;;
    --ext_coarse14) EXT_COARSE="--ext_coarse14"; shift;;
    --dry_run)      DRY="--dry_run"; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done

LOGDIR="TrainData/Sphere/mesh_multilevel_iso/_gen_logs"
GEN_SHAPES_FILE=$(mktemp)
if [[ -n "$SHAPES_FILE" ]]; then
  cp "$SHAPES_FILE" "$GEN_SHAPES_FILE"
elif [[ -n "$SHAPES" ]]; then
  for s in $SHAPES; do echo "$s"; done > "$GEN_SHAPES_FILE"
else
  for i in $(seq "$SHAPE_START" $((NUM_SHAPES - 1))); do echo "sphere$i"; done > "$GEN_SHAPES_FILE"
fi
echo "[generate_iso_tmux] $(wc -l < "$GEN_SHAPES_FILE") shape(s), ext_coarse='${EXT_COARSE:-no}'"

EXTRA=()
[[ -n "$NODES" ]] && EXTRA+=(--nodes "$NODES")
[[ -n "$EXCLUDE_NODES" ]] && EXTRA+=(--exclude_nodes "$EXCLUDE_NODES")
[[ -n "$DRY" ]] && EXTRA+=($DRY)

bash scripts/tosca/subdivide_mesh/srun_parallel.sh \
  --shapes_file "$GEN_SHAPES_FILE" \
  --session "$SESSION" --max_parallel "$MAX_PARALLEL" \
  --cpus "$CPUS" --time "$TIME" --logdir "$LOGDIR" --no_cat_first \
  --cmd "python -m GenerateData.sphere_mesh.create_sphere_levels --shape @SHAPE@ --base_mode iso_force_rand $EXT_COARSE --skip_existing" \
  "${EXTRA[@]}"

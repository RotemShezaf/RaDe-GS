#!/bin/bash
# generate_patches_parallel.sh — build the tosca_mm_clrf_v2_84_mmp mesh patches IN
# PARALLEL (CPU), one srun per shape, then MERGE per-animal.
#
# Dataset: cascade_ladder_rf_V2 geometry, 84 shapes (no shark0/horse5/michael5; validation-gated),
# 9 levels per shape (level_1..7 + the two coarsest EXCLUDED levels v870400/v435200),
# EXACT MMP geodesic-from-center PE, and the saved-vs-model cap split:
#   SAVED patch_max_neighbors {2:59, 3:119, 4:200}  -> generation culls NOTHING
#   MODEL model_ring_size_mapping {2:24, 3:48, 4:83} -> applied at LOAD, after dropout
#
# Selectors are produced by make_selectors.py (they encode the validation gate and the
# fully-resolved per-shape `ex` dir names). Run in a detached tmux so it survives your shell.
#
#   bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/generate_patches_parallel.sh \
#        --skip_existing --delete_per_shape --nodes 'gipdeep6 gipdeep9 gipdeep10 gipdeep12'
set -uo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python

V2_CFG="$ROOT/DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp"
BASE_CONFIG="$V2_CFG/_base_geo.yaml"
PS_SEL_DIR="$V2_CFG/gaussian_sources/per_shape"
OUT_ROOT="$ROOT/TrainData/datasets/gaussian_patches/tosca_mm_clrf_v2_84_mmp"
MERGE_PY="$ROOT/scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/merge_per_shape.py"
LOG_DIR="$ROOT/_mesh_patches_clrf_v2_mmp_logs"
NODES=(gipdeep6 gipdeep9 gipdeep10 gipdeep12)     # gipdeep1/7 NOT mounted
RINGS=(2 3 4)
CPUS=4
TIME=12:00:00
MAX_PARALLEL=14
SHAPES=()
EXCLUDE=()
SKIP_EXISTING=0
DO_MERGE=1
DELETE_PS=0
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --shapes) shift; while [[ $# -gt 0 && "$1" != --* ]]; do SHAPES+=("$1"); shift; done ;;
    --exclude) shift; while [[ $# -gt 0 && "$1" != --* ]]; do EXCLUDE+=("$1"); shift; done ;;
    --nodes) read -ra NODES <<< "$2"; shift 2 ;;
    --rings) read -ra RINGS <<< "$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2 ;;
    --base_config) BASE_CONFIG="$2"; shift 2 ;;
    --out_root) OUT_ROOT="$2"; shift 2 ;;
    --log_dir) LOG_DIR="$2"; shift 2 ;;
    --skip_existing) SKIP_EXISTING=1; shift ;;
    --no_merge) DO_MERGE=0; shift ;;
    --delete_per_shape) DELETE_PS=1; shift ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
PS_OUT="$OUT_ROOT/_per_shape"
mkdir -p "$LOG_DIR" "$PS_OUT"

if [[ ${#SHAPES[@]} -eq 0 ]]; then
  mapfile -t SHAPES < <(ls "$PS_SEL_DIR"/*.txt 2>/dev/null | xargs -n1 basename | sed 's/\.txt$//' | sort -V)
fi
if [[ ${#EXCLUDE[@]} -gt 0 ]]; then
  _kept=(); for s in "${SHAPES[@]}"; do skip=0; for e in "${EXCLUDE[@]}"; do [[ "$s" == "$e" ]] && skip=1; done; [[ $skip -eq 0 ]] && _kept+=("$s"); done
  SHAPES=("${_kept[@]}")
fi
if [[ ${#SHAPES[@]} -eq 0 ]]; then echo "ERROR: no shapes (did you run make_selectors.py?)"; exit 2; fi
echo "CLRF-V2-MMP patch gen | shapes=${#SHAPES[@]} rings=${RINGS[*]} max_parallel=$MAX_PARALLEL cpus=$CPUS"
echo "  base_config=$BASE_CONFIG"
echo "  out_root=$OUT_ROOT  nodes=${NODES[*]}  skip_existing=$SKIP_EXISTING merge=$DO_MERGE"

ring_files_exist() {  # $1 = shape dir : true iff ALL rings' npy present
  for r in "${RINGS[@]}"; do
    compgen -G "$1/gaussian_examples_ring${r}_n*.npy" >/dev/null 2>&1 || return 1
  done
  return 0
}

i=0; launched=0; skipped=0
for s in "${SHAPES[@]}"; do
  sel="$PS_SEL_DIR/$s.txt"; odir="$PS_OUT/$s"
  if [[ ! -f "$sel" ]]; then echo "  WARN: no selector for $s — skipping"; continue; fi
  if [[ "$SKIP_EXISTING" == 1 ]] && ring_files_exist "$odir"; then
    echo "  [skip] $s"; skipped=$((skipped+1)); continue
  fi
  node="${NODES[$((i % ${#NODES[@]}))]}"; log="$LOG_DIR/${s}.log"
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY DataSets/create_tosca_training_patches.py --config $BASE_CONFIG --gaussian_output $sel --output_dir $odir"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME --job-name=v2mmp_${s} bash -lc '$inner' &> $log"
  if [[ "$DRY" == 1 ]]; then
    echo "[$i] $node  $s -> $odir"; [[ $i -lt 2 ]] && echo "    $cmd"
  else
    echo "[$i] launching $s on $node -> $log"; eval "$cmd &"
    launched=$((launched+1))
    while [[ $(jobs -rp | wc -l) -ge $MAX_PARALLEL ]]; do sleep 5; done
  fi
  i=$((i + 1))
done

if [[ "$DRY" == 1 ]]; then echo "(dry) would launch $((${#SHAPES[@]} - skipped)), skip $skipped"; exit 0; fi
echo "dispatched $launched (skipped $skipped); waiting..."; wait
echo "ALL PATCH JOBS DONE (launched=$launched)"

fail=0
for s in "${SHAPES[@]}"; do
  ring_files_exist "$PS_OUT/$s" || { echo "  FAILED/INCOMPLETE: $s (see $LOG_DIR/$s.log)"; fail=$((fail+1)); }
done
if [[ $fail -gt 0 ]]; then echo "WARNING: $fail shapes incomplete — fix before merge/training"; fi

if [[ "$DO_MERGE" == 1 && $fail -eq 0 ]]; then
  echo "Merging per-shape -> per-animal (rings ${RINGS[*]})..."
  merge_extra=""; [[ "$DELETE_PS" == 1 ]] && merge_extra="--delete_per_shape"
  $PY "$MERGE_PY" --out_root "$OUT_ROOT" --rings "${RINGS[@]}" $merge_extra
fi
echo "DONE. Train with: bash scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/train_geo_ring4_tmux.sh --node <N>"

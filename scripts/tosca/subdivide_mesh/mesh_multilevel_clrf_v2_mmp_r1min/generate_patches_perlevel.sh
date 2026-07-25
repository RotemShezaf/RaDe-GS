#!/bin/bash
# generate_patches_perlevel.sh — MAXIMALLY-parallel patch gen for tosca_mm_clrf_v2_84_mmp_r1min.
#
# One srun per (shape, LEVEL) instead of per shape: 84 shapes x 9 levels = 756 small jobs,
# each computing ONE level's MMP geodesic-from-center with `--geodesic_n_threads` threads.
# All levels run in parallel GLOBALLY (across shapes too), packing into every free CPU.
# Byte-equivalent to per-shape gen: the Stage-1 normalization_factor is computed PER LEVEL
# (mean_edge_length_per_vertex on that level's mesh), so levels are fully independent.
#
# After all jobs: COMBINE each shape's levels -> _per_shape/<shape>/, then reuse
# merge_per_shape.py -> per-animal.
#
# Reservation-aware: pass per-node CPU caps via --node_slots "gipdeepX:N ...".
# Example (reserve 16 on gipdeep9 + 16 on gipdeep10; 8 CPUs/job => slots = free_cpu/8):
#   bash .../generate_patches_perlevel.sh --skip_existing --geo_threads 8 \
#     --node_slots "gipdeep6:3 gipdeep12:6 gipdeep9:5 gipdeep10:3"
set -uo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python

CFG="$ROOT/DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min"
BASE_CONFIG="$CFG/_base_geo.yaml"
PS_SEL_DIR="$CFG/gaussian_sources/per_shape"
OUT_ROOT="$ROOT/TrainData/datasets/gaussian_patches/tosca_mm_clrf_v2_84_mmp_r1min"
PARTS="$OUT_ROOT/_parts"                 # _parts/<shape>/<leveltag>/
PS_OUT="$OUT_ROOT/_per_shape"            # combined per shape (feeds merge_per_shape.py)
MERGE_PY="$ROOT/scripts/tosca/subdivide_mesh/mesh_multilevel_clrf/merge_per_shape.py"
LOG_DIR="$ROOT/_mesh_patches_clrf_v2_r1min_logs"
RINGS=(2 3 4)
GEO_THREADS=8
TIME=12:00:00
SESSION=v2r1min
NODE_SLOTS=("gipdeep6:3" "gipdeep12:6" "gipdeep9:5" "gipdeep10:3")   # slots = free_cpu/8, reserving 16 on 9/10
SHAPES=()
SKIP_EXISTING=0
DELETE_STAGING=0
DO_MERGE=1
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --shapes) shift; while [[ $# -gt 0 && "$1" != --* ]]; do SHAPES+=("$1"); shift; done ;;
    --node_slots) read -ra NODE_SLOTS <<< "$2"; shift 2 ;;
    --geo_threads) GEO_THREADS="$2"; shift 2 ;;
    --rings) read -ra RINGS <<< "$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --skip_existing) SKIP_EXISTING=1; shift ;;
    --delete_staging) DELETE_STAGING=1; shift ;;
    --no_merge) DO_MERGE=0; shift ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$LOG_DIR" "$PARTS" "$PS_OUT"

# ---- shape list ----
if [[ ${#SHAPES[@]} -eq 0 ]]; then
  mapfile -t SHAPES < <(ls "$PS_SEL_DIR"/*.txt 2>/dev/null | xargs -n1 basename | sed 's/\.txt$//' | sort -V)
fi

# ---- build the (shape, leveltag) job list from the per-shape selectors ----
JOBS=()   # each entry = "shape<TAB>leveltag"
for s in "${SHAPES[@]}"; do
  sel="$PS_SEL_DIR/$s.txt"; [[ -f "$sel" ]] || { echo "WARN no selector $s"; continue; }
  while read -r line; do
    line="${line%%#*}"; line="$(echo "$line" | xargs)"; [[ -z "$line" ]] && continue
    # line = "<shape>/<leveltag>"
    tag="${line#*/}"
    JOBS+=("$s	$tag")
  done < "$sel"
done
echo "[perlevel] ${#JOBS[@]} (shape,level) jobs; geo_threads=$GEO_THREADS; node_slots=[${NODE_SLOTS[*]}]"

# ---- expand node slots into a round-robin schedule ----
NODEPOOL=()
for ns in "${NODE_SLOTS[@]}"; do
  node="${ns%%:*}"; n="${ns##*:}"
  for ((k=0;k<n;k++)); do NODEPOOL+=("$node"); done
done
MAXPAR=${#NODEPOOL[@]}
echo "[perlevel] total concurrent slots = $MAXPAR (CPUs busy ~= $((MAXPAR*GEO_THREADS)))"

part_done() {  # $1=shape $2=tag : true iff all rings present
  for r in "${RINGS[@]}"; do
    compgen -G "$PARTS/$1/$2/gaussian_examples_ring${r}_n*.npy" >/dev/null 2>&1 || return 1
  done; return 0
}

if [[ $DRY -eq 1 ]]; then
  echo "sample jobs:"; for j in "${JOBS[@]:0:3}"; do IFS=$'\t' read -r s t <<< "$j"; echo "  $s / $t"; done
  echo "  ... (${#JOBS[@]} total)"; exit 0
fi

WORK=$(mktemp)
{
  # NOTE: NO `set -u` here — conda's activate script references unbound vars and would
  # abort the whole run before any srun. `pipefail` only.
  echo 'set -o pipefail'; echo "cd $ROOT"
  echo 'source $(conda info --base)/etc/profile.d/conda.sh; conda activate geo_splat'
  i=0
  for j in "${JOBS[@]}"; do
    IFS=$'\t' read -r s tag <<< "$j"
    if [[ $SKIP_EXISTING -eq 1 ]] && part_done "$s" "$tag"; then continue; fi
    node="${NODEPOOL[$((i % MAXPAR))]}"
    odir="$PARTS/$s/$tag"; log="$LOG_DIR/${s}__${tag}.log"
    echo "mkdir -p $odir"
    echo "srun --nodelist=$node --cpus-per-task=$GEO_THREADS --time=$TIME --job-name=${SESSION}_${s}_${tag} \
$PY DataSets/create_tosca_training_patches.py --config $BASE_CONFIG \
--gaussian_output $s/$tag --output_dir $odir --geodesic_n_threads $GEO_THREADS \
> $log 2>&1 &"
    echo "while [[ \$(jobs -rp | wc -l) -ge $MAXPAR ]]; do sleep 4; done"
    i=$((i+1))
  done
  echo 'wait'
  echo "echo PERLEVEL_ALL_DONE > $LOG_DIR/_PERLEVEL_DONE"
  # ---- POST: combine -> merge -> delete, each GATED on the previous succeeding ----
  COMBINE="$PY $ROOT/scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp_r1min/combine_levels.py --parts $PARTS --per_shape $PS_OUT --rings ${RINGS[*]}"
  echo "if [[ ! -d $PARTS ]] || [[ -z \"\$(ls -A $PARTS 2>/dev/null)\" ]]; then echo 'ABORT: _parts empty, sruns produced nothing' > $LOG_DIR/_ABORT; exit 1; fi"
  echo "$COMBINE > $LOG_DIR/_combine.log 2>&1 && echo COMBINE_DONE > $LOG_DIR/_COMBINE_DONE || { echo 'combine FAILED' >> $LOG_DIR/_combine.log; exit 1; }"
  if [[ $DO_MERGE -eq 1 ]]; then
    MERGE_EXTRA=""; [[ $DELETE_STAGING -eq 1 ]] && MERGE_EXTRA="--delete_per_shape"
    echo "$PY $MERGE_PY --out_root $OUT_ROOT --rings ${RINGS[*]} $MERGE_EXTRA > $LOG_DIR/_merge.log 2>&1 && echo MERGE_DONE > $LOG_DIR/_MERGE_DONE || { echo 'merge FAILED' >> $LOG_DIR/_merge.log; exit 1; }"
    [[ $DELETE_STAGING -eq 1 ]] && echo "rm -rf $PARTS"
  fi
} > "$WORK"

tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" "bash $WORK"
echo "[perlevel] dispatched in tmux '$SESSION'. logs: $LOG_DIR/  markers: _PERLEVEL_DONE/_COMBINE_DONE/_MERGE_DONE"

#!/bin/bash
# generate_patches_parallel.sh — generate TOSCA mesh-multilevel (87-shape, no-PE)
# training patches IN PARALLEL, one srun per shape, round-robin nodes, bounded by
# --max_parallel, then MERGE per-shape outputs into one file per animal per ring.
#
# Each shape job runs create_tosca_training_patches.py on the _base.yaml config with
# the shape's per-shape selector (levels 2-6) and a per-shape output dir. CPU-only
# jobs are genuinely independent, so one srun per shape is correct (the GPU-split
# gotcha does not apply here).
#
# Run inside a detached tmux session so it survives your shell:
#   tmux new-session -d -s mmpatch \
#     "bash scripts/tosca/subdivide_mesh/mesh_multilevel/generate_patches_parallel.sh <args>; sleep infinity"
#
# Usage:
#   bash generate_patches_parallel.sh --dry                 # plan only
#   bash generate_patches_parallel.sh --shapes cat0         # one shape (smoke)
#   bash generate_patches_parallel.sh --skip_existing       # full run, skip done shapes
#   bash generate_patches_parallel.sh --no_merge            # generate only, merge later
set -uo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python

CFG_DIR="$ROOT/DataSets/configs/tosca/subdivide_mesh/mesh_multilevel"
BASE_CONFIG="$CFG_DIR/_base.yaml"
PS_SEL_DIR="$CFG_DIR/gaussian_sources/per_shape"
OUT_ROOT="$ROOT/TrainData/datasets/gaussian_patches/tosca_mesh_multilevel_87"
PS_OUT="$OUT_ROOT/_per_shape"
LOG_DIR="$ROOT/_mesh_patches_logs"
NODES=(gipdeep7 gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep13 gipdeep14)
CPUS=4
TIME=08:00:00
MAX_PARALLEL=14
SHAPES=()
SKIP_EXISTING=0
DO_MERGE=1
DELETE_PS=0
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --shapes) shift; while [[ $# -gt 0 && "$1" != --* ]]; do SHAPES+=("$1"); shift; done ;;
    --nodes) read -ra NODES <<< "$2"; shift 2 ;;
    --cpus) CPUS="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2 ;;
    --base_config) BASE_CONFIG="$2"; shift 2 ;;
    --out_root) OUT_ROOT="$2"; PS_OUT="$OUT_ROOT/_per_shape"; shift 2 ;;
    --skip_existing) SKIP_EXISTING=1; shift ;;
    --no_merge) DO_MERGE=0; shift ;;
    --delete_per_shape) DELETE_PS=1; shift ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$LOG_DIR" "$PS_OUT"

# Default shape set = all per-shape selectors present.
if [[ ${#SHAPES[@]} -eq 0 ]]; then
  mapfile -t SHAPES < <(ls "$PS_SEL_DIR"/*.txt 2>/dev/null | xargs -n1 basename | sed 's/\.txt$//' | sort -V)
fi
echo "Mesh-multilevel patch gen | shapes=${#SHAPES[@]} max_parallel=$MAX_PARALLEL cpus=$CPUS time=$TIME"
echo "  base_config=$BASE_CONFIG"
echo "  nodes=${NODES[*]}"
echo "  per-shape out=$PS_OUT  skip_existing=$SKIP_EXISTING  merge=$DO_MERGE"

ring_files_exist() {  # $1 = shape dir : true if both ring2 and ring3 npy present
  compgen -G "$1/gaussian_examples_ring2_n*.npy" >/dev/null 2>&1 && \
  compgen -G "$1/gaussian_examples_ring3_n*.npy" >/dev/null 2>&1
}

i=0; launched=0; skipped=0
declare -a PIDS=()
for s in "${SHAPES[@]}"; do
  sel="$PS_SEL_DIR/$s.txt"
  odir="$PS_OUT/$s"
  if [[ ! -f "$sel" ]]; then echo "  WARN: no selector for $s ($sel) — skipping"; continue; fi
  if [[ "$SKIP_EXISTING" == 1 ]] && ring_files_exist "$odir"; then
    echo "  [skip] $s (ring2+ring3 already present)"; skipped=$((skipped+1)); continue
  fi
  node="${NODES[$((i % ${#NODES[@]}))]}"
  log="$LOG_DIR/${s}.log"
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY DataSets/create_tosca_training_patches.py --config $BASE_CONFIG --gaussian_output $sel --output_dir $odir"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME --job-name=mmp_${s} bash -lc '$inner' &> $log"
  if [[ "$DRY" == 1 ]]; then
    echo "[$i] $node  $s -> $odir"; [[ $i -lt 2 ]] && echo "    $cmd"
  else
    echo "[$i] launching $s on $node -> $log"
    eval "$cmd &"
    PIDS+=($!)
    launched=$((launched+1))
    # bounded concurrency: wait for a free slot
    while [[ $(jobs -rp | wc -l) -ge $MAX_PARALLEL ]]; do sleep 5; done
  fi
  i=$((i + 1))
done

if [[ "$DRY" == 1 ]]; then echo "(dry) would launch $((${#SHAPES[@]} - skipped)) shapes, skip $skipped"; exit 0; fi

echo "dispatched $launched shape jobs (skipped $skipped); waiting..."
wait
echo "ALL PATCH JOBS DONE (launched=$launched)"

# Report any shape whose ring files are missing (failed job)
fail=0
for s in "${SHAPES[@]}"; do
  ring_files_exist "$PS_OUT/$s" || { echo "  FAILED/INCOMPLETE: $s (see $LOG_DIR/$s.log)"; fail=$((fail+1)); }
done
if [[ $fail -gt 0 ]]; then echo "WARNING: $fail shapes incomplete — fix before merge/training"; fi

if [[ "$DO_MERGE" == 1 && $fail -eq 0 ]]; then
  echo "Merging per-shape outputs into per-animal files..."
  merge_extra=""; [[ "$DELETE_PS" == 1 ]] && merge_extra="--delete_per_shape"
  $PY "$ROOT/scripts/tosca/subdivide_mesh/mesh_multilevel/merge_per_shape.py" --out_root "$OUT_ROOT" $merge_extra
fi

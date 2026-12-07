#!/bin/bash
# generate_patches_perlevel_iso_log.sh — sphere_iso_log patch generation for ONE
# of the four allocation variants (plan_sphere_iso_log16_2026-08-04):
#   --variant uniform|k1|k2|k4   (examples ∝ V^0 / V^1 / V^2 / V^4)
#
# Sibling of iso_f64_k4/generate_patches_perlevel_f64_k4.sh: one srun per
# NON-ZERO (shape,level) with per-job --num_iterations from the variant's
# gaussian_sources/proportional_iters.json; float64 parts; combine keeps f64.
# All four variants share the SAME geometry (mesh_multilevel_iso_log) and the
# same base recipe (num_sources: 1, mmp geodesic_center PE, r1_min); only the
# per-(shape,level) iteration counts differ.
#
# After all jobs:
#   combine_to_all.py --dtype float64 -> <out_root>/all/gaussian_examples_ring{r}_n<total>.npy
#
# Reservation-aware: pass per-node CPU slot caps via --node_slots "gipdeepX:N ...".
set -uo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python

VARIANT=""
GEO_THREADS=4
TIME=24:00:00
DTYPE=float64
NODE_SLOTS=("gipdeep7:12" "gipdeep9:8" "gipdeep12:6")   # slots ~= free_cpu/geo_threads
SHAPES=()
RINGS=(2 3 4)
SKIP_EXISTING=0
DELETE_PARTS=0
DO_COMBINE=1
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --variant) VARIANT="$2"; shift 2 ;;
    --shapes) shift; while [[ $# -gt 0 && "$1" != --* ]]; do SHAPES+=("$1"); shift; done ;;
    --node_slots) read -ra NODE_SLOTS <<< "$2"; shift 2 ;;
    --geo_threads) GEO_THREADS="$2"; shift 2 ;;
    --rings) read -ra RINGS <<< "$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --session) SESSION="$2"; shift 2 ;;
    --dtype) DTYPE="$2"; shift 2 ;;
    --skip_existing) SKIP_EXISTING=1; shift ;;
    --delete_parts) DELETE_PARTS=1; shift ;;
    --no_combine) DO_COMBINE=0; shift ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown arg: $1" >&2; exit 2 ;;
  esac
done
# *_hfmm = the Haber-experiment siblings (parent variant + fmm / h_local / h_rel
# columns, ring 4 only; plan_haber_h_embedding_correction_2026-12-01) — pass --rings "4".
case "$VARIANT" in
  uniform|k1|k2|k4|uniform_hfmm|k4_hfmm|k4_wide_hfmm) ;;   # k4_wide_hfmm: wider ladder (2026-12-07), geometry mesh_multilevel_iso_log_wide
  *) echo "--variant must be uniform|k1|k2|k4|uniform_hfmm|k4_hfmm|k4_wide_hfmm (got '${VARIANT:-}')" >&2; exit 2 ;;
esac
SESSION="${SESSION:-spherepatch_isolog_$VARIANT}"

CFG_DIR="$ROOT/DataSets/configs/sphere/mesh_multilevel_iso_log_$VARIANT"
BASE_CONFIG="$CFG_DIR/_base_geo.yaml"
SELECTOR="$CFG_DIR/gaussian_sources/spheres_all.txt"
OUT_ROOT="$ROOT/TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_$VARIANT"
PARTS="$OUT_ROOT/_parts"                 # _parts/<shape>/<leveltag>/
ALL_DIR="$OUT_ROOT/all"                  # final single-file-per-ring dir the loader reads
COMBINE_PY="$ROOT/scripts/sphere_mesh/patches/combine_to_all.py"
ITERS_JSON="$CFG_DIR/gaussian_sources/proportional_iters.json"
LOG_DIR="$ROOT/_sphere_isolog_${VARIANT}_patches_logs"
mkdir -p "$LOG_DIR" "$PARTS" "$ALL_DIR"

# ---- per-(shape,level) proportional iteration counts ----
declare -A NITERS
if [[ ! -f "$ITERS_JSON" ]]; then
  echo "missing $ITERS_JSON - run scripts/sphere_mesh/iso/compute_proportional_iters.py first" >&2
  exit 2
fi
while IFS=$'\t' read -r tag n; do NITERS["$tag"]="$n"; done \
  < <("$PY" -c "import json;d=json.load(open('$ITERS_JSON'))['iters'];[print(f'{k}\t{v}') for k,v in d.items()]")
echo "[perlevel-isolog-$VARIANT] loaded ${#NITERS[@]} proportional iteration counts"

# ---- build the (shape, leveltag) job list from the single selector ----
JOBS=()   # each entry = "shape<TAB>leveltag"
while read -r line; do
  line="${line%%#*}"; line="$(echo "$line" | xargs)"; [[ -z "$line" ]] && continue
  shape="${line%%/*}"; tag="${line#*/}"
  if [[ ${#SHAPES[@]} -gt 0 ]]; then
    keep=0; for s in "${SHAPES[@]}"; do [[ "$s" == "$shape" ]] && keep=1; done
    [[ $keep -eq 0 ]] && continue
  fi
  nit="${NITERS[$shape/$tag]:-}"
  if [[ -z "$nit" ]]; then echo "[perlevel-isolog-$VARIANT] no allocation for $shape/$tag - stale selector?" >&2; exit 2; fi
  [[ "$nit" -eq 0 ]] && continue          # power>1: coarse levels are legitimately 0
  JOBS+=("$shape	$tag")
done < "$SELECTOR"
echo "[perlevel-isolog-$VARIANT] ${#JOBS[@]} non-zero (shape,level) jobs; geo_threads=$GEO_THREADS; node_slots=[${NODE_SLOTS[*]}]"

# ---- expand node slots into a round-robin schedule ----
NODEPOOL=()
for ns in "${NODE_SLOTS[@]}"; do
  node="${ns%%:*}"; n="${ns##*:}"
  for ((k=0;k<n;k++)); do NODEPOOL+=("$node"); done
done
MAXPAR=${#NODEPOOL[@]}
echo "[perlevel-isolog-$VARIANT] total concurrent slots = $MAXPAR (CPUs busy ~= $((MAXPAR*GEO_THREADS)))"

part_done() {  # $1=shape $2=tag : true iff all rings present
  for r in "${RINGS[@]}"; do
    compgen -G "$PARTS/$1/$2/gaussian_examples_ring${r}_n*.npy" >/dev/null 2>&1 || return 1
  done; return 0
}

if [[ $DRY -eq 1 ]]; then
  echo "sample jobs:"; for j in "${JOBS[@]:0:3}"; do IFS=$'\t' read -r s t <<< "$j"; echo "  $s / $t (iters ${NITERS[$s/$t]})"; done
  echo "  ... (${#JOBS[@]} total)"; exit 0
fi

WORK=$(mktemp)
{
  # NOTE: no `set -u` here — conda's activate references unbound vars.
  echo 'set -o pipefail'; echo "cd $ROOT"
  echo 'source $(conda info --base)/etc/profile.d/conda.sh; conda activate geo_splat'
  i=0
  for j in "${JOBS[@]}"; do
    IFS=$'\t' read -r s tag <<< "$j"
    if [[ $SKIP_EXISTING -eq 1 ]] && part_done "$s" "$tag"; then continue; fi
    node="${NODEPOOL[$((i % MAXPAR))]}"
    odir="$PARTS/$s/$tag"; log="$LOG_DIR/${s}__${tag}.log"
    echo "mkdir -p $odir"
    nit="${NITERS[$s/$tag]}"
    echo "srun --nodelist=$node --cpus-per-task=$GEO_THREADS --time=$TIME --job-name=${SESSION}_${s}_${tag} \
$PY DataSets/create_tosca_training_patches.py --config $BASE_CONFIG \
--gaussian_output $s/$tag --output_dir $odir --num_iterations $nit --geodesic_n_threads $GEO_THREADS \
> $log 2>&1 &"
    echo "while [[ \$(jobs -rp | wc -l) -ge $MAXPAR ]]; do sleep 4; done"
    i=$((i+1))
  done
  echo 'wait'
  echo "echo PERLEVEL_ALL_DONE > $LOG_DIR/_PERLEVEL_DONE"
  # ---- POST: combine -> (optional) delete parts, GATED on combine succeeding ----
  if [[ $DO_COMBINE -eq 1 ]]; then
    echo "if [[ ! -d $PARTS ]] || [[ -z \"\$(ls -A $PARTS 2>/dev/null)\" ]]; then echo 'ABORT: _parts empty' > $LOG_DIR/_ABORT; exit 1; fi"
    COMBINE="$PY $COMBINE_PY --parts $PARTS --out $ALL_DIR --rings ${RINGS[*]} --dtype $DTYPE"
    echo "$COMBINE > $LOG_DIR/_combine.log 2>&1 && echo COMBINE_DONE > $LOG_DIR/_COMBINE_DONE || { echo 'combine FAILED' >> $LOG_DIR/_combine.log; exit 1; }"
    [[ $DELETE_PARTS -eq 1 ]] && echo "rm -rf $PARTS"
  fi
} > "$WORK"

tmux kill-session -t "$SESSION" 2>/dev/null || true
tmux new-session -d -s "$SESSION" "bash $WORK"
echo "[perlevel-isolog-$VARIANT] dispatched in tmux '$SESSION'. logs: $LOG_DIR/  markers: _PERLEVEL_DONE/_COMBINE_DONE"

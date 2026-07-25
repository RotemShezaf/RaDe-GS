#!/bin/bash
# Dispatch MMP geodesic computation for all 28 (shape, sweep) entries.
#
# Differences from dispatch_mmp_all.sh:
#   - No --nodelist pinning (SLURM schedules freely across the cluster)
#   - --mem=200g per job (prevents co-scheduling OOM on large meshes)
#   - --current_sources 32 (FPS sub-select 32 from the 64-source global pool)
#     Resume logic in tosca.py skips already-computed sources automatically,
#     so re-running this script on partially-done shapes is safe.
#
# Typical use:
#   1st pass:  bash dispatch_mmp_32sources.sh          # compute first 32 sources
#   Remainder: bash dispatch_mmp_32sources.sh --resume # run without --current_sources
#                                                      # to finish the remaining 32
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
cd "$ROOT"

LOGDIR="$ROOT/_mmp_logs"
mkdir -p "$LOGDIR"

NSRC=64
CUR_SRC=32     # --current_sources: FPS sub-select from NSRC pool
NJOBS=17       # → 16 worker procs
CPUS=16
MEM=200g
TIME="20:00:00"
DIST_ARG="--max_gauss_mesh_dist_for_source 0.8"
# Per-source MMP wall-clock cap (seconds). Override via env
# PER_SOURCE_TIMEOUT=3600 bash dispatch_mmp_32sources.sh
PER_SOURCE_TIMEOUT="${PER_SOURCE_TIMEOUT:-7200}"
TIMEOUT_ARG="--per_source_timeout $PER_SOURCE_TIMEOUT"

PYTHON=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=GenerateData/compute_gaussian_geodesic_distances_tosca.py
DATA_ROOT=TrainData/TOSCA/processed
BASE=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture

# Pass --resume to skip the --current_sources flag (run all remaining sources).
RESUME=false
[[ "${1:-}" == "--resume" ]] && RESUME=true

DRY=false
[[ "${1:-}" == "--dry_run" || "${2:-}" == "--dry_run" ]] && DRY=true

# All 28 entries (shape, sweep, butterfly_X).
declare -a ENTRIES=(
  "cat0|sweep_u16|3"
  "cat0|sweep_u17|3"
  "cat2|sweep_u20|3"
  "centaur0|sweep_u17|3"
  "centaur0|sweep_u8|3"
  "centaur1|sweep_u14|3"
  "centaur5|sweep_u14|3"
  "centaur5|sweep_u19|3"
  "david0|sweep_u16|3"
  "david0|sweep_u17|3"
  "dog0|sweep_u15|3"
  "dog0|sweep_u17|3"
  "gorilla5|sweep_u14|3"
  "gorilla5|sweep_u8|3"
  "gorilla8|sweep_u27|3"
  "horse0|sweep_u8|3"
  "horse10|sweep_u14|3"
  "horse10|sweep_u15|3"
  "michael0|sweep_u15|3"
  "michael0|sweep_u17|3"
  "michael16|sweep_u16|3"
  "michael16|sweep_u17|3"
  "michael2|sweep_u14|3"
  "michael2|sweep_u17|3"
  "victoria0|sweep_u15|3"
  "victoria2|sweep_u15_okd|3"
  "victoria2|sweep_u17|3"
  "wolf0|sweep_u8|4"
)

if [[ "$RESUME" == true ]]; then
  CUR_SRC_ARG=""
else
  CUR_SRC_ARG="--current_sources $CUR_SRC"
fi

echo "============================================================"
echo "MMP geodesic dispatcher — 28 shapes (no node pinning)"
echo "  num_sources=$NSRC  current_sources=${CUR_SRC_ARG:-all}  n_jobs=$NJOBS"
echo "  cpus=$CPUS  mem=$MEM  time=$TIME  dry_run=$DRY  resume=$RESUME"
echo "============================================================"

idx=0
for entry in "${ENTRIES[@]}"; do
  IFS='|' read -r SHAPE SWEEP BUT <<< "$entry"
  RES="high_res_subdivide_butterfly_${BUT}/light_0"
  GAUSS_OUT="$BASE/$SHAPE/$RES/$SWEEP"
  LOG="$LOGDIR/${SHAPE}_${SWEEP}_32src.log"

  printf "[%2d/28] %-30s log=%s\n" \
    $((idx+1)) "$SHAPE/$SWEEP (but_$BUT)" "${LOG##*/}"

  INNER="cd $ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate geo_splat && \
$PYTHON -u $SCRIPT \
    --gaussian_output $GAUSS_OUT \
    --shape $SHAPE \
    --data_root $DATA_ROOT \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources $NSRC \
    $CUR_SRC_ARG \
    --geodesic_method mmp \
    --n_jobs $NJOBS \
    --seed 42 \
    $DIST_ARG \
    $TIMEOUT_ARG"

  CMD="srun --cpus-per-task=$CPUS --mem=$MEM --time=$TIME \
       --job-name=mmp_${SHAPE}_${SWEEP} \
       bash -lc \"$INNER\""

  if [[ "$DRY" == true ]]; then
    echo "  $CMD"
  else
    SESSION="mmp_${SHAPE}_${SWEEP}"
    RUNNER="$LOGDIR/${SHAPE}_${SWEEP}_32src.run.sh"
    printf '#!/bin/bash\n%s\n' "$CMD" > "$RUNNER"
    chmod +x "$RUNNER"
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" "bash \"$RUNNER\" >\"$LOG\" 2>&1"
    echo "  tmux_session=$SESSION"
  fi
  idx=$((idx+1))
done

if [[ "$DRY" != true ]]; then
  echo ""
  echo "All $idx jobs dispatched. Monitor with:"
  echo "  tmux ls | grep mmp_"
  echo "  tail -f $LOGDIR/<shape>_<sweep>_32src.log"
fi

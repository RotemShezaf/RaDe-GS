#!/bin/bash
# Dispatch MMP geodesic computation for all 28 (shape, sweep) entries in
# tosca_all_ncc_3d.txt across the 7 available nodes.
#
# Strategy (per user 2026-05-20 relaunch):
#   - num_sources    = 64
#   - n_jobs/shape   = 17 (16 worker procs)
#   - cpus_per_task  = 16
#   - Nodes: gipdeep7, gipdeep9, gipdeep10, gipdeep11, gipdeep12, gipdeep13, gipdeep14
#   - SLURM queues anything that doesn't fit on the small nodes.
#
# Each shape is its own srun job with its own log under _mmp_logs/.
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
cd "$ROOT"

LOGDIR="$ROOT/_mmp_logs"
mkdir -p "$LOGDIR"

# Weighted by node free-CPU capacity (16 CPUs/shape, 2026-05-20 relaunch).
# gipdeep10=76 free → 4 slots → 4 shapes
# gipdeep7=28 free  → 1 slot  → 2 shapes
# gipdeep11=24 free → 1 slot  → 2 shapes
# gipdeep9=62 free  → 3 slots → 5 shapes
# gipdeep12=48 free → 3 slots → 5 shapes
# gipdeep13=64 free → 4 slots → 5 shapes
# gipdeep14=64 free → 4 slots → 5 shapes
# Total = 28.  Pattern interleaves big nodes more often.
NODES=(gipdeep10 gipdeep13 gipdeep14 gipdeep9 gipdeep12 gipdeep10 gipdeep13 gipdeep14 gipdeep9 gipdeep12 gipdeep10 gipdeep13 gipdeep14 gipdeep9 gipdeep12 gipdeep7 gipdeep11 gipdeep10 gipdeep13 gipdeep14 gipdeep7 gipdeep11 gipdeep13 gipdeep12 gipdeep9 gipdeep12 gipdeep14 gipdeep9)
NSRC=64
NJOBS=17       # → 16 worker procs (helper does min(n_jobs-1, cpu_count-1))
CPUS=16
TIME="20:00:00"
DIST_ARG="--max_gauss_mesh_dist_for_source 0.8"
# Per-source MMP wall-clock cap (seconds). Override via env
# PER_SOURCE_TIMEOUT=3600 bash dispatch_mmp_all.sh
PER_SOURCE_TIMEOUT="${PER_SOURCE_TIMEOUT:-7200}"
TIMEOUT_ARG="--per_source_timeout $PER_SOURCE_TIMEOUT"

PYTHON=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=GenerateData/compute_gaussian_geodesic_distances_tosca.py
DATA_ROOT=TrainData/TOSCA/processed
BASE=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture

# All 28 entries (shape, sweep, butterfly_X), in inventory order.
# Wolf0 uses butterfly_4; everyone else uses butterfly_3.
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

DRY=false
[[ "${1:-}" == "--dry_run" ]] && DRY=true

echo "============================================================"
echo "MMP geodesic dispatcher — 28 shapes, 7 nodes (weighted)"
echo "  num_sources=$NSRC  n_jobs=$NJOBS  cpus=$CPUS  time=$TIME"
echo "  dry_run=$DRY"
echo "============================================================"

idx=0
for entry in "${ENTRIES[@]}"; do
  IFS='|' read -r SHAPE SWEEP BUT <<< "$entry"
  NODE="${NODES[$idx]}"
  RES="high_res_subdivide_butterfly_${BUT}/light_0"
  GAUSS_OUT="$BASE/$SHAPE/$RES/$SWEEP"
  LOG="$LOGDIR/${SHAPE}_${SWEEP}.log"

  printf "[%2d/28] %-30s node=%s log=%s\n" \
    $((idx+1)) "$SHAPE/$SWEEP (but_$BUT)" "$NODE" "${LOG##*/}"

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
    --geodesic_method mmp \
    --n_jobs $NJOBS \
    --seed 42 \
    $DIST_ARG \
    $TIMEOUT_ARG"

  CMD="srun --nodelist=$NODE --cpus-per-task=$CPUS --time=$TIME \
       --job-name=mmp_${SHAPE}_${SWEEP} \
       bash -lc \"$INNER\""

  if [[ "$DRY" == true ]]; then
    echo "  $CMD"
  else
    # Write a per-job runner script (avoids all quoting issues in tmux)
    SESSION="mmp_${SHAPE}_${SWEEP}"
    RUNNER="$LOGDIR/${SHAPE}_${SWEEP}.run.sh"
    printf '#!/bin/bash\n%s\n' "$CMD" > "$RUNNER"
    chmod +x "$RUNNER"
    # Kill any stale tmux session with this name, then start fresh
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" "bash \"$RUNNER\" >\"$LOG\" 2>&1"
    echo "  tmux_session=$SESSION"
  fi
  idx=$((idx+1))
done

if [[ "$DRY" != true ]]; then
  echo ""
  echo "All 28 srun jobs running inside dedicated tmux sessions."
  echo "  tmux list-sessions | grep mmp_       # see all sessions"
  echo "  tmux attach -t mmp_SHAPE_SWEEP       # attach to a job"
  echo "  squeue -u \$USER -o '%i %j %T %M %R' | grep mmp_"
  echo "  tail -F $LOGDIR/*.log"
fi

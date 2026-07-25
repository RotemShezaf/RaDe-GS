#!/bin/bash
# Relaunch the 15 MMP jobs killed by the 2026-05-20 15:20 cluster event.
# Each job runs inside its own tmux session so it survives SSH disconnects.
# Usage: bash relaunch_failed_mmp.sh [--dry_run]
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
cd "$ROOT"

LOGDIR="$ROOT/_mmp_logs"
mkdir -p "$LOGDIR"

NSRC=64
NJOBS=17
CPUS=16
TIME="20:00:00"
DIST_ARG="--max_gauss_mesh_dist_for_source 0.8"
# Per-source MMP wall-clock cap (seconds). Sources exceeding this are killed
# and assigned inf distances. Override via env: PER_SOURCE_TIMEOUT=3600 bash ...
PER_SOURCE_TIMEOUT="${PER_SOURCE_TIMEOUT:-7200}"
TIMEOUT_ARG="--per_source_timeout $PER_SOURCE_TIMEOUT"
PYTHON=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=GenerateData/compute_gaussian_geodesic_distances_tosca.py
DATA_ROOT=TrainData/TOSCA/processed
BASE=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture

DRY=false
[[ "${1:-}" == "--dry_run" ]] && DRY=true

# 15 failed shapes: shape|sweep|butterfly|node
# Node capacity at relaunch (2026-05-20 ~20:30):
#   gipdeep9:  56 free (3 jobs)
#   gipdeep10: 82 free (5 jobs) — train job also there, uses 6 CPUs
#   gipdeep13: 64 free (4 jobs)
#   gipdeep14: 16 free (1 job)
#   gipdeep9 again: dog0/u17 + michael16/u17 will queue (PENDING) until
#                   victoria0/u15 (running ~7h) frees its 16 CPUs
declare -a ENTRIES=(
  "cat0|sweep_u16|3|gipdeep9"
  "dog0|sweep_u15|3|gipdeep9"
  "wolf0|sweep_u8|4|gipdeep9"
  "cat0|sweep_u17|3|gipdeep10"
  "centaur1|sweep_u14|3|gipdeep10"
  "horse10|sweep_u15|3|gipdeep10"
  "gorilla8|sweep_u27|3|gipdeep10"
  "david0|sweep_u16|3|gipdeep10"
  "gorilla5|sweep_u14|3|gipdeep13"
  "michael0|sweep_u15|3|gipdeep13"
  "michael2|sweep_u14|3|gipdeep13"
  "gorilla5|sweep_u8|3|gipdeep13"
  "centaur0|sweep_u17|3|gipdeep14"
  "dog0|sweep_u17|3|gipdeep9"
  "michael16|sweep_u17|3|gipdeep9"
)

echo "========================================================"
echo "Relaunch — 15 failed MMP shapes (tmux sessions)"
echo "  num_sources=$NSRC  n_jobs=$NJOBS  cpus=$CPUS  time=$TIME"
echo "  dry_run=$DRY"
echo "========================================================"

idx=0
for entry in "${ENTRIES[@]}"; do
  IFS='|' read -r SHAPE SWEEP BUT NODE <<< "$entry"
  RES="high_res_subdivide_butterfly_${BUT}/light_0"
  GAUSS_OUT="$BASE/$SHAPE/$RES/$SWEEP"
  LOG="$LOGDIR/${SHAPE}_${SWEEP}.log"
  SESSION="mmp_${SHAPE}_${SWEEP}"
  RUNNER="$LOGDIR/${SHAPE}_${SWEEP}.run.sh"

  printf "[%2d/15] %-30s node=%-12s session=%s\n" \
    $((idx+1)) "$SHAPE/$SWEEP (but_$BUT)" "$NODE" "$SESSION"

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
    echo "  CMD: $CMD"
  else
    # Write runner script (clean quoting for tmux)
    printf '#!/bin/bash\n%s\n' "$CMD" > "$RUNNER"
    chmod +x "$RUNNER"
    # Kill any stale session, start fresh
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" "bash \"$RUNNER\" >\"$LOG\" 2>&1"
    echo "  launched tmux session: $SESSION"
  fi
  idx=$((idx+1))
done

if [[ "$DRY" != true ]]; then
  echo ""
  echo "All 15 srun jobs running inside dedicated tmux sessions."
  echo "  tmux list-sessions | grep mmp_  # see sessions"
  echo "  tmux attach -t mmp_SHAPE_SWEEP  # attach to a session"
  echo "  squeue -u $USER -o '%i %j %T %M %N' | grep mmp_"
fi

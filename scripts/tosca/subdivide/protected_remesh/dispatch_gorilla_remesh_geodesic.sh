#!/bin/bash
# dispatch_gorilla_remesh_geodesic.sh
#
# For each gorilla (shape, sweep):
#   1. srun protected_remesh (batch_remesh_one.sh) — preserves all components
#   2. Clear any stale gt_partial/ files (only gorilla5/sweep_u14 has 6 stale ones)
#   3. srun geodesic job (with --num_sources 64 --current_sources 32 and --mem=200g)
#
# All three pairs run in parallel tmux sessions so they make progress concurrently
# (remesh for each shape takes ~20-30 min; geodesic up to 20 h).
#
# Usage:
#   bash dispatch_gorilla_remesh_geodesic.sh           # launch all 3
#   bash dispatch_gorilla_remesh_geodesic.sh --dry_run # print commands only
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
WRAPPER="$ROOT/scripts/tosca/subdivide/protected_remesh/batch_remesh_one.sh"
LOGDIR="$ROOT/_mmp_logs"
mkdir -p "$LOGDIR"

PYTHON=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=GenerateData/compute_gaussian_geodesic_distances_tosca.py
DATA_ROOT=TrainData/TOSCA/processed
BASE_DATA=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture

# Remesh SLURM params (CPU-only, lightweight)
REMESH_CPUS=8
REMESH_TIME=02:00:00

# Geodesic SLURM params
GEO_CPUS=16
GEO_MEM=200g
GEO_TIME=20:00:00
NJOBS=17       # → 16 worker procs
NSRC=64
CUR_SRC=32
DIST_ARG="--max_gauss_mesh_dist_for_source 0.8"

DRY=false
[[ "${1:-}" == "--dry_run" ]] && DRY=true

GORILLAS=(
  "gorilla5|sweep_u8|3"
  "gorilla5|sweep_u14|3"
  "gorilla8|sweep_u27|3"
)

echo "============================================================"
echo "Gorilla remesh + geodesic dispatcher (dry=$DRY)"
echo "  remesh: cpus=$REMESH_CPUS time=$REMESH_TIME"
echo "  geodesic: cpus=$GEO_CPUS mem=$GEO_MEM time=$GEO_TIME"
echo "  num_sources=$NSRC current_sources=$CUR_SRC n_jobs=$NJOBS"
echo "============================================================"

for entry in "${GORILLAS[@]}"; do
  IFS='|' read -r SHAPE SWEEP BUT <<< "$entry"
  SESSION="remesh_geo_${SHAPE}_${SWEEP}"
  LOG_REMESH="$LOGDIR/${SHAPE}_${SWEEP}_remesh.log"
  LOG_GEO="$LOGDIR/${SHAPE}_${SWEEP}_geo.log"
  GAUSS_OUT="$BASE_DATA/$SHAPE/high_res_subdivide_butterfly_${BUT}/light_0/$SWEEP"
  GEO_PARTIAL_DIR="$ROOT/$GAUSS_OUT/geodesic_distance/gt_partial"

  echo ""
  echo "[$SHAPE/$SWEEP] session=$SESSION"

  # Build the inner script run inside tmux (sequential: remesh → clear → geo)
  # Using a here-doc written to a runner file to avoid quoting nightmares.
  RUNNER="$LOGDIR/${SHAPE}_${SWEEP}_gorilla_chain.sh"
  cat > "$RUNNER" << EORUNNER
#!/bin/bash
set -u
echo "=== [$(date)] Starting remesh for $SHAPE/$SWEEP ==="
srun --cpus-per-task=$REMESH_CPUS --time=$REMESH_TIME \
     --job-name=remesh_${SHAPE}_${SWEEP} \
     bash -lc "bash $WRAPPER $SHAPE $SWEEP" \
  > "$LOG_REMESH" 2>&1
echo "=== [$(date)] Remesh done. ==="

# Clear stale gt_partial files (gorilla5/u14 had 6 partial files from the
# buggy run with teeth Gaussians dropped — they are now invalid because the
# embedded mesh has changed).
if [[ -d "$GEO_PARTIAL_DIR" ]]; then
  N=\$(find "$GEO_PARTIAL_DIR" -maxdepth 1 -name '*.npz' 2>/dev/null | wc -l)
  if [[ "\$N" -gt 0 ]]; then
    echo "=== Clearing \$N stale gt_partial files for $SHAPE/$SWEEP ==="
    rm -f "$GEO_PARTIAL_DIR"/*.npz
  fi
fi

echo "=== [$(date)] Starting geodesic for $SHAPE/$SWEEP ==="
srun --cpus-per-task=$GEO_CPUS --mem=$GEO_MEM --time=$GEO_TIME \
     --job-name=mmp_${SHAPE}_${SWEEP} \
     bash -lc "
cd $ROOT
source \$(conda info --base)/etc/profile.d/conda.sh
conda activate geo_splat
$PYTHON -u $SCRIPT \\
    --gaussian_output $ROOT/$GAUSS_OUT \\
    --shape $SHAPE \\
    --data_root $DATA_ROOT \\
    --mesh_type gt \\
    --embed_gaussians \\
    --num_sources $NSRC \\
    --current_sources $CUR_SRC \\
    --geodesic_method mmp \\
    --n_jobs $NJOBS \\
    --seed 42 \\
    $DIST_ARG
" > "$LOG_GEO" 2>&1
echo "=== [$(date)] Geodesic done for $SHAPE/$SWEEP ==="
EORUNNER
  chmod +x "$RUNNER"

  echo "  remesh log : $LOG_REMESH"
  echo "  geo log    : $LOG_GEO"
  echo "  runner     : $RUNNER"

  if [[ "$DRY" == true ]]; then
    echo "  [DRY] would launch tmux session '$SESSION'"
    cat "$RUNNER"
  else
    tmux kill-session -t "$SESSION" 2>/dev/null || true
    tmux new-session -d -s "$SESSION" "bash \"$RUNNER\""
    echo "  Launched tmux session: $SESSION"
  fi
done

echo ""
echo "Monitor with:"
echo "  tmux ls | grep remesh_geo"
echo "  tail -f $LOGDIR/gorilla5_sweep_u8_remesh.log"
echo "  tail -f $LOGDIR/gorilla5_sweep_u14_geo.log"

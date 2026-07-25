#!/bin/bash
# Parallel dispatcher for fix_orphan_gaussians_in_npz.py.
#
# Phase A — Scan all non-gorilla shapes for orphan Gaussians (dry-run, fast).
# Phase B — Kill active MMP tmux sessions for affected shapes.
# Phase C — Dispatch one srun job per affected shape (parallel, CPU-only).
# Phase D — Wait for all repair jobs to finish, then relaunch MMP.
#
# Usage:
#   bash fix_orphan_dispatch.sh [--dry_run]
#
# --dry_run: runs only Phase A (scan) and prints what would happen; no files
#            are modified and no jobs are killed or launched.
set -eo pipefail

ROOT=/home/rotem.shezaf/RaDe-GS
cd "$ROOT"

PYTHON=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
FIX_SCRIPT="$ROOT/fix_orphan_gaussians_in_npz.py"
LOGDIR="$ROOT/_mmp_logs"
mkdir -p "$LOGDIR"

# Nodes to use for repair jobs (no gipdeep8 — broken).
# Repair is CPU-only and light (numpy/trimesh face-split + trimesh component).
REPAIR_NODES=(gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep13 gipdeep14
              gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep13 gipdeep14
              gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep13 gipdeep14
              gipdeep9 gipdeep10 gipdeep11 gipdeep12 gipdeep13 gipdeep14
              gipdeep9 gipdeep10)

# MMP job parameters (same as dispatch_mmp_all.sh).
MMP_NODES=(gipdeep10 gipdeep13 gipdeep14 gipdeep9 gipdeep12 gipdeep10 gipdeep13 gipdeep14 gipdeep9 gipdeep12 gipdeep10 gipdeep13 gipdeep14 gipdeep9 gipdeep12 gipdeep7 gipdeep11 gipdeep10 gipdeep13 gipdeep14 gipdeep7 gipdeep11 gipdeep13 gipdeep12 gipdeep9 gipdeep12 gipdeep14 gipdeep9)
MMP_ENTRIES=(
  "cat0|sweep_u16|3|0"
  "cat0|sweep_u17|3|1"
  "cat2|sweep_u20|3|2"
  "centaur0|sweep_u17|3|3"
  "centaur0|sweep_u8|3|4"
  "centaur1|sweep_u14|3|5"
  "centaur5|sweep_u14|3|6"
  "centaur5|sweep_u19|3|7"
  "david0|sweep_u16|3|8"
  "david0|sweep_u17|3|9"
  "dog0|sweep_u15|3|10"
  "dog0|sweep_u17|3|11"
  "gorilla5|sweep_u14|3|12"
  "gorilla5|sweep_u8|3|13"
  "gorilla8|sweep_u27|3|14"
  "horse0|sweep_u8|3|15"
  "horse10|sweep_u14|3|16"
  "horse10|sweep_u15|3|17"
  "michael0|sweep_u15|3|18"
  "michael0|sweep_u17|3|19"
  "michael16|sweep_u16|3|20"
  "michael16|sweep_u17|3|21"
  "michael2|sweep_u14|3|22"
  "michael2|sweep_u17|3|23"
  "victoria0|sweep_u15|3|24"
  "victoria2|sweep_u15_okd|3|25"
  "victoria2|sweep_u17|3|26"
  "wolf0|sweep_u8|4|27"
)
NSRC=64
NJOBS=17
CPUS=16
TIME="20:00:00"
DIST_ARG="--max_gauss_mesh_dist_for_source 0.8"
DATA_ROOT="TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
PROCESSED_ROOT="TrainData/TOSCA/processed"
SCRIPT_MMP="GenerateData/compute_gaussian_geodesic_distances_tosca.py"

DRY=false
[[ "${1:-}" == "--dry_run" ]] && DRY=true

echo "============================================================"
echo "Orphan-Gaussian repair dispatcher"
echo "  dry_run=$DRY"
echo "============================================================"

# ── Phase A: Scan ────────────────────────────────────────────────────
echo ""
echo "Phase A: scanning all shapes for orphan Gaussians …"
SCAN_OUT=$("$PYTHON" "$FIX_SCRIPT" --dry_run 2>&1)
echo "$SCAN_OUT"

# Parse [DRY ] lines: "  [DRY ] would repair …" preceded by "[check] shape/sweep"
# Strategy: collect labels from lines matching "^[check] SHAPE/SWEEP" followed
# by a [DRY ] line.
declare -a AFFECTED_SHAPES=()
declare -a AFFECTED_SWEEPS=()
_last_shape=""
_last_sweep=""
while IFS= read -r line; do
  if [[ "$line" =~ ^\[check\]\ ([^/]+)/([^\ ]+) ]]; then
    _last_shape="${BASH_REMATCH[1]}"
    _last_sweep="${BASH_REMATCH[2]}"
  elif [[ "$line" =~ \[DRY\] ]] && [[ -n "$_last_shape" ]]; then
    AFFECTED_SHAPES+=("$_last_shape")
    AFFECTED_SWEEPS+=("$_last_sweep")
    _last_shape=""
    _last_sweep=""
  fi
done <<< "$SCAN_OUT"

N_AFFECTED="${#AFFECTED_SHAPES[@]}"
echo ""
echo "Affected shapes: $N_AFFECTED"
for i in "${!AFFECTED_SHAPES[@]}"; do
  echo "  ${AFFECTED_SHAPES[$i]}/${AFFECTED_SWEEPS[$i]}"
done

if [[ "$N_AFFECTED" -eq 0 ]]; then
  echo "No shapes need repair. Exiting."
  exit 0
fi

if [[ "$DRY" == true ]]; then
  echo ""
  echo "[DRY] Would kill MMP sessions and launch repair jobs for the $N_AFFECTED shapes above."
  exit 0
fi

# ── Phase B: Kill active MMP jobs ────────────────────────────────────
echo ""
echo "Phase B: killing active MMP tmux sessions for affected shapes …"
for i in "${!AFFECTED_SHAPES[@]}"; do
  SH="${AFFECTED_SHAPES[$i]}"
  SW="${AFFECTED_SWEEPS[$i]}"
  SESSION="mmp_${SH}_${SW}"
  if tmux has-session -t "$SESSION" 2>/dev/null; then
    tmux kill-session -t "$SESSION"
    echo "  killed tmux session: $SESSION"
  else
    echo "  (no session found: $SESSION)"
  fi
done

# ── Phase C: Parallel repair jobs ────────────────────────────────────
echo ""
echo "Phase C: launching repair srun jobs …"
for i in "${!AFFECTED_SHAPES[@]}"; do
  SH="${AFFECTED_SHAPES[$i]}"
  SW="${AFFECTED_SWEEPS[$i]}"
  NODE="${REPAIR_NODES[$i]}"
  SESSION="orphan_fix_${SH}_${SW}"
  LOG="$LOGDIR/orphan_fix_${SH}_${SW}.log"
  RUNNER="$LOGDIR/orphan_fix_${SH}_${SW}.run.sh"

  INNER="cd $ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate geo_splat && \
$PYTHON -u $FIX_SCRIPT --shape $SH --sweep $SW"

  CMD="srun --nodelist=$NODE --cpus-per-task=4 --time=0:30:00 \
       --job-name=orphan_fix_${SH}_${SW} \
       bash -lc \"$INNER\""

  printf '#!/bin/bash\n%s\n' "$CMD" > "$RUNNER"
  chmod +x "$RUNNER"
  tmux kill-session -t "$SESSION" 2>/dev/null || true
  tmux new-session -d -s "$SESSION" "bash \"$RUNNER\" >\"$LOG\" 2>&1"
  echo "  launched: $SESSION  node=$NODE  log=${LOG##*/}"
done

# ── Phase D: Wait then relaunch MMP ──────────────────────────────────
echo ""
echo "Phase D: waiting for all orphan_fix_* sessions to complete …"
echo "  (check progress: tmux list-sessions | grep orphan_fix_)"
echo "  (check logs:     tail -F $LOGDIR/orphan_fix_*.log)"

while true; do
  RUNNING=$(tmux list-sessions 2>/dev/null | grep -c "orphan_fix_" || true)
  if [[ "$RUNNING" -eq 0 ]]; then
    break
  fi
  echo "  $(date '+%H:%M:%S')  $RUNNING repair session(s) still running …"
  sleep 30
done
echo "  All repair jobs done."

# Verify no errors in repair logs
echo ""
echo "Checking repair logs for errors …"
for i in "${!AFFECTED_SHAPES[@]}"; do
  SH="${AFFECTED_SHAPES[$i]}"
  SW="${AFFECTED_SWEEPS[$i]}"
  LOG="$LOGDIR/orphan_fix_${SH}_${SW}.log"
  if grep -qi "error\|traceback\|exception" "$LOG" 2>/dev/null; then
    echo "  WARN: possible error in $LOG — check before relaunching MMP!"
  elif grep -q "Result:.*repaired\|Result:.*clean" "$LOG" 2>/dev/null; then
    echo "  OK: ${SH}/${SW}"
  else
    echo "  WARN: unexpected result in $LOG — check before relaunching MMP!"
  fi
done

# Relaunch MMP for affected shapes only
echo ""
echo "Phase D: relaunching MMP geodesic jobs for repaired shapes …"
for i in "${!AFFECTED_SHAPES[@]}"; do
  SH="${AFFECTED_SHAPES[$i]}"
  SW="${AFFECTED_SWEEPS[$i]}"

  # Find this shape in MMP_ENTRIES to get butterfly number and node index
  BUT="3"
  NODE_IDX=-1
  for entry in "${MMP_ENTRIES[@]}"; do
    IFS='|' read -r E_SHAPE E_SWEEP E_BUT E_IDX <<< "$entry"
    if [[ "$E_SHAPE" == "$SH" && "$E_SWEEP" == "$SW" ]]; then
      BUT="$E_BUT"
      NODE_IDX="$E_IDX"
      break
    fi
  done

  if [[ "$NODE_IDX" -eq -1 ]]; then
    echo "  WARN: could not find $SH/$SW in MMP_ENTRIES — skipping relaunch"
    continue
  fi

  NODE="${MMP_NODES[$NODE_IDX]}"
  RES="high_res_subdivide_butterfly_${BUT}/light_0"
  GAUSS_OUT="$DATA_ROOT/$SH/$RES/$SW"
  SESSION="mmp_${SH}_${SW}"
  LOG="$LOGDIR/${SH}_${SW}.log"
  RUNNER="$LOGDIR/${SH}_${SW}.run.sh"

  INNER="cd $ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate geo_splat && \
$PYTHON -u $SCRIPT_MMP \
    --gaussian_output $GAUSS_OUT \
    --shape $SH \
    --data_root $PROCESSED_ROOT \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources $NSRC \
    --geodesic_method mmp \
    --n_jobs $NJOBS \
    --seed 42 \
    $DIST_ARG"

  CMD="srun --nodelist=$NODE --cpus-per-task=$CPUS --time=$TIME \
       --job-name=mmp_${SH}_${SW} \
       bash -lc \"$INNER\""

  printf '#!/bin/bash\n%s\n' "$CMD" > "$RUNNER"
  chmod +x "$RUNNER"
  tmux kill-session -t "$SESSION" 2>/dev/null || true
  tmux new-session -d -s "$SESSION" "bash \"$RUNNER\" >\"$LOG\" 2>&1"
  echo "  relaunched MMP: $SESSION  node=$NODE"
done

echo ""
echo "Done. All repaired shapes have new MMP jobs running."
echo "  Monitor: tmux list-sessions | grep mmp_"
echo "  Logs:    tail -F $LOGDIR/*.log"

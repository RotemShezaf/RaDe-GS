#!/bin/bash
# Background MMP job monitor — logs every 10 min until all 28 jobs done or failed.
# Run inside tmux: tmux new-session -d -s mmp_monitor 'bash _monitor_mmp.sh'
# Tail log: tail -f _mmp_monitor.log

LOGFILE=/home/rotem.shezaf/RaDe-GS/_mmp_monitor.log
MMPLOG_DIR=/home/rotem.shezaf/RaDe-GS/_mmp_logs
INTERVAL=600   # 10 min

ALL_SHAPES=(
  cat0_sweep_u16 cat0_sweep_u17 cat2_sweep_u20
  centaur0_sweep_u17 centaur0_sweep_u8 centaur1_sweep_u14 centaur5_sweep_u14 centaur5_sweep_u19
  david0_sweep_u16 david0_sweep_u17
  dog0_sweep_u15 dog0_sweep_u17
  gorilla5_sweep_u14 gorilla5_sweep_u8 gorilla8_sweep_u27
  horse0_sweep_u8 horse10_sweep_u14 horse10_sweep_u15
  michael0_sweep_u15 michael0_sweep_u17 michael16_sweep_u16 michael16_sweep_u17 michael2_sweep_u14 michael2_sweep_u17
  victoria0_sweep_u15 victoria2_sweep_u15_okd victoria2_sweep_u17
  wolf0_sweep_u8
)

log() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$LOGFILE"; }

log "====== MMP MONITOR STARTED (28 shapes) ======"

while true; do
  log ""
  log "──────── CHECK ────────"

  # Queue snapshot
  RUNNING=$(squeue -u "$USER" -o "%j %T" 2>/dev/null | awk '$2=="RUNNING"' | wc -l)
  PENDING=$(squeue -u "$USER" -o "%j %T" 2>/dev/null | awk '$2=="PENDING"' | wc -l)
  log "SLURM: running=$RUNNING  pending=$PENDING"

  # List currently queued mmp jobs
  squeue -u "$USER" -o "%i %j %T %M %N" 2>/dev/null | grep mmp_ | while read line; do
    log "  $line"
  done

  # Count shapes done (have a gt_geodesic.npz in the output folder)
  BASE=/home/rotem.shezaf/RaDe-GS/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture
  DONE=0; FAIL_SHAPES=()
  for key in "${ALL_SHAPES[@]}"; do
    shape="${key%%_sweep_*}"
    sweep="${key#*_}"
    # handle victoria2_sweep_u15_okd
    npz_path=$(find "$BASE/$shape" -path "*/$sweep/geodesic_distance/gt_geodesic.npz" 2>/dev/null | head -1)
    [[ -n "$npz_path" ]] && DONE=$((DONE+1))
  done
  log "Completed (gt_geodesic.npz present): $DONE / 28"

  # Scan logs for recent errors
  log "Scanning logs for errors..."
  for key in "${ALL_SHAPES[@]}"; do
    logf="$MMPLOG_DIR/${key}.log"
    [[ ! -f "$logf" ]] && continue
    # check last 50 lines for Traceback or Error
    if tail -50 "$logf" | grep -qiE "traceback|error:|failed|exception"; then
      last_err=$(tail -50 "$logf" | grep -iE "traceback|error:|failed|exception" | tail -3)
      log "  !! $key: $last_err"
    fi
  done

  # Show tail of any log that had recent activity (modified < 5 min)
  ACTIVE_LOGS=$(find "$MMPLOG_DIR" -name "*.log" -newer /tmp/mmp_monitor_stamp 2>/dev/null | head -5)
  touch /tmp/mmp_monitor_stamp
  for lf in $ACTIVE_LOGS; do
    shape=$(basename "$lf" .log)
    progress=$(grep -oE "Batch [0-9]+/[0-9]+|source [0-9]+/[0-9]+|Progress: [0-9.]+" "$lf" 2>/dev/null | tail -1)
    [[ -n "$progress" ]] && log "  $shape: $progress"
  done

  # Stop if all done
  if [[ $DONE -eq 28 ]]; then
    log "====== ALL 28 SHAPES COMPLETE ======"
    break
  fi

  # Stop if queue is empty and not all done (something failed)
  TOTAL_MMP=$(squeue -u "$USER" -o "%j" 2>/dev/null | grep -c mmp_)
  if [[ $TOTAL_MMP -eq 0 && $DONE -lt 28 ]]; then
    log "!!! Queue empty but only $DONE/28 done — check for failures !!!"
    break
  fi

  sleep $INTERVAL
done

log "====== MONITOR DONE ======"

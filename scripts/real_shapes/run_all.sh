#!/usr/bin/env bash
# run_all.sh — the whole FAUST_r + SMAL_r build in three phases, sized from the free CPUs at the
# start of each phase (`snode`); see run_shape.sh for the steps. Run inside tmux:
#   tmux new-session -d -s real_shapes "bash scripts/real_shapes/run_all.sh 2>&1 | tee -a TrainData/_real_shapes_run.log"
#   phase A  steps 1-2 (level 0, ladder + sources)   2 CPUs per shape   single-thread, ~6 GB
#   phase B  steps 3-4 (exact distances, finalize)  16 CPUs per shape   ~49 GB
#   phase C  steps 5-7 (validation, log ladder)      2 CPUs per shape
# Resumable: rerun the same command. EXCLUDE="nodeA nodeB" leaves nodes out; RESERVE CPUs stay free per node.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
EXCLUDE="${EXCLUDE:-none}"; RESERVE="${RESERVE:-4}"; DATASETS="${DATASETS:-SMAL_r FAUST_r}"
slots() {   # $1 = CPUs per job, $2 = max jobs per node, $3 = max jobs on gipdeep6 (128 GB) -> "node:k node:k ..."
  TERM=dumb snode 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | awk -v c="$1" -v cap="$2" -v g6="$3" -v ex="$EXCLUDE" -v r="$RESERVE" '
    $1 ~ /^gipdeep/ { n=$1; if (index(" " ex " ", " " n " ")) next;
      for (i=1;i<=NF;i++) if ($i=="Free:") { f=$(i+1); break }
      k=int((f-r)/c); if (n=="gipdeep6" && k>g6) k=g6; if (k>cap) k=cap; if (k>0) printf "%s:%d ", n, k }'
}
phase() {   # $1 name, $2 upto, $3 cpus, $4 max jobs per node, $5 max jobs on gipdeep6 (memory: A ~6 GB, B ~49 GB, C ~13 GB per job)
  local s ds
  for ds in $DATASETS; do      # one dataset after the other: the slots are the free CPUs right now
    s="$(slots "$3" "$4" "$5")"
    echo "===== [$(date '+%F %T')] phase $1 $ds (upto=$2, $3 CPUs per shape) slots: $s"
    [ -n "$s" ] || { echo "no free CPUs: stopping"; exit 1; }
    bash scripts/real_shapes/run_pipeline.sh --dataset "$ds" --node_slots "$s" --cpus "$3" --upto "$2"
  done
}
phase A stage 2 "${CAP_A:-16}" 16
phase B finalize 16 "${CAP_B:-4}" 2
phase C all 2 "${CAP_C:-16}" 7      # 14 validators x 13 GB OOM-killed on gipdeep6 (SMAL_r) / had to be stopped by hand (FAUST_r)
echo "===== [$(date '+%F %T')] RUN_ALL_DONE"
for ds in $DATASETS; do echo "$ds: $(grep -l '"ok": true' TrainData/$ds/_status/*.json 2>/dev/null | wc -l) of $(wc -l < TrainData/$ds/shapes.txt) shapes ok"; done

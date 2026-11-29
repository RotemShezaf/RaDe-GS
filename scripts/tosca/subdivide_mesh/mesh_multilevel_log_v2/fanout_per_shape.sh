#!/bin/bash
# fanout_per_shape.sh — run ONE CPU srun per shape, at most <slots> at a time, round-robin
# over nodes (plans/plan_must_run_2026-11-25.md). `{}` in the command is the shape name.
#   bash .../fanout_per_shape.sh --shapes list.txt --node_slots "gipdeep9:8 gipdeep13:6" \
#        --cpus 4 --log_dir <dir> --tag validate -- python script.py --shape {} --root R
# Runs in the foreground until every job has ended (start it inside tmux or with nohup).
# A shape whose <log_dir>/<tag>__<shape>.ok marker exists is skipped (resumable).
set -o pipefail
SHAPES=""; SLOTS=""; CPUS=2; LOG_DIR=""; TAG="job"; TIME="06:00:00"
while [[ $# -gt 0 ]]; do case "$1" in
  --shapes) SHAPES="$2"; shift 2;; --node_slots) SLOTS="$2"; shift 2;; --cpus) CPUS="$2"; shift 2;;
  --log_dir) LOG_DIR="$2"; shift 2;; --tag) TAG="$2"; shift 2;; --time) TIME="$2"; shift 2;;
  --) shift; break;; *) echo "Unknown option: $1"; exit 1;; esac; done
[ -f "$SHAPES" ] && [ -n "$SLOTS" ] && [ -n "$LOG_DIR" ] && [ $# -gt 0 ] || { echo "usage: see header" >&2; exit 2; }
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"; cd "$ROOT"
mkdir -p "$LOG_DIR"
NODES=(); for s in $SLOTS; do n="${s%%:*}"; k="${s##*:}"; for ((i=0;i<k;i++)); do NODES+=("$n"); done; done
MAXPAR=${#NODES[@]}; i=0
CMD_TEMPLATE="$*"
while read -r shape _; do
  [[ -z "$shape" || "$shape" == \#* ]] && continue
  [ -f "$LOG_DIR/${TAG}__${shape}.ok" ] && continue
  node="${NODES[$((i % MAXPAR))]}"; i=$((i+1))
  cmd="${CMD_TEMPLATE//\{\}/$shape}"
  ( srun --nodelist="$node" --cpus-per-task="$CPUS" --time="$TIME" --job-name="${TAG}_${shape}" \
      bash -c "cd $ROOT && source ~/miniconda3/etc/profile.d/conda.sh && conda activate geo_splat && $cmd" \
      < /dev/null > "$LOG_DIR/${TAG}__${shape}.log" 2>&1 && touch "$LOG_DIR/${TAG}__${shape}.ok" ) &
  # `< /dev/null` matters: srun otherwise reads the rest of the shape list from the loop's stdin
  while [[ $(jobs -rp | wc -l) -ge $MAXPAR ]]; do sleep 3; done
done < "$SHAPES"
wait
echo "FANOUT_DONE $TAG: $(ls "$LOG_DIR"/${TAG}__*.ok 2>/dev/null | wc -l) ok of $(grep -cv '^\s*\(#\|$\)' "$SHAPES") shapes" | tee "$LOG_DIR/_${TAG}_DONE"

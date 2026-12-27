#!/usr/bin/env bash
# run_pipeline.sh — build FAUST_r / SMAL_r "exactly like tosca_log_v2": one CPU srun per shape
# (scripts/real_shapes/run_shape.sh), a fixed number of shapes at a time per node. Resumable:
# shapes whose _status/<shape>.json says ok are skipped; a rerun continues the others.
#   bash scripts/real_shapes/run_pipeline.sh --dataset FAUST_r \
#        --node_slots "gipdeep9:4 gipdeep11:3 gipdeep12:4" [--cpus 16] [--upto all|stage|finalize] [--shapes file] [--dry_run]
# Run it inside tmux (it waits for all jobs). Logs: TrainData/<dataset>/_logs/shape/<shape>.log
set -uo pipefail
DS=""; SLOTS=""; CPUS=16; CHUNK=2; SHAPES=""; DRY=false; TIME="08:00:00"; UPTO=all
while [[ $# -gt 0 ]]; do case "$1" in
  --dataset) DS="$2"; shift 2;; --node_slots) SLOTS="$2"; shift 2;; --cpus) CPUS="$2"; shift 2;;
  --chunk) CHUNK="$2"; shift 2;; --shapes) SHAPES="$2"; shift 2;; --time) TIME="$2"; shift 2;;
  --upto) UPTO="$2"; shift 2;; --dry_run) DRY=true; shift;; *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
[ -n "$DS" ] && [ -n "$SLOTS" ] || { echo "--dataset and --node_slots are required" >&2; exit 2; }
D="TrainData/$DS"; SHAPES="${SHAPES:-$D/shapes.txt}"; LOGS="$D/_logs/shape"; mkdir -p "$LOGS" "$D/_status"
PY="$HOME/miniconda3/envs/geo_splat/bin/python"
mapfile -t ALL < <(grep -v '^\s*#' "$SHAPES" | awk 'NF{print $1}')
TODO=(); for s in "${ALL[@]}"; do
  "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$D/_status/$s.json')).get('ok') else 1)" 2>/dev/null || TODO+=("$s"); done
echo "$DS: ${#ALL[@]} shapes, ${#TODO[@]} to do"
QUEUE=$(mktemp); printf '%s\n' "${TODO[@]}" > "$QUEUE"; LOCK="$QUEUE.lock"
worker() {   # one slot on one node: take the next shape until the queue is empty
  local node="$1" s
  while :; do
    s=$( flock "$LOCK" bash -c "head -n1 '$QUEUE'; sed -i 1d '$QUEUE'" )
    [ -n "$s" ] || break
    if $DRY; then echo "[dry] $node <- $s"; continue; fi
    srun --nodelist="$node" --cpus-per-task="$CPUS" --time="$TIME" --job-name="rs_$s" \
      bash scripts/real_shapes/run_shape.sh "$DS" "$s" "$CPUS" "$CHUNK" "$UPTO" >> "$LOGS/$s.log" 2>&1 < /dev/null
    echo "[$(date +%H:%M:%S)] $node finished $s (exit $?)"
  done
}
for slot in $SLOTS; do n="${slot%%:*}"; k="${slot##*:}"; for ((i=0;i<k;i++)); do worker "$n" & done; done
wait; rm -f "$QUEUE" "$LOCK"
$DRY || { nok=$(grep -l '"ok": true' "$D"/_status/*.json 2>/dev/null | wc -l); echo "PIPELINE_DONE $DS: $nok of ${#ALL[@]} shapes ok"; }

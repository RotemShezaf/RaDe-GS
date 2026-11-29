#!/bin/bash
# build_log_ladder_v2_fanout.sh — build the log ladder for a list of shapes, one CPU srun per
# chunk of shapes (plans/plan_must_run_2026-11-25.md, Phase B). Resumable (--skip_existing).
#   bash scripts/tosca/subdivide_mesh/build_log_ladder_v2_fanout.sh \
#       --shapes <list.txt> --node_slots "gipdeep9:6 gipdeep13:5 gipdeep7:3" [--dry_run]
# Logs: TrainData/TOSCA/mesh_multilevel_log_v2/_build_logs/chunk_<i>.log
set -eo pipefail
SHAPES=""; SLOTS="gipdeep9:6 gipdeep13:5 gipdeep7:3"; DRY=false
while [[ $# -gt 0 ]]; do case "$1" in
  --shapes) SHAPES="$2"; shift 2;; --node_slots) SLOTS="$2"; shift 2;; --dry_run) DRY=true; shift;;
  *) echo "Unknown option: $1"; exit 1;; esac; done
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
[ -f "$SHAPES" ] || { echo "--shapes <file> required" >&2; exit 2; }
LOGS=TrainData/TOSCA/mesh_multilevel_log_v2/_build_logs; mkdir -p "$LOGS"
NODES=(); for s in $SLOTS; do n="${s%%:*}"; k="${s##*:}"; for ((i=0;i<k;i++)); do NODES+=("$n"); done; done
N=${#NODES[@]}
mapfile -t ALL < <(grep -v '^\s*#' "$SHAPES" | awk 'NF{print $1}')
echo "${#ALL[@]} shapes in $N chunks"
for ((c=0;c<N;c++)); do
  f="$LOGS/chunk_$c.txt"; : > "$f"
  for ((i=c;i<${#ALL[@]};i+=N)); do echo "${ALL[$i]}" >> "$f"; done
  cmd="srun --nodelist=${NODES[$c]} --cpus-per-task=2 --time=06:00:00 --job-name=logladder_$c bash -c 'cd $ROOT && source ~/miniconda3/etc/profile.d/conda.sh && conda activate geo_splat && python scripts/tosca/subdivide_mesh/build_log_ladder_v2.py --shapes_list $f --skip_existing'"
  if $DRY; then echo "[dry] $cmd"; else nohup bash -c "$cmd" > "$LOGS/chunk_$c.log" 2>&1 & fi
done
$DRY || echo "launched $N srun jobs; logs in $LOGS"

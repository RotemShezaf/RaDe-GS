#!/usr/bin/env bash
# watchdog.sh — keeps the two Figure-5 chains of a real-shape dataset alive across host preemptions
# (plans/plan_smal_log_v2_fig5_2026-12-23.md; lesson of the E1–E3 run: a session-bound watcher dies
# with the session, so run THIS in tmux). Every INTERVAL seconds, per chain:
#   CHAIN DONE in the chain log            -> nothing
#   host job RUNNING                       -> nothing (the chain runs inside it)
#   host job gone                          -> reopen a host (open_gpu_host.sh, highest-numbered node with a
#                                             free GPU) and relaunch the chain: --skip_train if the training
#                                             had finished, else --resume (from last_model.pth, --save_last)
#   tmux new-session -d -s smal_watchdog "bash scripts/real_shapes/log_v2_experiment/watchdog.sh SMAL_r"
set -uo pipefail
DS="$1"; INTERVAL="${2:-600}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
case "$DS" in SMAL_r) PREFIX=smal;; FAUST_r) PREFIX=faust;; *) echo "dataset?"; exit 2;; esac
DLOW="$(echo "$DS" | tr A-Z a-z)"; HL=geodesic_propagation/eval_propagation_debug/_logs_real_shapes
WLOG="$HL/watchdog_${DLOW}.log"; mkdir -p "$HL"
declare -A HOST=([geo_ring4]=${PREFIX}_host_a [deep_ring3_f32c]=${PREFIX}_host_b)
declare -A EXTRA=([geo_ring4]="" [deep_ring3_f32c]="--no_floor_too")
say() { echo "[$(date '+%F %T')] $*" | tee -a "$WLOG"; }
free_gpu_node() {   # highest-numbered gipdeep node (partition all; not 14) with a free GPU and >= 34 free CPUs
  TERM=dumb snode 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | awk '$1 ~ /^gipdeep([1-9]|1[0-3])$/ {
    for (i=1;i<=NF;i++) if ($i=="Free:") { if (!c) c=$(i+1); else g=$(i+1) }
    if (c>=34 && g>=1) print $1; c=""; g="" }' | sort -t p -k 3 -n | tail -1
}
say "watchdog start $DS interval ${INTERVAL}s"
while :; do
  alldone=1
  for model in geo_ring4 deep_ring3_f32c; do
    name="${PREFIX}_log_v2_k4_${model}"; clog="$HL/chain_${name}.log"; host="${HOST[$model]}"
    grep -q "CHAIN DONE" "$clog" 2>/dev/null && continue
    alldone=0
    st=$(squeue -u "$USER" -h -n "$host" -o %T | head -1)
    [ "$st" = RUNNING ] && continue
    [ -n "$st" ] && { say "$host is $st — waiting"; continue; }
    node=$(free_gpu_node); [ -n "$node" ] || { say "$name: host gone, no node with a free GPU + 34 CPUs; retry later"; continue; }
    say "$name: host $host gone — reopening on $node"
    if ! bash scripts/real_shapes/log_v2_experiment/open_gpu_host.sh "$host" "$node" 34 >> "$WLOG" 2>&1; then say "$name: could not open a host"; continue; fi
    if grep -q "training finished" "$clog" 2>/dev/null || grep -q "Training complete\|TRAINING COMPLETE" "checkpoints/$DLOW/mesh_multilevel_log_v2/$name/train.log" 2>/dev/null; then mode="--skip_train"; else mode="--resume"; fi
    [ -f "$clog" ] && mv "$clog" "$clog.$(date +%Y%m%d_%H%M%S).lost"
    tmux send-keys -t "$host" "nohup bash scripts/real_shapes/log_v2_experiment/train_and_eval_chain.sh --dataset $DS --model $model --workers 30 --eval_parallel 6 $mode ${EXTRA[$model]} > /dev/null 2>&1 &" C-m
    say "$name: relaunched ($mode ${EXTRA[$model]}) in $host on $node"
  done
  [ "$alldone" = 1 ] && { say "both chains DONE — watchdog exits"; exit 0; }
  sleep "$INTERVAL"
done

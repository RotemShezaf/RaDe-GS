#!/usr/bin/env bash
# after_patches_launch.sh — the steps between "patch generation dispatched" and "trainings running",
# for a real-shape Figure-5 replication (plans/plan_faust_log_v2_fig5_2026-12-25.md). Run it in tmux so it
# survives the Claude session:
#   tmux new-session -d -s faust_launcher "bash scripts/real_shapes/log_v2_experiment/after_patches_launch.sh FAUST_r 97 154"
# Steps (each logged to geodesic_propagation/eval_propagation_debug/_logs_real_shapes/launcher_<d>.log):
#   1. wait for <patches>/_logs/_COMBINE_DONE (abort on _ABORT / a failed combine)
#   2. check_all_patches.py (rows == allocation, float64, finite sample, first part identical) — abort if not all True
#   3. model caps = p99.9 of the VALID-neighbour count on the merged files (_valid_count_stats.py, 600k rows/ring)
#      -> make_dataset_configs.py --model R3 R4 --model_measured   (the trainers read the regenerated config)
#   4. two 1-GPU hosts on the highest-numbered nodes with a free GPU and >= 34 free CPUs (open_gpu_host.sh;
#      two different nodes unless one node has >= 2 free GPUs, >= 68 free CPUs and >= 250 GB RAM), retried every 10 min
#   5. the two chains (ours geo_ring4 on host a; Huberman deep_ring3_f32c --no_floor_too on host b), 30 loader workers
#   6. the watchdog (tmux <prefix>_watchdog) that reopens hosts after a preemption
# --dry: print the decisions of steps 2-4 that can be taken now, start nothing.
set -uo pipefail
DS="${1:?dataset (SMAL_r|FAUST_r)}"; SAVED3="${2:?saved cap ring 3}"; SAVED4="${3:?saved cap ring 4}"; DRY="${4:-}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
case "$DS" in SMAL_r) PREFIX=smal;; FAUST_r) PREFIX=faust;; *) echo "dataset?"; exit 2;; esac
DLOW="$(echo "$DS" | tr A-Z a-z)"; NAME="${PREFIX}_log_v2_k4"
PATCHES="TrainData/datasets/gaussian_patches/$NAME"; PLOG="$PATCHES/_logs"
CFG="DataSets/configs/$DLOW/mesh_multilevel_log_v2_k4"; ITERS="$CFG/gaussian_sources/proportional_iters.json"
HL=geodesic_propagation/eval_propagation_debug/_logs_real_shapes; mkdir -p "$HL"; LOG="$HL/launcher_${DLOW}.log"
say() { echo "[$(date '+%F %T')] $*" | tee -a "$LOG"; }
die() { say "ABORT: $*"; exit 1; }

# highest-numbered gipdeep nodes (partition all; not 14) with a free GPU and >= 34 free CPUs: "node freecpus freegpus"
free_nodes() {
  TERM=dumb snode 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | awk '$1 ~ /^gipdeep([1-9]|1[0-3])$/ {
    c=""; g=""; for (i=1;i<=NF;i++) if ($i=="Free:") { if (c=="") c=$(i+1); else g=$(i+1) }
    if (c>=34 && g>=1) print $1, c, g }' | sort -t p -k 3 -n -r
}
node_mem_gb() { sinfo -h -N -n "$1" -o '%m' | head -1 | awk '{printf "%d", $1/1024}'; }
pick_two() {   # prints "nodeA nodeB" or nothing
  local lines; lines=$(free_nodes); [ -n "$lines" ] || return 1
  local a; a=$(echo "$lines" | head -1 | awk '{print $1}')
  local b; b=$(echo "$lines" | awk 'NR>1{print $1}' | head -1)
  if [ -z "$b" ]; then
    local c g m; read -r _ c g <<< "$(echo "$lines" | head -1)"; m=$(node_mem_gb "$a")
    if [ "$g" -ge 2 ] && [ "$c" -ge 68 ] && [ "${m:-0}" -ge 250 ]; then b="$a"; else return 1; fi
  fi
  echo "$a $b"
}

if [ "$DRY" = "--dry" ]; then
  say "DRY: dataset $DS, patches $PATCHES, saved caps $SAVED3/$SAVED4, iters $ITERS"
  say "DRY: combine marker present: $([ -f $PLOG/_COMBINE_DONE ] && echo yes || echo no)"
  say "DRY: candidate hosts now: $(pick_two || echo none) | free nodes: $(free_nodes | tr '\n' ';')"
  exit 0
fi

say "launcher start: $DS saved caps $SAVED3/$SAVED4"
# 1. wait for the merge
while :; do
  [ -f "$PLOG/_ABORT" ] && die "patch generation aborted ($PLOG/_ABORT)"
  grep -q 'combine FAILED' "$PLOG/_combine.log" 2>/dev/null && die "combine FAILED (see $PLOG/_combine.log)"
  [ -f "$PLOG/_COMBINE_DONE" ] && break
  sleep 60
done
say "merge done: $(ls $PATCHES/all/)"

# 2. verify the merged files
CHK="$PLOG/check_all_patches.log"
srun --mem=16G --cpus-per-task=2 --time=01:00:00 --job-name=${PREFIX}_chk \
  $PY scripts/real_shapes/log_v2_experiment/check_all_patches.py "$PATCHES" "$SAVED3" "$SAVED4" "$ITERS" > "$CHK" 2>&1
cat "$CHK" | tee -a "$LOG"
n_ok=$(grep -c 'ok_shape=True finite_sample=True tail_nonzero=True first_part_match=True' "$CHK")
[ "$n_ok" -eq 2 ] || die "check_all_patches: $n_ok of 2 rings OK (Suspicious Data Policy — stop)"

# 3. model caps from the valid-neighbour count
VC="$PLOG/valid_count_stats.json"
srun --mem=16G --cpus-per-task=2 --time=02:00:00 --job-name=${PREFIX}_vc \
  $PY scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/_valid_count_stats.py --root "$PATCHES" \
  --caps "3:$SAVED3,4:$SAVED4" --blocks 400 --block_rows 1500 --out "$VC" > "$PLOG/valid_count_stats.log" 2>&1 \
  || die "valid-count statistics failed (see $PLOG/valid_count_stats.log)"
read -r M3 M4 <<< "$($PY -c "import json;d=json.load(open('$VC'))['per_ring'];print(d['3']['p99.9'], d['4']['p99.9'])")"
[ -n "${M3:-}" ] && [ -n "${M4:-}" ] || die "could not read the model caps from $VC"
say "model caps (p99.9 valid): ring 3 = $M3, ring 4 = $M4 (max valid $($PY -c "import json;d=json.load(open('$VC'))['per_ring'];print(d['3']['max'], '/', d['4']['max'])"))"
$PY scripts/real_shapes/log_v2_experiment/make_dataset_configs.py --dataset "$DS" --saved "$SAVED3" "$SAVED4" --model "$M3" "$M4" --model_measured 2>&1 | tee -a "$LOG"
grep -q "model caps = \[$M3, $M4\] (measured on this dataset)" "$CFG/combined_${NAME}.yaml" || die "config not regenerated"

# 4. hosts
while :; do
  pair=$(pick_two) && break
  say "no pair of nodes with a free GPU + 34 CPUs (free: $(free_nodes | tr '\n' ';')) — retry in 10 min"; sleep 600
done
read -r NA NB <<< "$pair"; say "hosts: ${PREFIX}_host_a -> $NA, ${PREFIX}_host_b -> $NB"
bash scripts/real_shapes/log_v2_experiment/open_gpu_host.sh ${PREFIX}_host_a "$NA" 34 2>&1 | tee -a "$LOG" || die "host a did not open"
bash scripts/real_shapes/log_v2_experiment/open_gpu_host.sh ${PREFIX}_host_b "$NB" 34 2>&1 | tee -a "$LOG" || die "host b did not open"
squeue -u "$USER" -h -n ${PREFIX}_host_a -o %T | grep -q RUNNING || die "host a not RUNNING"
squeue -u "$USER" -h -n ${PREFIX}_host_b -o %T | grep -q RUNNING || die "host b not RUNNING"

# 5. chains
tmux send-keys -t ${PREFIX}_host_a "nohup bash scripts/real_shapes/log_v2_experiment/train_and_eval_chain.sh --dataset $DS --model geo_ring4 --workers 30 --eval_parallel 6 > /dev/null 2>&1 &" C-m
tmux send-keys -t ${PREFIX}_host_b "nohup bash scripts/real_shapes/log_v2_experiment/train_and_eval_chain.sh --dataset $DS --model deep_ring3_f32c --workers 30 --eval_parallel 6 --no_floor_too > /dev/null 2>&1 &" C-m
say "chains launched (ours on $NA, Huberman on $NB); logs $HL/chain_${NAME}_{geo_ring4,deep_ring3_f32c}.log"

# 6. watchdog
tmux kill-session -t ${PREFIX}_watchdog 2>/dev/null
tmux new-session -d -s ${PREFIX}_watchdog "bash scripts/real_shapes/log_v2_experiment/watchdog.sh $DS 600"
say "watchdog started (tmux ${PREFIX}_watchdog). launcher done."

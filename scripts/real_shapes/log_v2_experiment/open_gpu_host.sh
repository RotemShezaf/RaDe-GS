#!/usr/bin/env bash
# open_gpu_host.sh — one 1-GPU "host" allocation in a detached tmux session, the pattern of the
# geodesic-experiment-run skill (exp_hosts.host_command) and of scripts/CLAUDE.md: trainings and
# evaluation fleets are then started INSIDE it with `nohup … &` (tmux send-keys). Tests that the
# repository and the conda env are reachable on the node before reporting success.
#   bash scripts/real_shapes/log_v2_experiment/open_gpu_host.sh <session> <node> [cpus=34] [time=5-00:00:00]
# Respects the account limit (4 GPUs): refuses when 4 GPU jobs are already held.
set -uo pipefail
S="$1"; NODE="$2"; CPUS="${3:-34}"; TIME="${4:-5-00:00:00}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"; cd "$ROOT"
held=$(squeue -u "$USER" -h -o "%b" | grep -c "gpu")
[ "$held" -lt 4 ] || { echo "REFUSED: $held GPU jobs already held (limit 4)"; exit 1; }
tmux has-session -t "$S" 2>/dev/null && { echo "session $S exists"; tmux kill-session -t "$S"; }
tmux new-session -d -s "$S" "srun --nodelist=$NODE --gres=gpu:1 --cpus-per-task=$CPUS --time=$TIME --job-name=$S --pty bash -l"
for i in $(seq 1 60); do st=$(squeue -u "$USER" -h -n "$S" -o "%T" | head -1); [ "$st" = RUNNING ] && break; sleep 4; done
[ "$st" = RUNNING ] || { echo "host $S not running after 4 min (state '${st:-none}')"; exit 1; }
sleep 5
tmux send-keys -t "$S" "cd $ROOT && source ~/miniconda3/etc/profile.d/conda.sh && conda activate geo_splat && nvidia-smi -L > $ROOT/geodesic_propagation/eval_propagation_debug/_logs_real_shapes/_host_${S}.txt 2>&1 && python -c 'import torch;print(torch.cuda.is_available())' >> $ROOT/geodesic_propagation/eval_propagation_debug/_logs_real_shapes/_host_${S}.txt" C-m
mkdir -p geodesic_propagation/eval_propagation_debug/_logs_real_shapes
for i in $(seq 1 30); do grep -q "True" geodesic_propagation/eval_propagation_debug/_logs_real_shapes/_host_${S}.txt 2>/dev/null && break; sleep 4; done
echo "host $S on $NODE: $(squeue -u $USER -h -n $S -o '%i %T %b') :: $(cat geodesic_propagation/eval_propagation_debug/_logs_real_shapes/_host_${S}.txt 2>/dev/null | tr '\n' ' ')"

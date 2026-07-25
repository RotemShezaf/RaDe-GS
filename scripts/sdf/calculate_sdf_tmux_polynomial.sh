#!/bin/bash
#
# tmux launcher for calculate_sdf_polynomial_all.sh on a SLURM GPU node.
# Wraps scripts/sdf/calculate_sdf_polynomial_all.sh inside an srun-allocated
# bash, attached to a long-lived tmux session.
#
# USAGE:
#   bash scripts/sdf/calculate_sdf_tmux_polynomial.sh [options]
#
# OPTIONS:
#   --node NAME          SLURM node to allocate (default: gipdeep10)
#   --gpus N             GPUs to request (default: 1)
#   --cpus N             CPUs to request (default: 10)
#   --time HH:MM:SS      Wall time limit (default: 12:00:00)
#   --session NAME       tmux session name (default: polynomial_sdf)
#   --conda_env NAME     Conda env to activate (default: geo_splat)
#   --surfaces LIST      Forwarded to calculate_sdf_polynomial_all.sh
#   --textures LIST      Forwarded to calculate_sdf_polynomial_all.sh
#   --levels LIST        Forwarded to calculate_sdf_polynomial_all.sh
#   --outputs LIST       Forwarded to calculate_sdf_polynomial_all.sh
#   --light_ids LIST     Forwarded to calculate_sdf_polynomial_all.sh
#   --max_parallel N     Forwarded to calculate_sdf_polynomial_all.sh
#   --extra ARGS         Extra args forwarded verbatim to calculate_sdf_polynomial_all.sh
#   --dry_run            Print commands without executing

set -e

NODE="gipdeep8"
GPUS=4
CPUS=10
TIME="12:00:00"
SESSION_NAME="polynomial_sdf"
CONDA_ENV="geo_splat"
SURFACES=""
TEXTURES=""
LEVELS=""
OUTPUTS=""
LIGHT_IDS=""
MAX_PARALLEL=""
EXTRA=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)         NODE="$2";         shift 2 ;;
        --gpus)         GPUS="$2";         shift 2 ;;
        --cpus)         CPUS="$2";         shift 2 ;;
        --time)         TIME="$2";         shift 2 ;;
        --session)      SESSION_NAME="$2"; shift 2 ;;
        --conda_env)    CONDA_ENV="$2";    shift 2 ;;
        --surfaces)     SURFACES="$2";     shift 2 ;;
        --textures)     TEXTURES="$2";     shift 2 ;;
        --levels)       LEVELS="$2";       shift 2 ;;
        --outputs)      OUTPUTS="$2";      shift 2 ;;
        --light_ids)    LIGHT_IDS="$2";    shift 2 ;;
        --max_parallel) MAX_PARALLEL="$2"; shift 2 ;;
        --extra)        EXTRA="$2";        shift 2 ;;
        --dry_run)      DRY_RUN=true;      shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

INNER_ARGS=""
[ -n "$SURFACES"     ] && INNER_ARGS="$INNER_ARGS --surfaces $SURFACES"
[ -n "$TEXTURES"     ] && INNER_ARGS="$INNER_ARGS --textures $TEXTURES"
[ -n "$LEVELS"       ] && INNER_ARGS="$INNER_ARGS --levels $LEVELS"
[ -n "$OUTPUTS"      ] && INNER_ARGS="$INNER_ARGS --outputs $OUTPUTS"
[ -n "$LIGHT_IDS"    ] && INNER_ARGS="$INNER_ARGS --light_ids $LIGHT_IDS"
[ -n "$MAX_PARALLEL" ] && INNER_ARGS="$INNER_ARGS --max_parallel $MAX_PARALLEL"
[ -n "$EXTRA"        ] && INNER_ARGS="$INNER_ARGS $EXTRA"

INNER_CMD="cd $PROJECT_ROOT && source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV && bash scripts/sdf/calculate_sdf_polynomial_all.sh$INNER_ARGS"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "Polynomial SDF - tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Node:            $NODE  GPUs:$GPUS  CPUs:$CPUS  Time:$TIME"
echo "  Surfaces:        ${SURFACES:-<default>}"
echo "  Textures:        ${TEXTURES:-<default>}"
echo "  Levels:          ${LEVELS:-<default>}"
echo "  Extra:           ${EXTRA:-<none>}"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if [ "$DRY_RUN" = true ]; then echo "[DRY RUN]"; exit 0; fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
else
    tmux new-session -d -s "$SESSION_NAME"
    sleep 0.5
    tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter
fi

echo "Attach with:  tmux attach -t $SESSION_NAME"

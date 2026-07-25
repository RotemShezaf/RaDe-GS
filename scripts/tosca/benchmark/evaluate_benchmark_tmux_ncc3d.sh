#!/bin/bash
#
# tmux launcher for evaluate_benchmark_ncc3d.sh
#
# USAGE:
#   bash scripts/tosca/benchmark/evaluate_benchmark_tmux_ncc3d.sh [options]
#
# OPTIONS:
#   --node NAME         SLURM node             (default: gipdeep10)
#   --cpus N            CPUs to request        (default: 32)
#   --time HH:MM:SS     SLURM time limit       (default: 12:00:00)
#   --session NAME      tmux session name      (default: tosca_eval_ncc3d)
#   --conda_env NAME    Conda environment      (default: geo_splat)
#   --shapes LIST                              (default: all 17 TOSCA)
#   --textures LIST                            (default: ncc_3d)
#   --colmap_resolutions LIST                  (default: high_res_subdivide_butterfly_3)
#   --light_id ID                              (default: 0; ignored if --use_decoupled_appearance)
#   --use_decoupled_appearance                 Use 'decoupled_appearance' subdir (default: true)
#   --no_decoupled_appearance                  Use 'light_<ID>' subdir instead
#   --iterations N                             (default: 45000)
#   --max_parallel N    Parallel python procs  (default: 31)
#   --skip_existing     Skip runs with reports
#   --force             Re-evaluate every run
#   --extra "ARGS"      Extra args to evaluate_benchmark_ncc3d.sh
set -e

NODE="gipdeep12"
CPUS=20
TIME="12:00:00"
SESSION_NAME="tosca_eval_ncc3d"
CONDA_ENV="geo_splat"
SHAPES="cat0,cat2,centaur0,centaur1,centaur5,david0,dog0,gorilla5,gorilla8,horse0,horse10,michael0,michael2,michael16,victoria0,victoria2,wolf0"
TEXTURES="ncc_3d"
COLMAP_RESOLUTIONS="high_res_subdivide_butterfly_3"
LIGHT_ID="0"
USE_DECOUPLED_APPEARANCE=false
ITERATIONS=45000
MAX_PARALLEL=10
EXTRA=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)               NODE="$2";               shift 2 ;;
        --cpus)               CPUS="$2";               shift 2 ;;
        --time)               TIME="$2";               shift 2 ;;
        --session)            SESSION_NAME="$2";       shift 2 ;;
        --conda_env)          CONDA_ENV="$2";          shift 2 ;;
        --shapes)             SHAPES="$2";             shift 2 ;;
        --textures)           TEXTURES="$2";           shift 2 ;;
        --colmap_resolutions) COLMAP_RESOLUTIONS="$2"; shift 2 ;;
        --light_id)           LIGHT_ID="$2"; USE_DECOUPLED_APPEARANCE=false; shift 2 ;;
        --use_decoupled_appearance) USE_DECOUPLED_APPEARANCE=true;  shift ;;
        --no_decoupled_appearance)  USE_DECOUPLED_APPEARANCE=false; shift ;;
        --iterations)         ITERATIONS="$2";         shift 2 ;;
        --max_parallel)       MAX_PARALLEL="$2";       shift 2 ;;
        --skip_existing)      EXTRA="$EXTRA --skip_existing"; shift ;;
        --force)              EXTRA="$EXTRA --force";  shift ;;
        --extra)              EXTRA="$EXTRA $2";       shift 2 ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'; exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

DECOUPLED_FLAG=""
if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
    DECOUPLED_FLAG="--use_decoupled_appearance"
fi

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/benchmark/evaluate_benchmark_ncc3d.sh \
    --shapes $SHAPES \
    --textures $TEXTURES \
    --colmap_resolutions $COLMAP_RESOLUTIONS \
    --light_id $LIGHT_ID $DECOUPLED_FLAG \
    --iterations $ITERATIONS \
    --max_parallel $MAX_PARALLEL $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA ncc_3d Benchmark Evaluation – tmux launcher"
echo "============================================================"
echo "  tmux session : $SESSION_NAME"
echo "  Node         : $NODE   CPUs: $CPUS   time: $TIME"
echo "  Conda env    : $CONDA_ENV"
echo "  Shapes       : $SHAPES"
echo "  Textures     : $TEXTURES"
echo "  Resolutions  : $COLMAP_RESOLUTIONS"
echo "  Iteration    : $ITERATIONS"
echo "  Max parallel : $MAX_PARALLEL"
echo "  Extra        : ${EXTRA:-<none>}"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' already exists – attach with: tmux attach -t $SESSION_NAME"
    exit 0
fi

echo "Creating tmux session '$SESSION_NAME'..."
tmux new-session -d -s "$SESSION_NAME" "$SRUN_CMD"
echo ""
echo "Attach with:  tmux attach -t $SESSION_NAME"
echo "Detach with:  Ctrl+b d"

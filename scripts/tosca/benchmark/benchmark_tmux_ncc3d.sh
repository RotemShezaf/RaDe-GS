#!/bin/bash
#
# Launch the ncc_3d TOSCA benchmark sweep inside a tmux session on a SLURM GPU node.
#
# USAGE:
#   bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh [options]
#
# OPTIONS:
#   --node NAME         SLURM node             (default: gipdeep10)
#   --gpus N            GPUs to request        (default: 4)
#   --cpus N            CPUs to request        (default: 32)
#   --time HH:MM:SS     SLURM time limit       (default: 96:00:00)
#   --session NAME      tmux session name      (default: tosca_sweep_ncc3d)
#   --conda_env NAME    Conda environment      (default: geo_splat)
#   --shapes LIST       Comma-separated shapes (default: all 17 TOSCA)
#   --textures LIST     Texture(s)             (default: ncc_3d)
#   --colmap_resolutions LIST                  (default: high_res_subdivide_butterfly_3)
#   --light_id ID       Light ID               (default: 0)
#   --iterations N      Training iterations    (default: 45000)
#   --max_parallel N    Parallel GPU jobs      (default: 4)
#   --max_parallel_cpu N CPU eval parallelism  (default: 31)
#   --no_wandb          Disable wandb logging
#   --skip_existing     Skip already-completed runs
#   --evaluate_only     Only run CPU evaluation phase
#   --extra "ARGS"      Extra args forwarded to benchmark_sweep_ncc3d.sh
#   --dry_run           Print commands without executing
#
# EXAMPLES:
#   bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh
#   bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh --shapes gorilla8 --skip_existing
#   bash scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh --node gipdeep7 --gpus 2

set -e

NODE="gipdeep12"
GPUS=4
CPUS=1
TIME="96:00:00"
SESSION_NAME="tosca_sweep_ncc3d"
CONDA_ENV="geo_splat"
SHAPES="cat0,cat2,centaur0,centaur1,centaur5,david0,dog0,gorilla5,gorilla8,horse0,horse10,michael0,michael2,michael16,victoria0,victoria2,wolf0"
TEXTURES="ncc_3d"
COLMAP_RESOLUTIONS="high_res_subdivide_butterfly_3"
LIGHT_ID="0"
ITERATIONS=45000
MAX_PARALLEL=4
MAX_PARALLEL_CPU=1
RESOLUTION=1
DATA_DEVICE="cpu"
EXTRA=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)              NODE="$2";              shift 2 ;;
        --gpus)              GPUS="$2";              shift 2 ;;
        --cpus)              CPUS="$2";              shift 2 ;;
        --time)              TIME="$2";              shift 2 ;;
        --session)           SESSION_NAME="$2";      shift 2 ;;
        --conda_env)         CONDA_ENV="$2";         shift 2 ;;
        --shapes)            SHAPES="$2";            shift 2 ;;
        --textures)          TEXTURES="$2";          shift 2 ;;
        --colmap_resolutions) COLMAP_RESOLUTIONS="$2"; shift 2 ;;
        --light_id)          LIGHT_ID="$2";          shift 2 ;;
        --iterations)        ITERATIONS="$2";        shift 2 ;;
        --resolution)        RESOLUTION="$2";        shift 2 ;;
        --data_device)       DATA_DEVICE="$2";       shift 2 ;;
        --max_parallel)      MAX_PARALLEL="$2";      shift 2 ;;
        --max_parallel_cpu)  MAX_PARALLEL_CPU="$2";  shift 2 ;;
        --no_wandb)          EXTRA="$EXTRA --no_wandb";       shift ;;
        --skip_existing)     EXTRA="$EXTRA --skip_existing";  shift ;;
        --evaluate_only)     EXTRA="$EXTRA --evaluate_only";  shift ;;
        --extra)             EXTRA="$EXTRA $2";      shift 2 ;;
        --dry_run)           DRY_RUN=true;           shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"

INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
bash scripts/tosca/benchmark/benchmark_sweep_ncc3d.sh \
    --shapes $SHAPES \
    --textures $TEXTURES \
    --colmap_resolutions $COLMAP_RESOLUTIONS \
    --light_id $LIGHT_ID \
    --iterations $ITERATIONS \
    --resolution $RESOLUTION \
    --data_device $DATA_DEVICE \
    --max_parallel $MAX_PARALLEL \
    --max_parallel_cpu $MAX_PARALLEL_CPU $EXTRA"

SRUN_CMD="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER_CMD'"

echo "============================================================"
echo "TOSCA ncc_3d Benchmark Sweep – tmux launcher"
echo "============================================================"
echo "  tmux session:    $SESSION_NAME"
echo "  Node:            $NODE"
echo "  GPUs:            $GPUS"
echo "  CPUs:            $CPUS"
echo "  Time limit:      $TIME"
echo "  Conda env:       $CONDA_ENV"
echo "  Shapes:          $SHAPES"
echo "  Textures:        $TEXTURES"
echo "  Resolutions:     $COLMAP_RESOLUTIONS"
echo "  Light ID:        $LIGHT_ID"
echo "  Iterations:      $ITERATIONS"
echo "  Resolution:      $RESOLUTION (1=full, 2=half, 4=quarter)"
echo "  Data device:     $DATA_DEVICE (cpu = lower VRAM)"
echo "  Max parallel:    $MAX_PARALLEL (GPU) / $MAX_PARALLEL_CPU (CPU)"
echo "  Extra:           ${EXTRA:-<none>}"
echo ""
echo "  srun command:"
echo "    $SRUN_CMD"
echo ""

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] – nothing executed."
    exit 0
fi

if tmux has-session -t "$SESSION_NAME" 2>/dev/null; then
    echo "tmux session '$SESSION_NAME' already exists – sending command..."
else
    echo "Creating tmux session '$SESSION_NAME'..."
    tmux new-session -d -s "$SESSION_NAME"
    sleep 0.5
fi

tmux send-keys -t "$SESSION_NAME" "$SRUN_CMD" Enter

echo ""
echo "Attach with:  tmux attach -t $SESSION_NAME"
echo "Detach with:  Ctrl+b d"

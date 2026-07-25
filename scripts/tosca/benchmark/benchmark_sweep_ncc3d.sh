#!/bin/bash
#
# Benchmark Sweep: Train + Mesh Extract + Evaluate for all TOSCA shapes
# using a small set of hyperparameter configurations.
#
# Modelled after train_tosca_smart.sh but with sweep configs and unique
# wandb sweep names/IDs per shape.
#
# USAGE:
#   bash scripts/tosca/benchmark/benchmark_sweep.sh [options]
#
# OPTIONS:
#   --shapes LIST              Comma-separated shape names (default: all)
#   --animals LIST             Animal names WITHOUT index; expands to all indexed shapes
#   --textures LIST            Comma-separated texture names (default: blue)
#   --colmap_resolutions LIST  Comma-separated resolution levels (default: high_res)
#   --processed_base DIR       Processed TOSCA root (default: TrainData/TOSCA/processed)
#   --synth_data_base DIR      Synthetic COLMAP data base (default: TrainData/TOSCA/SyntheticColmapData)
#   --gt_data_root DIR         GT mesh root (default: TrainData/TOSCA/processed)
#   --iterations N             Training iterations (default: 45000)
#   --max_parallel N           Maximum parallel GPU jobs (default: 2)
#   --max_parallel_cpu N       Maximum parallel CPU eval jobs (default: 4)
#   --light_id ID              Light ID for source path (default: 0; ignored if --use_decoupled_appearance)
#   --use_decoupled_appearance Use 'decoupled_appearance' source subdir + pass --use_decoupled_appearance 1 to train.py (default: true)
#   --no_decoupled_appearance  Use 'light_<ID>' source subdir; do NOT pass --use_decoupled_appearance to train.py
#   --wandb_project NAME       Wandb project name (default: tosca-sweep)
#   --no_wandb                 Disable wandb logging
#   --skip_existing            Skip runs that already have benchmark_report.json
#   --evaluate_only            Skip GPU training/mesh; only run CPU evaluation on existing runs
#   --dry_run                  Print commands without executing
#
# EXAMPLES:
#   bash scripts/tosca/benchmark/benchmark_sweep.sh --dry_run
#   bash scripts/tosca/benchmark/benchmark_sweep.sh --shapes cat0,dog0
#   bash scripts/tosca/benchmark/benchmark_sweep.sh --animals cat --max_parallel 1

set -u

# Load animal→index map and expand_animals() helper
source "$(dirname "${BASH_SOURCE[0]}")/../tosca_animal_map.sh"

# ============================================================================
# ============================================================================
# Universal Sweep Configurations (8 configs, applied to every shape)
# ============================================================================
#
# Goal: a single, balanced sweep covering the proven sw6 family AND the
# upstream RaDe-GS defaults (https://github.com/HKUST-SAIL/RaDe-GS, v1.0
# OptimizationParams) so every shape is benchmarked on identical ground.
#
# Universal config template (extend with target_shape "*" → expands later):
#   "*  <name>  bpsf  mop  lmvg  ldist  dgt    ldn   ldssim psa pd    pmst"
# Names u1..u8.
#
# u1 = sw6  baseline (best PSNR family)
# u2 = sw7  g2s_max push (lmvg=1.5, ldn=0.015, pd=0.15)
# u3 = sw8  count reduction (mop=0.40, ldn=0.02)
# u4 = upstream RaDe-GS defaults (ldn=0.05, ldssim=0.2, dgt=0.0002, lmvg=0.02, pd=0.01)
# u5 = sw6 + upstream regularization (sw6 + ldn=0.05)
# u6 = sw6 + upstream lmvg     (sw6 + lmvg=0.02)
# u7 = sw6 + completeness push (mop=0.20: more gaussians for cavities)
# u8 = sw6 + lower distortion + upstream dssim (ldist=0.02 ldssim=0.2)
# All use mvncc=0.3.
# ============================================================================
UNIVERSAL_CONFIGS=(
    #"u1  0.005  0.35  1.0   0.075 0.0001  0.01  0.2  0  0.07  0"
    #"u2  0.005  0.35  1.5   0.075 0.0001  0.015 0.2  0  0.17  0"
    #"u3  0.005  0.40  1.0   0.075 0.0001  0.02  0.2  0  0.07  0"
    #"u4  0.005  0.005 0.02  0.075 0.0002  0.05  0.2  0  0.03  0"
    #"u5  0.005  0.35  1.0   0.075 0.0001  0.05  0.2  0  0.07  0"
    #"u6  0.005  0.35  0.02  0.075 0.0001  0.01  0.2  0  0.07  0"
    #"u7  0.005  0.20  1.0   0.075 0.0001  0.01  0.2  0  0.07  0"
    "u8   0.005  0.35  1.0    0.03  0.0001  0.01  0.2  0  0.07  0"
    #"u9   0.005  0.35  1.0   0.03  0.0002  0.01  0.2  8.0  0.09  1.5"   # +stronger mvg
    #"u10  0.005  0.35  1.0   0.03  0.00015  0.01  0.2  0    0.07  1.5"   # scale only
    #"u11  0.005  0.35  1.5   0.03  0.0002  0.01  0.2  8.0  0.07  1.5"   # +stronger mvg
    #"u12  0.01  0.2   0.2   0.05  0.00015  0.01  0.2  0  0.07  0"
    #"u20  0.01  0.2   0.2   0.05  0.0001  0.01  0.2  0  0.07  0"
    #"u100 0.01  0.2   0.2   0.05  0.0001  0.01  0.2  0  0.07  0"
    #"u22  0.01  0.2   0.2   0.03  0.00008  0.02  0.2  0  0.08  0" #gorilas
    #"u26  0.05  0.2   1   0.003  0.00006  0.02  0.2  0  0.01  0"
    #"u27  0.05  0.2   0.08   0.003  0.00008  0.02  0.2  0  0.01  0"
    #"u28  0.01  0.2   0.08   0.003  0.00001  0.02  0.2  0  0.05  0"
    #"u29  0.005  0.3   0.08   0.005  0.000015  0.02  0.2  0  0.05  0"
    #"u30  0.005  0.05   0.08  0.005  0.000015  0.02  0.2  0  0.05  0"
    #"u31  0.01  0.05   0.08  0.005  0.00001  0.02  0.2  0  0.05  0"
    #"u32  0.01  0.05   0.08  0.005  0.00002  0.02  0.2  0  0.05  0"
    #"u27  0.05  0.4   0.08   0.003  0.00008  0.02  0.2  0  0.01  0"
    #"u13  0.01  0.3   0.2   0.05  0.0002  0.01  0.2  0  0.07  0"
    "u14  0.005  0.35   1   0.03  0.0001  0.01  0.2  0  0.07  0"
    "u15  0.005  0.35   0.2   0.04  0.0002  0.01  0.2  0  0.07  0"
    #"u16  0.005  0.35   1   0.03  0.0002  0.01  0.2  0  0.07  0"
    "u17  0.005  0.35   0.05   0.04 0.00015  0.01  0.2  0  0.07  0"
    #"u18  0.005  0.35   0.05   0.04 0.0001  0.01  0.2  0  0.07  0"
    #"u19  0.005  0.35   1   0.03  0.0002  0.01  0.2  0  0.07  0"
    #"u14  0.01  0.2   0.2   0.05  0.0001  0.01  0.2  0  0.07  0"
)

# ---- Master config pool for --configs selection (per-animal sweeps) ----
# Built by parsing EVERY "uNN ..." line above (active AND commented), so any
# defined sweep — including the commented ones (u16, u19, u20, u9-u13, u26-u32,
# u100, ...) — can be selected via --configs. First occurrence wins, so an active
# definition takes precedence over a later commented duplicate (e.g. u14, u27).
declare -A MASTER_CONFIGS=()
while IFS= read -r _ml; do
    _mt="${_ml#"${_ml%%[![:space:]]*}"}"   # ltrim
    _mt="${_mt#\#}"                          # drop a leading comment hash
    _mt="${_mt#"${_mt%%[![:space:]]*}"}"   # ltrim again
    [[ "$_mt" =~ ^\"(u[0-9]+)[[:space:]]+([^\"]*)\" ]] || continue
    _mn="${BASH_REMATCH[1]}"; _mp="${BASH_REMATCH[2]}"
    [ -z "${MASTER_CONFIGS[$_mn]:-}" ] && MASTER_CONFIGS[$_mn]="$_mp"
done < "${BASH_SOURCE[0]}"
CONFIGS_FILTER=""   # set by --configs "u16,u17,u20"; if set, overrides UNIVERSAL_CONFIGS

# SWEEP_CONFIGS will be filled with one entry per (shape, universal config)
# AFTER --shapes/--animals are parsed below. See `expand_universal_configs`.
SWEEP_CONFIGS=(
)

expand_universal_configs() {
    SWEEP_CONFIGS=()
    local shape cfg
    for shape in "${SHAPE_ARRAY[@]}"; do
        for cfg in "${UNIVERSAL_CONFIGS[@]}"; do
            # cfg = "u1  bpsf mop lmvg ldist dgt ldn ldssim psa pd pmst"
            SWEEP_CONFIGS+=("$shape  $cfg")
        done
    done
}

# ============================================================================
# Default values
# ============================================================================
PROCESSED_BASE="TrainData/TOSCA/processed"
SYNTH_DATA_BASE="TrainData/TOSCA/SyntheticColmapData"
GT_DATA_ROOT="TrainData/TOSCA/processed"
SHAPES="wolf0,gorilla8,gorilla5,cat0,cat2,gorilla5,horse0,centaur0,centaur1,centaur5,victoria2,david0,dog0,horse0,michael0,michael16,michael2,victoria0"
ANIMALS="" # "cat,centaur,david,dog,gorilla,horse,michael,victoria,wolf"
TEXTURES="ncc_3d"
COLMAP_RESOLUTIONS="high_res_subdivide_butterfly_3"
LIGHT_ID="0"
USE_DECOUPLED_APPEARANCE=false
ITERATIONS=45000
MAX_PARALLEL=1
MAX_PARALLEL_CPU=30
WANDB_PROJECT="tosca-sweep"
USE_WANDB=true
SKIP_EXISTING=false
EVALUATE_ONLY=false
DRY_RUN=false
# OOM mitigation knobs (forwarded to train.py):
#   RESOLUTION=1 keeps full res; set to 2/4/8 to downscale images (saves VRAM linearly).
#   DATA_DEVICE=cpu keeps the camera image cache on CPU (recommended; biggest VRAM saver).
RESOLUTION=1
DATA_DEVICE="cpu"

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --processed_base)       PROCESSED_BASE="$2";              shift 2 ;;
        --synth_data_base)      SYNTH_DATA_BASE="$2";             shift 2 ;;
        --gt_data_root)         GT_DATA_ROOT="$2";                shift 2 ;;
        --shapes)               SHAPES="$2";                      shift 2 ;;
        --configs)              CONFIGS_FILTER="$2";              shift 2 ;;
        --animals)              ANIMALS="$2";                     shift 2 ;;
        --textures)             TEXTURES="$2";                    shift 2 ;;
        --colmap_resolutions)   COLMAP_RESOLUTIONS="$2";          shift 2 ;;
        --light_id)             LIGHT_ID="$2"; USE_DECOUPLED_APPEARANCE=false; shift 2 ;;
        --use_decoupled_appearance) USE_DECOUPLED_APPEARANCE=true;  shift ;;
        --no_decoupled_appearance)  USE_DECOUPLED_APPEARANCE=false; shift ;;
        --iterations)           ITERATIONS="$2";                  shift 2 ;;
        --resolution)           RESOLUTION="$2";                  shift 2 ;;
        --data_device)          DATA_DEVICE="$2";                 shift 2 ;;
        --max_parallel)         MAX_PARALLEL="$2";                shift 2 ;;
        --max_parallel_cpu)     MAX_PARALLEL_CPU="$2";            shift 2 ;;
        --wandb_project)        WANDB_PROJECT="$2";               shift 2 ;;
        --no_wandb)             USE_WANDB=false;                  shift   ;;
        --skip_existing)        SKIP_EXISTING=true;               shift   ;;
        --evaluate_only)        EVALUATE_ONLY=true;               shift   ;;
        --dry_run)              DRY_RUN=true;                     shift   ;;
        --help|-h)
            sed -n '2,/^set -/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0
            ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

# ============================================================================
# Setup paths
# ============================================================================
PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"

TRAIN_SCRIPT="$PROJECT_ROOT/train.py"
MESH_EXTRACT_SCRIPT="$PROJECT_ROOT/mesh_extract_tetrahedra.py"
EVAL_SCRIPT="$PROJECT_ROOT/scripts/tosca/benchmark/evaluate_benchmark.py"

CONDA_BASE=$(conda info --base 2>/dev/null || echo "$HOME/miniconda3")
PYTHON3="$CONDA_BASE/envs/geo_splat/bin/python3"
if [ ! -x "$PYTHON3" ]; then PYTHON3=python3; fi

for f in "$TRAIN_SCRIPT" "$MESH_EXTRACT_SCRIPT" "$EVAL_SCRIPT"; do
    [ -f "$f" ] || { echo "Error: script not found: $f"; exit 1; }
done

# ============================================================================
# Expand animals → shape list
# ============================================================================
if [ -n "$ANIMALS" ] && [ -z "$SHAPES" ]; then
    SHAPES="$(expand_animals "$ANIMALS")"
    [ -n "$SHAPES" ] || { echo "Error: No shapes found for animals: $ANIMALS"; exit 1; }
fi

IFS=',' read -ra SHAPE_ARRAY        <<< "$SHAPES"
IFS=',' read -ra TEXTURE_ARRAY      <<< "$TEXTURES"
IFS=',' read -ra RESOLUTION_ARRAY   <<< "$COLMAP_RESOLUTIONS"

# If --configs given, rebuild UNIVERSAL_CONFIGS from the master pool (per-animal sweeps)
if [ -n "${CONFIGS_FILTER:-}" ]; then
    UNIVERSAL_CONFIGS=()
    IFS=',' read -ra _CFG_NAMES <<< "$CONFIGS_FILTER"
    for _cn in "${_CFG_NAMES[@]}"; do
        _cn="${_cn// /}"
        [ -z "$_cn" ] && continue
        if [ -z "${MASTER_CONFIGS[$_cn]:-}" ]; then
            echo "Error: unknown config '$_cn' (not found in MASTER_CONFIGS pool)"; exit 1
        fi
        UNIVERSAL_CONFIGS+=("$_cn  ${MASTER_CONFIGS[$_cn]}")
    done
    echo "  [configs] selected ${#UNIVERSAL_CONFIGS[@]}: ${_CFG_NAMES[*]}"
fi

# Build per-shape sweep entries from the universal configs
expand_universal_configs

# ============================================================================
# GPU detection
# ============================================================================
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l)
[ "$NUM_GPUS" -lt 1 ] && NUM_GPUS=1
if [ "$MAX_PARALLEL" -gt "$NUM_GPUS" ]; then
    echo "  [INFO] Clamping MAX_PARALLEL from $MAX_PARALLEL → $NUM_GPUS (NUM_GPUS)"
    MAX_PARALLEL=$NUM_GPUS
fi

# ============================================================================
# Print configuration
# ============================================================================
TOTAL_SHAPES=${#SHAPE_ARRAY[@]}
TOTAL_CONFIGS=${#SWEEP_CONFIGS[@]}

# Count actual jobs (per-shape configs only match their target shape)
TOTAL_JOBS=0
for shape in "${SHAPE_ARRAY[@]}"; do
    for config_line in "${SWEEP_CONFIGS[@]}"; do
        read -r target_shape _rest <<< "$config_line"
        [[ "$shape" == "$target_shape" ]] && TOTAL_JOBS=$((TOTAL_JOBS + ${#TEXTURE_ARRAY[@]} * ${#RESOLUTION_ARRAY[@]}))
    done
done

# Compute the source-path subdir component (centralised so every code
# path that builds SOURCE_PATH stays in sync). Either 'decoupled_appearance'
# or 'light_<LIGHT_ID>'.
if [ "$USE_DECOUPLED_APPEARANCE" = true ]; then
    LIGHT_SUBDIR="decoupled_appearance"
    DECOUPLED_TRAIN_FLAG="--use_decoupled_appearance 3"
else
    LIGHT_SUBDIR="light_${LIGHT_ID}"
    DECOUPLED_TRAIN_FLAG=""
fi

export LIGHT_SUBDIR DECOUPLED_TRAIN_FLAG

echo "============================================================"
echo "TOSCA Benchmark Sweep (ncc_3d) — ${#UNIVERSAL_CONFIGS[@]} universal configs × ${TOTAL_SHAPES} shapes = ${TOTAL_CONFIGS} runs"
echo "============================================================"
echo "  Shapes:              ${SHAPE_ARRAY[*]}"
echo "  Textures:            ${TEXTURE_ARRAY[*]}"
echo "  Resolutions:         ${RESOLUTION_ARRAY[*]}"
echo "  Iterations:          $ITERATIONS"
echo "  Config entries:      $TOTAL_CONFIGS (per-shape)"
echo "  Total jobs:          $TOTAL_JOBS"
echo "  Max parallel GPU:    $MAX_PARALLEL"
echo "  Max parallel CPU:    $MAX_PARALLEL_CPU"
echo "  GPUs detected:       $NUM_GPUS"
echo "  Light ID:            $LIGHT_ID"
echo "  Source subdir:       $LIGHT_SUBDIR"
echo "  Decoupled appear.:   $USE_DECOUPLED_APPEARANCE  (train flag: ${DECOUPLED_TRAIN_FLAG:-<none>})"
echo "  Skip existing:       $SKIP_EXISTING"
echo "  Evaluate only:       $EVALUATE_ONLY"
echo "  Dry run:             $DRY_RUN"
echo ""

# ============================================================================
# Core single-run function
# ============================================================================
run_single_sweep() {
    local shape="$1"
    local texture="$2"
    local resolution="$3"
    local config_name="$4"
    local extra_args="$5"
    local gpu_id="$6"
    local gt_mesh_path="$7"

    export CUDA_VISIBLE_DEVICES="$gpu_id"

    # Construct source/model paths
    SOURCE_PATH="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/$LIGHT_SUBDIR"
    MODEL_PATH="$SOURCE_PATH/sweep_${config_name}"

    local JOB_NAME="$shape/$resolution/$config_name"
    echo "------------------------------------------------------------"
    echo "JOB: $JOB_NAME  [GPU $gpu_id]"

    # Check processed mesh exists
    if ! ls "$PROCESSED_BASE/$shape/mesh_${resolution%%_subdivide*}_"*"${resolution#${resolution%%_subdivide*}}"*.ply > /dev/null 2>&1; then
        echo "  [SKIP] No ${resolution} mesh in $PROCESSED_BASE/$shape/"
        return 0
    fi

    # Check source data exists
    local img_count
    img_count=$(ls "$SOURCE_PATH/images/" 2>/dev/null | wc -l)
    if [ ! -d "$SOURCE_PATH" ] || [ "$img_count" -eq 0 ]; then
        echo "  [SKIP] Source not rendered: $SOURCE_PATH"
        return 0
    fi

    mkdir -p "$MODEL_PATH"

    # Skip if already done
    if [ "$SKIP_EXISTING" = true ] && [ -f "$MODEL_PATH/benchmark_report.json" ]; then
        echo "  [SKIP] Already has benchmark_report.json"
        return 0
    fi

    # --- Training ---
    local train_done_marker="$MODEL_PATH/chkpnt${ITERATIONS}.txt"
    local training_ran=false

    if [ -f "$train_done_marker" ]; then
        echo "  [TRAIN] Already done — skipping"
    else
        local latest_ckpt
        latest_ckpt=$(ls -t "$MODEL_PATH"/chkpnt*.pth 2>/dev/null | head -1 || true)

        local train_cmd="$PYTHON3 $TRAIN_SCRIPT \
            -s $SOURCE_PATH \
            -m $MODEL_PATH \
            --eval \
            --iterations $ITERATIONS \
            --resolution $RESOLUTION \
            --data_device $DATA_DEVICE \
            $DECOUPLED_TRAIN_FLAG \
            $extra_args"

        if [ -n "$latest_ckpt" ]; then
            echo "  [TRAIN] Resuming from $(basename "$latest_ckpt")"
            train_cmd="$train_cmd --start_checkpoint $latest_ckpt"
        else
            echo "  [TRAIN] Starting fresh"
        fi

        if [ "$DRY_RUN" = true ]; then
            echo "  [DRY RUN] $train_cmd"
            training_ran=true
        else
            # Save args
            echo "$extra_args" > "$MODEL_PATH/benchmark_args.txt"
            if eval "$train_cmd" > "$MODEL_PATH/train.log" 2>&1; then
                echo "  [TRAIN] Done: $JOB_NAME"
                training_ran=true
            else
                echo "  [TRAIN FAIL] $JOB_NAME"
                return 1
            fi
        fi
    fi

    # --- Mesh extraction ---
    if [ -f "$MODEL_PATH/recon.ply" ] && [ "$training_ran" = false ]; then
        echo "  [MESH] Already done — skipping"
    else
        local mesh_cmd="$PYTHON3 $MESH_EXTRACT_SCRIPT \
            -s $SOURCE_PATH \
            -m $MODEL_PATH \
            --eval"

        if [ "$DRY_RUN" = true ]; then
            echo "  [DRY RUN] $mesh_cmd"
        else
            if eval "$mesh_cmd" > "$MODEL_PATH/mesh_extract.log" 2>&1; then
                echo "  [MESH] Done: $JOB_NAME"
            else
                echo "  [MESH FAIL] $JOB_NAME"
                return 1
            fi
        fi
    fi

    # --- Evaluation deferred to CPU phase ---
    return 0
}

export -f run_single_sweep
export PROCESSED_BASE SYNTH_DATA_BASE PYTHON3 TRAIN_SCRIPT MESH_EXTRACT_SCRIPT EVAL_SCRIPT
export ITERATIONS DRY_RUN SKIP_EXISTING LIGHT_ID LIGHT_SUBDIR DECOUPLED_TRAIN_FLAG

# ============================================================================
# Parallel job manager (same as train_tosca_smart.sh)
# ============================================================================
RUNNING_PIDS=()
RUNNING_JOBS=()
RUNNING_GPU_SLOTS=()
RUNNING_MODEL_PATHS=()
RUNNING_GT_MESHES=()
COMPLETED=0
FAILED_JOBS=()

# Pending CPU evaluations (populated as GPU jobs complete)
PENDING_EVAL_DIRS=()
PENDING_EVAL_GT=()
PENDING_EVAL_NAMES=()

FREE_GPU_SLOTS=()
for ((g=0; g<NUM_GPUS; g++)); do FREE_GPU_SLOTS+=($g); done

_pop_gpu_slot() {
    ASSIGNED_GPU="${FREE_GPU_SLOTS[0]}"
    FREE_GPU_SLOTS=("${FREE_GPU_SLOTS[@]:1}")
}

_release_gpu_slot() {
    FREE_GPU_SLOTS+=("$1")
}

wait_for_slot() {
    while [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; do
        local NEW_PIDS=() NEW_JOBS=() NEW_GPU_SLOTS=() NEW_MDLS=() NEW_GTS=()
        for i in "${!RUNNING_PIDS[@]}"; do
            local pid="${RUNNING_PIDS[$i]}" job="${RUNNING_JOBS[$i]}" gpu_slot="${RUNNING_GPU_SLOTS[$i]}"
            local mdl="${RUNNING_MODEL_PATHS[$i]}" gt="${RUNNING_GT_MESHES[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid"); NEW_JOBS+=("$job"); NEW_GPU_SLOTS+=("$gpu_slot")
                NEW_MDLS+=("$mdl"); NEW_GTS+=("$gt")
            else
                _release_gpu_slot "$gpu_slot"
                if wait "$pid"; then
                    echo "  [GPU DONE] $job"
                    COMPLETED=$((COMPLETED + 1))
                    PENDING_EVAL_DIRS+=("$mdl")
                    PENDING_EVAL_GT+=("$gt")
                    PENDING_EVAL_NAMES+=("$job")
                else
                    echo "  [FAILED] $job"
                    FAILED_JOBS+=("$job")
                fi
            fi
        done
        RUNNING_PIDS=("${NEW_PIDS[@]}")
        RUNNING_JOBS=("${NEW_JOBS[@]}")
        RUNNING_GPU_SLOTS=("${NEW_GPU_SLOTS[@]}")
        RUNNING_MODEL_PATHS=("${NEW_MDLS[@]}")
        RUNNING_GT_MESHES=("${NEW_GTS[@]}")
        if [ ${#RUNNING_PIDS[@]} -ge "$MAX_PARALLEL" ] || [ ${#FREE_GPU_SLOTS[@]} -eq 0 ]; then
            sleep 5
        fi
    done
    return 0
}

wait_for_all() {
    for i in "${!RUNNING_PIDS[@]}"; do
        local pid="${RUNNING_PIDS[$i]}" job="${RUNNING_JOBS[$i]}"
        local mdl="${RUNNING_MODEL_PATHS[$i]}" gt="${RUNNING_GT_MESHES[$i]}"
        if wait "$pid"; then
            echo "  [GPU DONE] $job"
            COMPLETED=$((COMPLETED + 1))
            PENDING_EVAL_DIRS+=("$mdl")
            PENDING_EVAL_GT+=("$gt")
            PENDING_EVAL_NAMES+=("$job")
        else
            echo "  [FAILED] $job"
            FAILED_JOBS+=("$job")
        fi
    done
    RUNNING_PIDS=(); RUNNING_JOBS=(); RUNNING_GPU_SLOTS=()
    RUNNING_MODEL_PATHS=(); RUNNING_GT_MESHES=()
}

# ============================================================================
# Main loop
# ============================================================================
START_TIME=$(date +%s)
CURRENT_JOB=0

if [ "$EVALUATE_ONLY" = true ]; then
    echo "============================================================"
    echo "EVALUATE-ONLY MODE: Scanning for runs needing evaluation..."
    echo "============================================================"
    for shape in "${SHAPE_ARRAY[@]}"; do
        for texture in "${TEXTURE_ARRAY[@]}"; do
            for resolution in "${RESOLUTION_ARRAY[@]}"; do
                [[ "$shape" == "wolf0" ]] && resolution="high_res_subdivide_butterfly_4"
                GT_MESH=$(find "$GT_DATA_ROOT/$shape" -name "mesh_${resolution%%_subdivide*}_*${resolution#${resolution%%_subdivide*}}*.ply" 2>/dev/null | sort | head -1)
                for config_line in "${SWEEP_CONFIGS[@]}"; do
                    read -r target_shape cfg_name _rest <<< "$config_line"
                    [[ "$shape" != "$target_shape" ]] && continue
                    LOCAL_SOURCE="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/$LIGHT_SUBDIR"
                    LOCAL_MODEL="$LOCAL_SOURCE/sweep_${cfg_name}"
                    if [ -f "$LOCAL_MODEL/recon.ply" ] && [ ! -f "$LOCAL_MODEL/benchmark_report.json" ]; then
                        PENDING_EVAL_DIRS+=("$LOCAL_MODEL")
                        PENDING_EVAL_GT+=("$GT_MESH")
                        PENDING_EVAL_NAMES+=("$shape/$resolution/$cfg_name")
                    fi
                done
            done
        done
    done
    echo "  Found ${#PENDING_EVAL_DIRS[@]} runs to evaluate"
else
# --- Begin GPU phase ---

for shape in "${SHAPE_ARRAY[@]}"; do
    for texture in "${TEXTURE_ARRAY[@]}"; do
        for resolution in "${RESOLUTION_ARRAY[@]}"; do
            [[ "$shape" == "wolf0" ]] && resolution="high_res_subdivide_butterfly_4"
            # Find GT mesh for this shape+resolution
            GT_MESH=$(find "$GT_DATA_ROOT/$shape" -name "mesh_${resolution%%_subdivide*}_*${resolution#${resolution%%_subdivide*}}*.ply" 2>/dev/null | sort | head -1)
            if [ -z "$GT_MESH" ]; then
                echo "[WARN] No GT mesh for $shape/$resolution — skipping shape"
                continue
            fi

            for config_line in "${SWEEP_CONFIGS[@]}"; do
                # Parse per-shape config line
                read -r target_shape cfg_name bpsf mop lmvg ldist dgt ldn ldssim psa pd pmst <<< "$config_line"
                [[ "$shape" != "$target_shape" ]] && continue
                CURRENT_JOB=$((CURRENT_JOB + 1))

                # Build extra args
                local_args="--big_point_scale_factor $bpsf \
                    --min_opacity_prune $mop \
                    --lambda_multi_view_geo $lmvg \
                    --lambda_distortion $ldist \
                    --densify_grad_threshold $dgt \
                    --lambda_depth_normal $ldn \
                    --lambda_dssim $ldssim \
                    --prune_scale_anisotropy $psa \
                    --percent_dense $pd \
                    --prune_min_scale_threshold ${pmst:-0} \
                    --lambda_multi_view_ncc 0.3"

                JOB_NAME="$shape/$resolution/$cfg_name"
                LOG_DIR="$PROJECT_ROOT/logs/benchmark_sweep"
                mkdir -p "$LOG_DIR"
                LOG_FILE="$LOG_DIR/${shape}_${texture}_${resolution}_${cfg_name}.log"

                # Compute model path for tracking
                LOCAL_SOURCE="$SYNTH_DATA_BASE/${texture}_texture/$shape/$resolution/$LIGHT_SUBDIR"
                LOCAL_MODEL="$LOCAL_SOURCE/sweep_${cfg_name}"

                if [ "$MAX_PARALLEL" -gt 1 ]; then
                    wait_for_slot
                    _pop_gpu_slot
                    (run_single_sweep "$shape" "$texture" "$resolution" \
                        "$cfg_name" "$local_args" "$ASSIGNED_GPU" "$GT_MESH") \
                        >> "$LOG_FILE" 2>&1 &
                    RUNNING_PIDS+=($!)
                    RUNNING_JOBS+=("$JOB_NAME")
                    RUNNING_GPU_SLOTS+=("$ASSIGNED_GPU")
                    RUNNING_MODEL_PATHS+=("$LOCAL_MODEL")
                    RUNNING_GT_MESHES+=("$GT_MESH")
                    echo "[$CURRENT_JOB/$TOTAL_JOBS] Launched: $JOB_NAME  (PID $! GPU $ASSIGNED_GPU)"
                else
                    _pop_gpu_slot
                    echo "============================================================"
                    echo "[$CURRENT_JOB/$TOTAL_JOBS] $JOB_NAME  [GPU $ASSIGNED_GPU]"
                    echo "============================================================"
                    if run_single_sweep "$shape" "$texture" "$resolution" \
                            "$cfg_name" "$local_args" "$ASSIGNED_GPU" "$GT_MESH"; then
                        COMPLETED=$((COMPLETED + 1))
                        PENDING_EVAL_DIRS+=("$LOCAL_MODEL")
                        PENDING_EVAL_GT+=("$GT_MESH")
                        PENDING_EVAL_NAMES+=("$JOB_NAME")
                    else
                        FAILED_JOBS+=("$JOB_NAME")
                    fi
                    _release_gpu_slot "$ASSIGNED_GPU"
                fi
            done
        done
    done
done

if [ "$MAX_PARALLEL" -gt 1 ]; then
    wait_for_all
fi

fi  # end of GPU phase (evaluate_only check)

# ============================================================================
# Phase 2: CPU-only evaluation (no GPU required)
# ============================================================================
echo ""
echo "============================================================"
echo "Phase 2: CPU Evaluation — ${#PENDING_EVAL_DIRS[@]} jobs, max $MAX_PARALLEL_CPU parallel"
echo "============================================================"

EVAL_RUNNING_PIDS=()
EVAL_RUNNING_NAMES=()
CPU_COMPLETED=0
CPU_FAILED=0

_wait_for_cpu_slot() {
    while [ ${#EVAL_RUNNING_PIDS[@]} -ge "$MAX_PARALLEL_CPU" ]; do
        local NEW_PIDS=() NEW_NAMES=()
        for i in "${!EVAL_RUNNING_PIDS[@]}"; do
            local pid="${EVAL_RUNNING_PIDS[$i]}" name="${EVAL_RUNNING_NAMES[$i]}"
            if kill -0 "$pid" 2>/dev/null; then
                NEW_PIDS+=("$pid"); NEW_NAMES+=("$name")
            else
                if wait "$pid"; then
                    echo "  [EVAL DONE] $name"
                    CPU_COMPLETED=$((CPU_COMPLETED + 1))
                else
                    echo "  [EVAL FAIL] $name"
                    CPU_FAILED=$((CPU_FAILED + 1))
                fi
            fi
        done
        EVAL_RUNNING_PIDS=("${NEW_PIDS[@]}")
        EVAL_RUNNING_NAMES=("${NEW_NAMES[@]}")
        if [ ${#EVAL_RUNNING_PIDS[@]} -ge "$MAX_PARALLEL_CPU" ]; then
            sleep 2
        fi
    done
}

for i in "${!PENDING_EVAL_DIRS[@]}"; do
    local_model="${PENDING_EVAL_DIRS[$i]}"
    local_gt="${PENDING_EVAL_GT[$i]}"
    local_name="${PENDING_EVAL_NAMES[$i]}"

    # Skip if eval already done
    if [ "$SKIP_EXISTING" = true ] && [ -f "$local_model/benchmark_report.json" ]; then
        echo "  [EVAL SKIP] $local_name — already has report"
        CPU_COMPLETED=$((CPU_COMPLETED + 1))
        continue
    fi

    _wait_for_cpu_slot

    gt_arg=""
    [ -n "$local_gt" ] && gt_arg="--gt_mesh $local_gt"

    (
        CUDA_VISIBLE_DEVICES="" $PYTHON3 "$EVAL_SCRIPT" \
            --output_dir "$local_model" \
            $gt_arg \
            --iteration "$ITERATIONS" > "$local_model/eval.log" 2>&1
    ) &
    EVAL_RUNNING_PIDS+=($!)
    EVAL_RUNNING_NAMES+=("$local_name")
    echo "  [EVAL] Launched: $local_name (PID $!)"
done

# Wait for remaining CPU evals
for i in "${!EVAL_RUNNING_PIDS[@]}"; do
    pid="${EVAL_RUNNING_PIDS[$i]}" name="${EVAL_RUNNING_NAMES[$i]}"
    if wait "$pid"; then
        echo "  [EVAL DONE] $name"
        CPU_COMPLETED=$((CPU_COMPLETED + 1))
    else
        echo "  [EVAL FAIL] $name"
        CPU_FAILED=$((CPU_FAILED + 1))
    fi
done

# ============================================================================
# Summary
# ============================================================================
END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))
echo ""
echo "============================================================"
echo "Benchmark Sweep Complete"
echo "============================================================"
echo "  Total time:   ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  GPU jobs:     $CURRENT_JOB  (completed: $COMPLETED, failed: ${#FAILED_JOBS[@]})"
echo "  CPU evals:    $((CPU_COMPLETED + CPU_FAILED))  (completed: $CPU_COMPLETED, failed: $CPU_FAILED)"

if [ ${#FAILED_JOBS[@]} -gt 0 ]; then
    echo ""
    echo "Failed jobs:"
    for j in "${FAILED_JOBS[@]}"; do echo "  - $j"; done
fi

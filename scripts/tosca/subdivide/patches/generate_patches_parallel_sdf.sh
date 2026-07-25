#!/bin/bash
#
# Generate SDF training patches for all 8 TOSCA animals in parallel.
#
# Auto-detects idle gipdeep nodes via snode and round-robins one srun per
# animal (cat, centaur, david, dog, horse, michael, victoria, wolf).
# All 8 jobs run in the background; the script waits for all to finish,
# then automatically triggers validate_patches_sdf.sh which runs per-shape
# validation and, if every animal passes, launches training.
#
# Per-animal configs:
#   DataSets/configs/tosca/subdivide/tosca_{animal}_ncc_3d_sdf.yaml
#
# Output directories:
#   TrainData/datasets/gaussian_patches/tosca_{animal}_ncc_3d_subdivide_sdf/
#
# USAGE:
#   bash scripts/tosca/subdivide/patches/generate_patches_parallel_sdf.sh [options]
#
# OPTIONS:
#   --cpus N            CPUs per srun (default: 16)
#   --time HH:MM:SS     SLURM time limit per job (default: 08:00:00)
#   --min_free_cpus N   Min free CPUs to consider a node (default: 16)
#   --node NAME         Pin all jobs to this single node (disables auto-detect)
#   --animals LIST      Comma-separated subset of animals (default: all 8)
#   --rings LIST        Space-separated ring numbers to generate (default: 3)
#   --no_validate       Skip validation + training after generation
#   --train_node NAME   Node for training job if auto-launched (default: gipdeep10)
#   --dry_run           Print commands without executing

set -e

CPUS=16
TIME="08:00:00"
MIN_FREE_CPUS=16
NODE_OVERRIDE=""
ANIMALS_ARG=""
RINGS="3"
NO_VALIDATE=false
DRY_RUN=false
TRAIN_NODE="gipdeep10"
CONDA_ENV="geo_splat"

ALL_ANIMALS=(cat centaur david dog horse michael victoria wolf)

while [[ $# -gt 0 ]]; do
    case $1 in
        --cpus)           CPUS="$2";           shift 2 ;;
        --time)           TIME="$2";           shift 2 ;;
        --min_free_cpus)  MIN_FREE_CPUS="$2";  shift 2 ;;
        --node)           NODE_OVERRIDE="$2";  shift 2 ;;
        --animals)        ANIMALS_ARG="$2";    shift 2 ;;
        --rings)          RINGS="$2";          shift 2 ;;
        --no_validate)    NO_VALIDATE=true;    shift   ;;
        --train_node)     TRAIN_NODE="$2";     shift 2 ;;
        --dry_run)        DRY_RUN=true;        shift   ;;
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
GENERATE_SCRIPT="DataSets/create_tosca_training_patches.py"
VALIDATE_SCRIPT="scripts/tosca/subdivide/validate/validate_patches_sdf.sh"

# ── Animal list ───────────────────────────────────────────────────────────────
if [ -n "$ANIMALS_ARG" ]; then
    IFS=',' read -ra ANIMALS <<< "$ANIMALS_ARG"
else
    ANIMALS=("${ALL_ANIMALS[@]}")
fi

# ── Node selection: build node→free_cpus map ─────────────────────────────────
declare -A NODE_FREE_CPUS
NODE_LIST=()

if [ -n "$NODE_OVERRIDE" ]; then
    # Single node override: read its free CPUs from snode, fall back to CPUS
    free_on_override=$(snode 2>/dev/null \
        | awk -v node="$NODE_OVERRIDE" '
            $1 == node {
                for (i=1; i<=NF; i++) {
                    if ($i == "Free:") { print $(i+1); exit }
                }
            }')
    NODE_FREE_CPUS["$NODE_OVERRIDE"]="${free_on_override:-$CPUS}"
    NODE_LIST=("$NODE_OVERRIDE")
else
    while IFS= read -r line; do
        node=$(echo "$line" | awk '{print $1}')
        free=$(echo "$line" | awk '{for(i=1;i<=NF;i++) if($i=="Free:") {print $(i+1); exit}}')
        NODE_FREE_CPUS["$node"]="$free"
        NODE_LIST+=("$node")
    done < <(
        snode 2>/dev/null \
          | awk -v min_cpus="$MIN_FREE_CPUS" '
              /^gipdeep/ {
                  for (i=1; i<=NF; i++) {
                      if ($i == "Free:") { free=$(i+1); break }
                  }
                  if (free+0 >= min_cpus+0) print $0
              }
            '
    )
fi

if [ ${#NODE_LIST[@]} -eq 0 ]; then
    echo "WARNING: No nodes with ≥ $MIN_FREE_CPUS free CPUs found. Falling back to gipdeep12."
    NODE_LIST=("gipdeep12")
    NODE_FREE_CPUS["gipdeep12"]="$CPUS"
fi

echo "============================================================"
echo "Generate SDF TOSCA Patches (parallel, all 8 animals)"
echo "============================================================"
echo "  Animals:     ${ANIMALS[*]}"
echo "  Nodes pool:"
for n in "${NODE_LIST[@]}"; do
    echo "    $n  (${NODE_FREE_CPUS[$n]} free CPUs)"
done
echo "  Time/job:    $TIME"
echo "  Rings:       $RINGS"
echo "  Conda env:   $CONDA_ENV"
echo "  Validate:    $([ "$NO_VALIDATE" = true ] && echo no || echo yes)"
echo ""

# ── Launch one srun per animal ────────────────────────────────────────────────
PIDS=()
for i in "${!ANIMALS[@]}"; do
    animal="${ANIMALS[$i]}"
    node="${NODE_LIST[$((i % ${#NODE_LIST[@]}))]}"
    job_cpus="${NODE_FREE_CPUS[$node]:-$CPUS}"
    config="DataSets/configs/tosca/subdivide/tosca_${animal}_ncc_3d_sdf.yaml"
    config_path="$PROJECT_ROOT/$config"

    if [ ! -f "$config_path" ] && [ "$DRY_RUN" = false ]; then
        echo "ERROR: Config not found: $config_path"
        exit 1
    fi

    INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
python $GENERATE_SCRIPT --config $config --rings $RINGS && \
echo '[${animal}] patch generation complete'"

    SRUN_CMD="srun --nodelist=$node --cpus-per-task=$job_cpus --time=$TIME bash -c '$INNER_CMD'"

    echo "  [$animal] → $node  (${job_cpus} CPUs)"
    if [ "$DRY_RUN" = true ]; then
        echo "    [DRY RUN] $SRUN_CMD"
    else
        eval "$SRUN_CMD" &
        PIDS+=("$!:$animal")
    fi
done

if [ "$DRY_RUN" = true ]; then
    echo ""
    echo "[DRY RUN] – nothing executed."
    exit 0
fi

# ── Wait for all jobs ─────────────────────────────────────────────────────────
echo ""
echo "All ${#ANIMALS[@]} jobs launched. Waiting for completion..."
echo ""

START_TIME=$(date +%s)
FAILED_ANIMALS=()
for entry in "${PIDS[@]}"; do
    pid="${entry%%:*}"
    animal="${entry##*:}"
    if wait "$pid"; then
        echo "  [$animal] done"
    else
        echo "  [$animal] FAILED (exit code $?)"
        FAILED_ANIMALS+=("$animal")
    fi
done

END_TIME=$(date +%s)
ELAPSED=$((END_TIME - START_TIME))

echo ""
echo "============================================================"
echo "Generation Summary"
echo "============================================================"
echo "  Total time:  ${ELAPSED}s ($(( ELAPSED / 60 ))m $(( ELAPSED % 60 ))s)"
echo "  Animals:     ${#ANIMALS[@]}"
echo "  Failed:      ${#FAILED_ANIMALS[@]}"

if [ ${#FAILED_ANIMALS[@]} -gt 0 ]; then
    echo ""
    echo "Failed animals:"
    for a in "${FAILED_ANIMALS[@]}"; do
        echo "  - $a"
    done
    echo ""
    echo "Fix the failures above before running validation."
    exit 1
fi

echo ""
echo "All animals completed successfully."

# ── Trigger validation (and auto-launch training if all pass) ─────────────────
if [ "$NO_VALIDATE" = false ]; then
    echo ""
    echo "Triggering validation..."
    bash "$PROJECT_ROOT/$VALIDATE_SCRIPT" --train_node "$TRAIN_NODE"
else
    echo ""
    echo "(--no_validate set — skipping validation and training)"
    echo "Run manually:"
    echo "  bash $VALIDATE_SCRIPT"
fi

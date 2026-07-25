#!/bin/bash
#
# Validate SDF TOSCA patch files for all 8 animals in parallel.
# Dispatches one srun per animal, waits for all, reads JSON reports,
# and auto-launches training if every animal passes.
#
# USAGE:
#   bash scripts/tosca/subdivide/validate/validate_patches_sdf.sh [options]
#
# OPTIONS:
#   --node NAME         SLURM node (default: auto-detect via snode)
#   --cpus N            CPUs per validation srun (default: 2)
#   --time HH:MM:SS     SLURM time limit per job (default: 00:30:00)
#   --report_dir DIR    Directory for JSON reports (default: reports/tosca_patches_sdf_validation)
#   --no_train          Skip auto-launching training even if all pass
#   --train_node NAME   Node for training job (default: gipdeep10)
#   --dry_run           Print commands without executing

set -e

CPUS=2
TIME="00:30:00"
REPORT_DIR="reports/tosca_patches_sdf_validation"
NO_TRAIN=false
DRY_RUN=false
NODE_OVERRIDE=""
TRAIN_NODE="gipdeep10"
CONDA_ENV="geo_splat"

ANIMALS=(cat centaur david dog horse michael victoria wolf)

while [[ $# -gt 0 ]]; do
    case $1 in
        --node)       NODE_OVERRIDE="$2"; shift 2 ;;
        --cpus)       CPUS="$2";          shift 2 ;;
        --time)       TIME="$2";          shift 2 ;;
        --report_dir) REPORT_DIR="$2";    shift 2 ;;
        --no_train)   NO_TRAIN=true;      shift   ;;
        --train_node) TRAIN_NODE="$2";    shift 2 ;;
        --dry_run)    DRY_RUN=true;       shift   ;;
        --help|-h)
            sed -n '2,/^$/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1"; exit 1 ;;
    esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
VALIDATE_SCRIPT="scripts/tosca/subdivide/validate/validate_patches_sdf.py"
TRAIN_SCRIPT="scripts/tosca/subdivide/train_model/train_combined_tosca_subdivide_sdf.sh"

# ── Node selection ───────────────────────────────────────────────────────────
if [ -n "$NODE_OVERRIDE" ]; then
    NODE_LIST=("$NODE_OVERRIDE")
else
    # Parse snode: pick nodes with ≥ CPUS free CPUs
    mapfile -t NODE_LIST < <(
        snode 2>/dev/null \
          | awk -v min_cpus="$CPUS" '
              /^gipdeep/ {
                  # Line format: NodeName    Used: N Free: N Total: N    ...
                  for (i=1; i<=NF; i++) {
                      if ($i == "Free:") { free=$(i+1); break }
                  }
                  if (free+0 >= min_cpus+0) print $1
              }
            '
    )
fi

if [ ${#NODE_LIST[@]} -eq 0 ]; then
    echo "WARNING: No nodes with ≥ $CPUS free CPUs found. Falling back to gipdeep12."
    NODE_LIST=("gipdeep12")
fi

echo "============================================================"
echo "Validate SDF TOSCA Patches"
echo "============================================================"
echo "  Animals:     ${ANIMALS[*]}"
echo "  Nodes pool:  ${NODE_LIST[*]}"
echo "  CPUs/job:    $CPUS"
echo "  Time:        $TIME"
echo "  Report dir:  $REPORT_DIR"
echo ""

mkdir -p "$PROJECT_ROOT/$REPORT_DIR"

# ── Dispatch one srun per animal ─────────────────────────────────────────────
PIDS=()
for i in "${!ANIMALS[@]}"; do
    animal="${ANIMALS[$i]}"
    node="${NODE_LIST[$((i % ${#NODE_LIST[@]}))]}"

    INNER_CMD="cd $PROJECT_ROOT && \
source \$(conda info --base)/etc/profile.d/conda.sh && \
conda activate $CONDA_ENV && \
python $VALIDATE_SCRIPT \
    --animal $animal \
    --output_dir $REPORT_DIR \
    --project_root $PROJECT_ROOT"

    SRUN_CMD="srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME bash -c '$INNER_CMD'"

    echo "  [$animal] → $node"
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

echo ""
echo "Waiting for all validation jobs to finish..."
FAILED_ANIMALS=()
for entry in "${PIDS[@]}"; do
    pid="${entry%%:*}"
    animal="${entry##*:}"
    if ! wait "$pid"; then
        echo "  [$animal] srun exited with error"
        FAILED_ANIMALS+=("$animal")
    fi
done

# ── Read JSON reports ─────────────────────────────────────────────────────────
echo ""
echo "============================================================"
echo "Validation Summary"
echo "============================================================"

ALL_PASS=true
for animal in "${ANIMALS[@]}"; do
    report_file="$PROJECT_ROOT/$REPORT_DIR/${animal}_report.json"
    if [ ! -f "$report_file" ]; then
        echo "  [$animal] MISSING report — $report_file not found"
        ALL_PASS=false
        continue
    fi

    # Use python to read the JSON (avoids jq dependency)
    status=$(python3 -c "
import json, sys
with open('$report_file') as f:
    r = json.load(f)
print(r.get('status', 'UNKNOWN'))
" 2>/dev/null || echo "ERROR")

    if [ "$status" = "PASS" ]; then
        echo "  [$animal] PASS"
    else
        echo "  [$animal] $status"
        ALL_PASS=false
        # Print errors from the report
        python3 -c "
import json
with open('$report_file') as f:
    r = json.load(f)
for e in r.get('errors', []):
    print('    ERROR:', e)
" 2>/dev/null || true
    fi
done

echo ""
if [ "$ALL_PASS" = true ]; then
    echo "All 8 animals PASSED validation."
    if [ "$NO_TRAIN" = true ]; then
        echo "(--no_train set — skipping auto-launch of training)"
    else
        echo "Auto-launching training..."
        bash "$PROJECT_ROOT/$TRAIN_SCRIPT" --node "$TRAIN_NODE"
    fi
else
    echo "One or more animals FAILED. Fix issues before training."
    echo "Reports in: $PROJECT_ROOT/$REPORT_DIR/"
    exit 1
fi

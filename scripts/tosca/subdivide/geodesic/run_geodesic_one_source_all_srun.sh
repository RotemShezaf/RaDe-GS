#!/bin/bash
#
# run_geodesic_one_source_all_srun.sh — Run MMP geodesic (1 source) for every
# TOSCA output in a sources-txt file.  One srun per output, dispatched in
# parallel.  Nodes and CPUs are determined dynamically from SLURM idle counts,
# then jobs are assigned proportionally (more idle CPUs → more cpus-per-task).
#
# Outputs that already have a gt_partial/*.npz are skipped by default.
#
# After all jobs finish, validates each output for reasonable geodesic values.
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/run_geodesic_one_source_all_srun.sh \
#       --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#
# OPTIONS:
#   --sources_txt FILE       Sources txt file (required)
#   --nodes LIST             Comma-separated node list (default: auto from sinfo)
#   --min_idle N             Minimum idle CPUs to include a node (default: 10)
#   --cpus N                 Fixed CPUs per srun (overrides auto; default: auto)
#   --time TIME              SLURM time limit (default: 06:00:00)
#   --num_sources N          Number of FPS sources (default: 1)
#   --max_gauss_dist F       Max Gaussian-to-mesh distance for source filter (default: 0.8)
#   --shapes LIST            Comma-separated shape filter (default: all)
#   --skip_done              Skip outputs that already have gt_partial/*.npz (default: true)
#   --force                  Re-run all outputs even if already done
#   --dry_run                Print srun commands without executing
#   --log_dir DIR            Directory for per-job log files (default: /tmp/tosca_geo_logs)
#   --help|-h                Show this help text

set -euo pipefail

# ============================================================================
# Defaults
# ============================================================================
SOURCES_TXT=""
NODES_ARG=""        # empty = auto-detect from sinfo
MIN_IDLE=10
CPUS_FIXED=""       # empty = auto proportional
TIME="06:00:00"
NUM_SOURCES=1
MAX_GAUSS_DIST="0.8"
SHAPES_FILTER=""
SKIP_DONE=true
DRY_RUN=false
LOG_DIR="/tmp/tosca_geo_logs"

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --sources_txt)    SOURCES_TXT="$2";    shift 2 ;;
        --nodes)          NODES_ARG="$2";      shift 2 ;;
        --min_idle)       MIN_IDLE="$2";       shift 2 ;;
        --cpus)           CPUS_FIXED="$2";     shift 2 ;;
        --time)           TIME="$2";           shift 2 ;;
        --num_sources)    NUM_SOURCES="$2";    shift 2 ;;
        --max_gauss_dist) MAX_GAUSS_DIST="$2"; shift 2 ;;
        --shapes)         SHAPES_FILTER="$2";  shift 2 ;;
        --force)          SKIP_DONE=false;     shift   ;;
        --skip_done)      SKIP_DONE=true;      shift   ;;
        --dry_run)        DRY_RUN=true;        shift   ;;
        --log_dir)        LOG_DIR="$2";        shift 2 ;;
        --help|-h)
            sed -n '2,/^set -euo/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$SOURCES_TXT" ]; then
    echo "Error: --sources_txt is required." >&2; exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$PROJECT_ROOT"

[[ "$SOURCES_TXT" = /* ]] || SOURCES_TXT="$PROJECT_ROOT/$SOURCES_TXT"
if [ ! -f "$SOURCES_TXT" ]; then
    echo "Error: sources_txt not found: $SOURCES_TXT" >&2; exit 1
fi

COMPUTE_SCRIPT="$PROJECT_ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
PYTHON="/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python"
[ ! -f "$PYTHON" ] && PYTHON="$(which python3)"

mkdir -p "$LOG_DIR"

# ============================================================================
# Build node → idle-CPU map from sinfo (or use explicit list)
# ============================================================================
declare -A NODE_IDLE=()
declare -a NODES=()

if [ -n "$NODES_ARG" ]; then
    # Explicit list: query idle for each
    IFS=',' read -ra _explicit <<< "$NODES_ARG"
    for n in "${_explicit[@]}"; do
        idle=$(sinfo -o "%N %C" --Node 2>/dev/null | grep "^${n} " | \
               awk '{split($2,a,"/"); print a[2]}' | head -1)
        idle="${idle:-0}"
        NODE_IDLE["$n"]="$idle"
        NODES+=("$n")
    done
else
    # Auto-detect: all nodes with >= MIN_IDLE idle CPUs
    while IFS= read -r line; do
        node=$(echo "$line" | awk '{print $1}')
        idle=$(echo "$line" | awk '{split($2,a,"/"); print a[2]}')
        if [ -n "$node" ] && [ "${idle:-0}" -ge "$MIN_IDLE" ]; then
            NODE_IDLE["$node"]="$idle"
            NODES+=("$node")
        fi
    done < <(sinfo -o "%N %C" --Node 2>/dev/null | grep "^gipdeep" | sort -u -k1,1)
fi

N_NODES=${#NODES[@]}
if [ "$N_NODES" -eq 0 ]; then
    echo "Error: no nodes found with >= $MIN_IDLE idle CPUs." >&2; exit 1
fi

echo "Available nodes:"
for n in "${NODES[@]}"; do
    echo "  $n: ${NODE_IDLE[$n]} idle CPUs"
done

# ============================================================================
# Build job list (skip already-done if SKIP_DONE)
# ============================================================================
declare -a BUILD_SHAPE=()
declare -a BUILD_OUT=()
declare -a BUILD_LABEL=()

declare -A _ALLOWED=()
if [ -n "$SHAPES_FILTER" ]; then
    IFS=',' read -ra _sa <<< "$SHAPES_FILTER"
    for s in "${_sa[@]}"; do _ALLOWED["$s"]=1; done
fi

SKIPPED_DONE=0
while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    gauss_out="$line"
    shape="$(echo "$gauss_out" | grep -oP '[^/]+_texture/\K[a-z]+[0-9]+(?=/)')"
    if [ -z "$shape" ]; then
        echo "  Warning: cannot extract shape from: $gauss_out" >&2; continue
    fi
    if [ "${#_ALLOWED[@]}" -gt 0 ] && [ -z "${_ALLOWED[$shape]+_}" ]; then continue; fi
    if [ ! -d "$gauss_out/point_cloud" ]; then
        echo "  Warning: missing point_cloud/: $gauss_out" >&2; continue
    fi
    # Skip if already done
    if [ "$SKIP_DONE" = true ]; then
        if ls "$gauss_out/geodesic_distance/gt_partial/"*.npz 2>/dev/null | head -1 | grep -q npz; then
            SKIPPED_DONE=$(( SKIPPED_DONE + 1 ))
            continue
        fi
    fi
    BUILD_SHAPE+=("$shape")
    BUILD_OUT+=("$gauss_out")
    BUILD_LABEL+=("${gauss_out#$PROJECT_ROOT/}")
done < "$SOURCES_TXT"

TOTAL=${#BUILD_SHAPE[@]}
if [ "$TOTAL" -eq 0 ]; then
    echo "No outputs to process (skipped already-done: $SKIPPED_DONE)."; exit 0
fi

# ============================================================================
# Assign CPUs per node proportionally, then assign each job to a node
# ============================================================================
# Total idle across selected nodes
TOTAL_IDLE=0
for n in "${NODES[@]}"; do TOTAL_IDLE=$(( TOTAL_IDLE + NODE_IDLE[$n] )); done

# Jobs per node: proportional to idle CPUs (at least 1)
declare -A NODE_JOBS=()
assigned=0
for i in "${!NODES[@]}"; do
    n="${NODES[$i]}"
    if [ $i -eq $(( N_NODES - 1 )) ]; then
        # Last node gets remainder
        NODE_JOBS["$n"]=$(( TOTAL - assigned ))
    else
        frac=$(( NODE_IDLE[$n] * TOTAL / TOTAL_IDLE ))
        [ "$frac" -lt 1 ] && frac=1
        NODE_JOBS["$n"]="$frac"
        assigned=$(( assigned + frac ))
    fi
done

# CPUs per srun per node: use all available idle (or fixed if --cpus set)
declare -A NODE_CPUS=()
for n in "${NODES[@]}"; do
    if [ -n "$CPUS_FIXED" ]; then
        NODE_CPUS["$n"]="$CPUS_FIXED"
    else
        # Use all idle CPUs on this node (each node runs 1+ jobs in parallel)
        # Divide by jobs_on_node so each job gets a fair share
        jobs_here="${NODE_JOBS[$n]}"
        [ "$jobs_here" -lt 1 ] && jobs_here=1
        cpus_each=$(( NODE_IDLE[$n] / jobs_here ))
        [ "$cpus_each" -lt 4 ] && cpus_each=4
        NODE_CPUS["$n"]="$cpus_each"
    fi
done

# Build per-job node assignment
declare -a JOB_NODES=()
for n in "${NODES[@]}"; do
    for (( k=0; k<NODE_JOBS[$n]; k++ )); do
        JOB_NODES+=("$n")
    done
done

# ============================================================================
# Print plan
# ============================================================================
echo ""
echo "============================================================"
echo "TOSCA Geodesic — one-source srun launcher"
echo "============================================================"
echo "  Sources txt:      $SOURCES_TXT"
echo "  Outputs to run:   $TOTAL  (skipped already-done: $SKIPPED_DONE)"
echo "  Time limit:       $TIME"
echo "  Num sources:      $NUM_SOURCES"
echo "  Max gauss dist:   $MAX_GAUSS_DIST"
echo "  Shapes filter:    ${SHAPES_FILTER:-all}"
echo "  Log dir:          $LOG_DIR"
echo ""
echo "Node assignment:"
for n in "${NODES[@]}"; do
    echo "  $n: idle=${NODE_IDLE[$n]}  jobs=${NODE_JOBS[$n]}  cpus_per_job=${NODE_CPUS[$n]}"
done
echo ""

# ============================================================================
# Launch all srun commands in parallel
# ============================================================================
declare -a ALL_PIDS=()
declare -a ALL_LABELS=()
declare -a ALL_LOGS=()

START_TIME=$(date +%s)

echo "============================================================"
echo "Launching $TOTAL srun jobs"
echo "============================================================"
echo ""

for i in "${!BUILD_SHAPE[@]}"; do
    shape="${BUILD_SHAPE[$i]}"
    gauss_out="${BUILD_OUT[$i]}"
    label="${BUILD_LABEL[$i]}"
    node="${JOB_NODES[$i]:-${NODES[$(( i % N_NODES ))]}}"
    cpus="${NODE_CPUS[$node]:-8}"

    safe_label="$(echo "$label" | tr '/' '_')"
    log_file="$LOG_DIR/${safe_label}.log"

    cmd="$PYTHON $COMPUTE_SCRIPT \
        --gaussian_output $gauss_out \
        --shape $shape \
        --data_root TrainData/TOSCA/processed \
        --mesh_type gt \
        --embed_gaussians \
        --num_sources $NUM_SOURCES \
        --geodesic_method mmp \
        --n_jobs $cpus \
        --max_gauss_mesh_dist_for_source $MAX_GAUSS_DIST"

    echo "  [$(( i+1 ))/$TOTAL] node=$node  cpus=$cpus  $label"

    if [ "$DRY_RUN" = true ]; then
        echo "    srun --nodelist=$node --cpus-per-task=$cpus --time=$TIME $cmd > $log_file 2>&1 &"
        continue
    fi

    srun --nodelist="$node" \
         --cpus-per-task="$cpus" \
         --time="$TIME" \
         --job-name="tgeo_${shape}" \
         --output="$log_file" \
         --error="$log_file" \
         $cmd &

    ALL_PIDS+=("$!")
    ALL_LABELS+=("$label")
    ALL_LOGS+=("$log_file")
done

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] — nothing executed."
    exit 0
fi

echo ""
echo "All $TOTAL srun jobs dispatched.  Waiting for completion ..."
echo "(Live logs in: $LOG_DIR)"
echo ""

# ============================================================================
# Wait for all jobs
# ============================================================================
FAILED=()
for i in "${!ALL_PIDS[@]}"; do
    pid="${ALL_PIDS[$i]}"
    label="${ALL_LABELS[$i]}"
    rc=0; wait "$pid" || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "  ✓ $label"
    else
        echo "  ✗ $label  (exit=$rc, log=${ALL_LOGS[$i]})"
        FAILED+=("$label")
    fi
done

END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))
echo ""
echo "============================================================"
echo "All jobs finished  (${ELAPSED}s = $(( ELAPSED/60 ))m $(( ELAPSED%60 ))s)"
echo "  Success: $(( TOTAL - ${#FAILED[@]} ))  Failed: ${#FAILED[@]}"
echo "============================================================"
if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "FAILED:"; for f in "${FAILED[@]}"; do echo "  $f"; done
fi
echo ""

# ============================================================================
# Validate geodesic distances
# ============================================================================
echo "============================================================"
echo "Validating geodesic distances"
echo "============================================================"
echo ""

PASS=0; FAIL=0; MISSING=0
# Include ALL sources (done earlier + newly run)
while IFS= read -r gauss_out; do
    [[ -z "$gauss_out" || "$gauss_out" == \#* ]] && continue
    label="${gauss_out#$PROJECT_ROOT/}"
    geo_dir="$gauss_out/geodesic_distance"
    merged="$geo_dir/gt_geodesic.npz"
    partials_dir="$geo_dir/gt_partial"

    npz_to_check=""
    if [ -f "$merged" ]; then
        npz_to_check="$merged"
    elif [ -d "$partials_dir" ]; then
        npz_to_check="$(ls "$partials_dir"/*.npz 2>/dev/null | head -1)"
    fi

    if [ -z "$npz_to_check" ] || [ ! -f "$npz_to_check" ]; then
        echo "  MISSING  $label"
        MISSING=$(( MISSING + 1 ))
        continue
    fi

    result="$($PYTHON - "$npz_to_check" "$NUM_SOURCES" 2>&1 <<'PYEOF'
import sys, numpy as np
npz_path, n_sources_str = sys.argv[1], sys.argv[2]
n_sources = int(n_sources_str)
try:
    d = np.load(npz_path, allow_pickle=True)
    geo = None
    for key in ("geodesic_distances", "distances", "gt_geodesic"):
        if key in d:
            geo = d[key]; break
    if geo is None:
        for key in d.files:
            arr = d[key]
            if arr.dtype.kind == 'f' and arr.ndim >= 1:
                geo = arr; break
    if geo is None:
        print(f"FAIL no_float_array keys={list(d.files)}"); sys.exit(1)

    n_inf  = int(np.isinf(geo).sum())
    n_nan  = int(np.isnan(geo).sum())
    finite = geo[np.isfinite(geo)]
    n_neg  = int((finite < 0).sum())
    fmin   = float(finite.min()) if len(finite) > 0 else float('nan')
    fmax   = float(finite.max()) if len(finite) > 0 else float('nan')
    fmean  = float(finite.mean()) if len(finite) > 0 else float('nan')

    issues = []
    if n_nan > 0:                         issues.append(f"nan={n_nan}")
    if n_neg > 0:                         issues.append(f"neg={n_neg}")
    if len(finite) == 0:                  issues.append("all_inf")
    if fmax > 1000:                       issues.append(f"max_too_large={fmax:.2e}")
    if fmean < 1e-8 and len(finite) > 0: issues.append(f"mean_near_zero={fmean:.2e}")
    # all_zero_rows: only flag if MORE than n_sources rows are all-zero
    # (with n_sources=1, the single source row itself has 0 at src vertex — expected)
    if geo.ndim == 2 and geo.shape[0] > n_sources:
        all_zero_rows = int((geo.min(axis=1) == 0).sum())
        if all_zero_rows > n_sources:
            issues.append(f"all_zero_rows={all_zero_rows}/{geo.shape[0]}")

    tag = "FAIL" if issues else "PASS"
    print(f"{tag} shape={geo.shape} range=[{fmin:.3e},{fmax:.3e}] mean={fmean:.3e} inf={n_inf}"
          + (f"  [{' '.join(issues)}]" if issues else ""))
except Exception as e:
    print(f"FAIL exception: {e}"); sys.exit(1)
PYEOF
)"
    if echo "$result" | grep -q "^PASS"; then
        echo "  PASS     $label  — $result"
        PASS=$(( PASS + 1 ))
    else
        echo "  FAIL     $label  — $result"
        FAIL=$(( FAIL + 1 ))
    fi
done < "$SOURCES_TXT"

echo ""
echo "============================================================"
echo "Validation summary"
echo "============================================================"
echo "  PASS:    $PASS"
echo "  FAIL:    $FAIL"
echo "  MISSING: $MISSING"
if [ $(( FAIL + MISSING )) -eq 0 ]; then
    echo ""; echo "All geodesic distances look reasonable."
else
    echo ""; echo "Some outputs need attention. Check logs in: $LOG_DIR"
fi
#
# run_geodesic_one_source_all_srun.sh — Run MMP geodesic (1 source) for every
# TOSCA output in a sources-txt file, one separate srun per output, spread
# across SLURM nodes in round-robin order.  All sruns run in parallel.
#
# After all jobs finish, validates each output for a reasonable gt_geodesic.npz
# (finite distances, sane range, no all-zero rows).
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/run_geodesic_one_source_all_srun.sh \
#       --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#
# OPTIONS:
#   --sources_txt FILE       Sources txt file (required)
#   --nodes LIST             Comma-separated node list (default: gipdeep6,7,9,10,11,12,13,14)
#   --cpus N                 CPUs per srun task (default: 40)
#   --time TIME              SLURM time limit (default: 06:00:00)
#   --num_sources N          Number of FPS sources (default: 1)
#   --max_gauss_dist F       Max Gaussian-to-mesh distance for source filter (default: 0.8)
#   --shapes LIST            Comma-separated shape filter (default: all)
#   --dry_run                Print srun commands without executing
#   --log_dir DIR            Directory for per-job log files (default: /tmp/tosca_geo_logs)
#   --help|-h                Show this help text

set -euo pipefail

# ============================================================================
# Defaults
# ============================================================================
SOURCES_TXT=""
NODES_ARG="gipdeep6,gipdeep7,gipdeep9,gipdeep10,gipdeep11,gipdeep12,gipdeep13,gipdeep14"
CPUS=40
TIME="06:00:00"
NUM_SOURCES=1
MAX_GAUSS_DIST="0.8"
SHAPES_FILTER=""
DRY_RUN=false
LOG_DIR="/tmp/tosca_geo_logs"

# ============================================================================
# Parse arguments
# ============================================================================
while [[ $# -gt 0 ]]; do
    case $1 in
        --sources_txt)    SOURCES_TXT="$2";    shift 2 ;;
        --nodes)          NODES_ARG="$2";      shift 2 ;;
        --cpus)           CPUS="$2";           shift 2 ;;
        --time)           TIME="$2";           shift 2 ;;
        --num_sources)    NUM_SOURCES="$2";    shift 2 ;;
        --max_gauss_dist) MAX_GAUSS_DIST="$2"; shift 2 ;;
        --shapes)         SHAPES_FILTER="$2";  shift 2 ;;
        --dry_run)        DRY_RUN=true;        shift   ;;
        --log_dir)        LOG_DIR="$2";        shift 2 ;;
        --help|-h)
            sed -n '2,/^set -euo/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$SOURCES_TXT" ]; then
    echo "Error: --sources_txt is required." >&2
    exit 1
fi

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
cd "$PROJECT_ROOT"

[[ "$SOURCES_TXT" = /* ]] || SOURCES_TXT="$PROJECT_ROOT/$SOURCES_TXT"
if [ ! -f "$SOURCES_TXT" ]; then
    echo "Error: sources_txt not found: $SOURCES_TXT" >&2
    exit 1
fi

COMPUTE_SCRIPT="$PROJECT_ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
PYTHON="/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python"
[ ! -f "$PYTHON" ] && PYTHON="$(which python3)"

mkdir -p "$LOG_DIR"

# ============================================================================
# Build node array from comma-separated list
# ============================================================================
IFS=',' read -ra NODES <<< "$NODES_ARG"
N_NODES=${#NODES[@]}
echo "  Nodes (${N_NODES}): ${NODES[*]}"

# ============================================================================
# Build job list
# ============================================================================
declare -a BUILD_SHAPE=()
declare -a BUILD_OUT=()
declare -a BUILD_LABEL=()

# Optional shape filter lookup
declare -A _ALLOWED=()
if [ -n "$SHAPES_FILTER" ]; then
    IFS=',' read -ra _sa <<< "$SHAPES_FILTER"
    for s in "${_sa[@]}"; do _ALLOWED["$s"]=1; done
fi

while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    gauss_out="$line"
    shape="$(echo "$gauss_out" | grep -oP '[^/]+_texture/\K[a-z]+[0-9]+(?=/)')"
    if [ -z "$shape" ]; then
        echo "  Warning: cannot extract shape from: $gauss_out" >&2; continue
    fi
    if [ "${#_ALLOWED[@]}" -gt 0 ] && [ -z "${_ALLOWED[$shape]+_}" ]; then continue; fi
    if [ ! -d "$gauss_out/point_cloud" ]; then
        echo "  Warning: missing point_cloud/: $gauss_out" >&2; continue
    fi
    BUILD_SHAPE+=("$shape")
    BUILD_OUT+=("$gauss_out")
    BUILD_LABEL+=("${gauss_out#$PROJECT_ROOT/}")
done < "$SOURCES_TXT"

TOTAL=${#BUILD_SHAPE[@]}
if [ "$TOTAL" -eq 0 ]; then
    echo "No outputs to process."; exit 0
fi

# ============================================================================
# Print plan
# ============================================================================
echo "============================================================"
echo "TOSCA Geodesic — one-source srun launcher"
echo "============================================================"
echo "  Sources txt:      $SOURCES_TXT"
echo "  Outputs:          $TOTAL"
echo "  Nodes (${N_NODES}):   ${NODES[*]}"
echo "  CPUs / srun:      $CPUS"
echo "  Time limit:       $TIME"
echo "  Num sources:      $NUM_SOURCES"
echo "  Max gauss dist:   $MAX_GAUSS_DIST"
echo "  Shapes filter:    ${SHAPES_FILTER:-all}"
echo "  Log dir:          $LOG_DIR"
echo ""

# ============================================================================
# Launch all srun commands in parallel (round-robin across nodes)
# ============================================================================
declare -a ALL_PIDS=()
declare -a ALL_LABELS=()
declare -a ALL_LOGS=()

START_TIME=$(date +%s)

echo "============================================================"
echo "Launching $TOTAL srun jobs"
echo "============================================================"
echo ""

for i in "${!BUILD_SHAPE[@]}"; do
    shape="${BUILD_SHAPE[$i]}"
    gauss_out="${BUILD_OUT[$i]}"
    label="${BUILD_LABEL[$i]}"

    # Round-robin node assignment
    node="${NODES[$(( i % N_NODES ))]}"

    # Safe log filename: replace / with _
    safe_label="$(echo "$label" | tr '/' '_')"
    log_file="$LOG_DIR/${safe_label}.log"

    cmd="$PYTHON $COMPUTE_SCRIPT \
        --gaussian_output $gauss_out \
        --shape $shape \
        --data_root TrainData/TOSCA/processed \
        --mesh_type gt \
        --embed_gaussians \
        --num_sources $NUM_SOURCES \
        --geodesic_method mmp \
        --n_jobs $CPUS \
        --max_gauss_mesh_dist_for_source $MAX_GAUSS_DIST"

    echo "  [$(( i+1 ))/$TOTAL] node=$node  $label"

    if [ "$DRY_RUN" = true ]; then
        echo "    srun --nodelist=$node --cpus-per-task=$CPUS --time=$TIME \\"
        echo "         $cmd"
        echo "    > $log_file 2>&1 &"
        echo ""
        continue
    fi

    srun --nodelist="$node" \
         --cpus-per-task="$CPUS" \
         --time="$TIME" \
         --job-name="tgeo_${shape}" \
         --output="$log_file" \
         --error="$log_file" \
         $cmd &

    ALL_PIDS+=("$!")
    ALL_LABELS+=("$label")
    ALL_LOGS+=("$log_file")
done

if [ "$DRY_RUN" = true ]; then
    echo "[DRY RUN] — nothing executed."
    exit 0
fi

echo ""
echo "All $TOTAL srun jobs dispatched.  Waiting for completion ..."
echo "(Live logs in: $LOG_DIR)"
echo ""

# ============================================================================
# Wait for all jobs and collect results
# ============================================================================
FAILED=()
for i in "${!ALL_PIDS[@]}"; do
    pid="${ALL_PIDS[$i]}"
    label="${ALL_LABELS[$i]}"
    rc=0
    wait "$pid" || rc=$?
    if [ "$rc" -eq 0 ]; then
        echo "  ✓ $label"
    else
        echo "  ✗ $label  (exit=$rc, log=${ALL_LOGS[$i]})"
        FAILED+=("$label")
    fi
done

END_TIME=$(date +%s)
ELAPSED=$(( END_TIME - START_TIME ))
echo ""
echo "============================================================"
echo "All jobs finished  (${ELAPSED}s)"
echo "  Success: $(( TOTAL - ${#FAILED[@]} ))  Failed: ${#FAILED[@]}"
echo "============================================================"
echo ""

if [ "${#FAILED[@]}" -gt 0 ]; then
    echo "FAILED outputs:"
    for f in "${FAILED[@]}"; do echo "  $f"; done
    echo ""
fi

# ============================================================================
# Validate geodesic distances
# ============================================================================
echo "============================================================"
echo "Validating geodesic distances"
echo "============================================================"
echo ""

PASS=0; FAIL=0; MISSING=0

for i in "${!BUILD_OUT[@]}"; do
    gauss_out="${BUILD_OUT[$i]}"
    label="${BUILD_LABEL[$i]}"
    geo_dir="$gauss_out/geodesic_distance"

    # Accept either final merged file or partial directory
    merged="$geo_dir/gt_geodesic.npz"
    partials_dir="$geo_dir/gt_partial"

    # Find the npz to validate
    npz_to_check=""
    if [ -f "$merged" ]; then
        npz_to_check="$merged"
    elif [ -d "$partials_dir" ]; then
        npz_to_check="$(ls "$partials_dir"/*.npz 2>/dev/null | head -1)"
    fi

    if [ -z "$npz_to_check" ] || [ ! -f "$npz_to_check" ]; then
        echo "  MISSING  $label  (no npz found in $geo_dir)"
        MISSING=$(( MISSING + 1 ))
        continue
    fi

    result="$($PYTHON - "$npz_to_check" "$label" 2>&1 <<'PYEOF'
import sys, numpy as np
npz_path, label = sys.argv[1], sys.argv[2]
try:
    d = np.load(npz_path, allow_pickle=True)
    # Try to find the geodesic distance array
    geo = None
    for key in ("geodesic_distances", "distances", "gt_geodesic"):
        if key in d:
            geo = d[key]
            break
    if geo is None:
        # fallback: first float array
        for key in d.files:
            arr = d[key]
            if arr.dtype.kind == 'f' and arr.ndim >= 1:
                geo = arr; break
    if geo is None:
        print(f"FAIL no_float_array keys={list(d.files)}")
        sys.exit(1)

    n_inf   = int(np.isinf(geo).sum())
    n_nan   = int(np.isnan(geo).sum())
    n_neg   = int((geo[np.isfinite(geo)] < 0).sum())
    n_zero  = int((geo[np.isfinite(geo)] == 0).sum())
    finite  = geo[np.isfinite(geo)]
    fmin    = float(finite.min()) if len(finite) > 0 else float('nan')
    fmax    = float(finite.max()) if len(finite) > 0 else float('nan')
    fmean   = float(finite.mean()) if len(finite) > 0 else float('nan')
    shape_s = str(geo.shape)

    issues = []
    if n_nan > 0:                        issues.append(f"nan={n_nan}")
    if n_neg > 0:                        issues.append(f"neg={n_neg}")
    if len(finite) == 0:                 issues.append("all_inf")
    if fmax > 1000:                      issues.append(f"max_too_large={fmax:.2e}")
    if fmean < 1e-8 and len(finite) > 0: issues.append(f"mean_near_zero={fmean:.2e}")
    # All zeros in a row means source had no geodesic computed (suspicious)
    if geo.ndim == 2:
        all_zero_rows = int((geo.min(axis=1) == 0).sum())
        if all_zero_rows > geo.shape[0] * 0.5:
            issues.append(f"all_zero_rows={all_zero_rows}/{geo.shape[0]}")

    if issues:
        print(f"FAIL {' '.join(issues)}  shape={shape_s} range=[{fmin:.3e},{fmax:.3e}] mean={fmean:.3e} inf={n_inf}")
    else:
        print(f"PASS shape={shape_s} range=[{fmin:.3e},{fmax:.3e}] mean={fmean:.3e} inf={n_inf}")
except Exception as e:
    print(f"FAIL exception: {e}")
    sys.exit(1)
PYEOF
)"

    if echo "$result" | grep -q "^PASS"; then
        echo "  PASS     $label  — $result"
        PASS=$(( PASS + 1 ))
    elif echo "$result" | grep -q "^FAIL"; then
        echo "  FAIL     $label  — $result"
        FAIL=$(( FAIL + 1 ))
    else
        echo "  UNKNOWN  $label  — $result"
        FAIL=$(( FAIL + 1 ))
    fi
done

echo ""
echo "============================================================"
echo "Validation summary"
echo "============================================================"
echo "  PASS:    $PASS"
echo "  FAIL:    $FAIL"
echo "  MISSING: $MISSING"
if [ $(( FAIL + MISSING )) -eq 0 ]; then
    echo ""
    echo "All geodesic distances look reasonable."
else
    echo ""
    echo "Some outputs need attention (see FAIL/MISSING above)."
    echo "Check logs in: $LOG_DIR"
fi

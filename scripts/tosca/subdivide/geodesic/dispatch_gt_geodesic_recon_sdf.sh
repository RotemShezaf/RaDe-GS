#!/bin/bash
# dispatch_gt_geodesic_recon_sdf.sh
#
# Dispatch GT geodesic computation on the RECONSTRUCTED (embedded) mesh for
# all 16 SDF-valid configs from the *_ncc_3d_sdf.txt files.
#
# Shapes are spread across available CPU nodes in round-robin order.  Each
# node's idle CPUs are divided evenly among the shapes assigned to it — those
# CPUs are passed as --n_jobs to the Python script so sources run in parallel.
#
# No --exclusive: shapes co-schedule on nodes that have capacity, following
# the same pattern as dispatch_mmp_all.sh.  Each job runs in its own tmux
# session so you can attach and inspect live output.
#
# USAGE
#   bash dispatch_gt_geodesic_recon_sdf.sh [OPTIONS]
#
# OPTIONS
#   --dry_run             Print commands without executing
#   --geodesic_method M   mmp (default) or fmm
#   --snap_threshold F    Bary snap threshold (default: 0.97)
#   --mem STR             Memory per srun (default: 120g)
#   --time STR            Wall-clock time per srun (default: 8:00:00)
#   --per_source_timeout S  Per-source MMP timeout seconds (sequential only)
#   --merge_only          Re-run with --merge_only on each config
#   --help|-h             Show this message

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
COMPUTE_SCRIPT="$ROOT/GenerateData/compute_gt_geodesic_recon_mesh.py"
SDF_DIR="$ROOT/DataSets/configs/tosca/subdivide/gaussian_sources"

# ── Defaults ──────────────────────────────────────────────────────────────────
DRY_RUN=false
GEODESIC_METHOD=mmp
SNAP_THRESHOLD=0.97
MEM=120g
TIME=8:00:00
PER_SOURCE_TIMEOUT=""
MERGE_ONLY=false

# ── Parse args ────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry_run)             DRY_RUN=true;              shift ;;
        --geodesic_method)     GEODESIC_METHOD="$2";      shift 2 ;;
        --snap_threshold)      SNAP_THRESHOLD="$2";       shift 2 ;;
        --mem)                 MEM="$2";                  shift 2 ;;
        --time)                TIME="$2";                 shift 2 ;;
        --per_source_timeout)  PER_SOURCE_TIMEOUT="$2";   shift 2 ;;
        --merge_only)          MERGE_ONLY=true;           shift ;;
        --help|-h)
            grep '^#' "$0" | grep -v '^#!' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# ── Collect all 16 paths from *_ncc_3d_sdf.txt ───────────────────────────────
declare -a OUTPUT_PATHS=()
while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    OUTPUT_PATHS+=("$line")
done < <(cat "$SDF_DIR"/*_ncc_3d_sdf.txt \
         | grep -v '^#' | grep -v '^[[:space:]]*$' | sort -u)

TOTAL="${#OUTPUT_PATHS[@]}"
if (( TOTAL == 0 )); then
    echo "Error: no paths found in $SDF_DIR/*_ncc_3d_sdf.txt" >&2; exit 1
fi

# ── Query available nodes and their idle CPUs ─────────────────────────────────
# Format: "<idle_cpus> <node>" sorted descending by idle CPUs (most capacity first)
declare -a NODE_LIST=()   # node names
declare -a NODE_IDLE=()   # idle CPU count per node
while IFS=" " read -r idle node; do
    [[ -z "$node" || -z "$idle" ]] && continue
    NODE_LIST+=("$node")
    NODE_IDLE+=("$idle")
done < <(sinfo -h -p all -o "%n %t %C" \
         | awk '$2=="mix" || $2=="idle" {split($3,c,"/"); print c[2], $1}' \
         | sort -rn)

N_NODES="${#NODE_LIST[@]}"
if (( N_NODES == 0 )); then
    echo "Error: no available nodes found via sinfo" >&2; exit 1
fi

# ── Round-robin assignment: shape_i → node (i % N_NODES) ─────────────────────
# Count how many shapes land on each node, then compute CPUs per shape.
declare -A NODE_SHAPE_COUNT=()
for node in "${NODE_LIST[@]}"; do NODE_SHAPE_COUNT["$node"]=0; done
for (( i=0; i<TOTAL; i++ )); do
    node="${NODE_LIST[$(( i % N_NODES ))]}"
    NODE_SHAPE_COUNT["$node"]=$(( NODE_SHAPE_COUNT["$node"] + 1 ))
done

# ── Print configuration ───────────────────────────────────────────────────────
echo "================================================================"
echo "GT Geodesic → Reconstructed Mesh  (${TOTAL} SDF configs)"
echo "================================================================"
echo "  Geodesic method:  $GEODESIC_METHOD"
echo "  Snap threshold:   $SNAP_THRESHOLD"
echo "  Memory per job:   $MEM"
echo "  Time per job:     $TIME"
[[ -n "$PER_SOURCE_TIMEOUT" ]] && echo "  Per-src timeout:  ${PER_SOURCE_TIMEOUT}s"
echo "  Merge only:       $MERGE_ONLY"
echo "  Dry run:          $DRY_RUN"
echo ""
echo "  Node assignment (round-robin, sorted by idle CPUs):"
printf "    %-14s %6s idle  %3s shapes  %3s CPUs/shape\n" \
    "Node" "" "" ""
for (( ni=0; ni<N_NODES; ni++ )); do
    node="${NODE_LIST[$ni]}"
    idle="${NODE_IDLE[$ni]}"
    cnt="${NODE_SHAPE_COUNT[$node]}"
    cpus_per=$(( cnt > 0 ? idle / cnt : idle ))
    [[ "$cpus_per" -lt 1 ]] && cpus_per=1
    printf "    %-14s %6s idle  %3s shapes  %3s CPUs/shape\n" \
        "$node" "$idle" "$cnt" "$cpus_per"
done
echo ""
echo "  Shapes:"
for (( i=0; i<TOTAL; i++ )); do
    node="${NODE_LIST[$(( i % N_NODES ))]}"
    idle="${NODE_IDLE[$(( i % N_NODES ))]}"
    cnt="${NODE_SHAPE_COUNT[$node]}"
    cpus=$(( cnt > 0 ? idle / cnt : 1 ))
    [[ "$cpus" -lt 1 ]] && cpus=1
    label="${OUTPUT_PATHS[$i]##*/ncc_3d_texture/}"
    printf "    [%2d] %-55s → %s (%d CPUs)\n" \
        "$((i+1))" "$label" "$node" "$cpus"
done
echo ""

if $DRY_RUN; then
    echo "================================================================"
    echo "DRY RUN — srun commands:"
    echo "================================================================"
    for (( i=0; i<TOTAL; i++ )); do
        path="${OUTPUT_PATHS[$i]}"
        node="${NODE_LIST[$(( i % N_NODES ))]}"
        idle="${NODE_IDLE[$(( i % N_NODES ))]}"
        cnt="${NODE_SHAPE_COUNT[$node]}"
        n_jobs=$(( cnt > 0 ? idle / cnt : 1 ))
        [[ "$n_jobs" -lt 1 ]] && n_jobs=1
        label="${path##*/ncc_3d_texture/}"
        MERGE_ARG=""; $MERGE_ONLY && MERGE_ARG="--merge_only"
        TIMEOUT_ARG=""; [[ -n "$PER_SOURCE_TIMEOUT" ]] && \
            TIMEOUT_ARG="--per_source_timeout $PER_SOURCE_TIMEOUT"
        echo ""
        echo "  [$((i+1))/$TOTAL] $label  (node=$node n_jobs=$n_jobs)"
        echo "  srun --nodelist=$node --cpus-per-task=$n_jobs --mem=$MEM \\"
        echo "       --time=$TIME --job-name=recon_$(basename "$path") \\"
        echo "       bash -lc \"... $PY $COMPUTE_SCRIPT \\"
        echo "           --gaussian_output $path \\"
        echo "           --geodesic_method $GEODESIC_METHOD \\"
        echo "           --snap_threshold $SNAP_THRESHOLD \\"
        echo "           --n_jobs $n_jobs $MERGE_ARG $TIMEOUT_ARG\""
    done
    exit 0
fi

# ── Dispatch in tmux sessions ─────────────────────────────────────────────────
STAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$SCRIPT_DIR/_recon_geodesic_logs_$STAMP"
mkdir -p "$LOG_DIR"
echo "Log dir: $LOG_DIR"
echo ""
echo "================================================================"
echo "Dispatching $TOTAL jobs via srun + tmux"
echo "================================================================"

for (( i=0; i<TOTAL; i++ )); do
    path="${OUTPUT_PATHS[$i]}"
    node="${NODE_LIST[$(( i % N_NODES ))]}"
    idle="${NODE_IDLE[$(( i % N_NODES ))]}"
    cnt="${NODE_SHAPE_COUNT[$node]}"
    n_jobs=$(( cnt > 0 ? idle / cnt : 1 ))
    [[ "$n_jobs" -lt 1 ]] && n_jobs=1

    label="${path##*/ncc_3d_texture/}"
    shape="$(echo "$path" | grep -oP '[^/]+_texture/\K[a-z]+[0-9]+')"
    sweep="$(basename "$path")"
    session="recon_${shape}_${sweep}"
    log="$LOG_DIR/${shape}_${sweep}.log"

    MERGE_ARG=""; $MERGE_ONLY && MERGE_ARG="--merge_only"
    TIMEOUT_ARG=""; [[ -n "$PER_SOURCE_TIMEOUT" ]] && \
        TIMEOUT_ARG="--per_source_timeout $PER_SOURCE_TIMEOUT"

    INNER="source \$(conda info --base)/etc/profile.d/conda.sh \
&& conda activate geo_splat \
&& export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
&& $PY -u $COMPUTE_SCRIPT \
    --gaussian_output $path \
    --geodesic_method $GEODESIC_METHOD \
    --snap_threshold $SNAP_THRESHOLD \
    --n_jobs $n_jobs \
    $MERGE_ARG $TIMEOUT_ARG"

    CMD="srun --nodelist=$node --cpus-per-task=$n_jobs --mem=$MEM \
         --time=$TIME --job-name=recon_${shape}_${sweep} \
         bash -lc \"$INNER\""

    RUNNER="$LOG_DIR/${shape}_${sweep}.run.sh"
    printf '#!/bin/bash\n%s\n' "$CMD" > "$RUNNER"
    chmod +x "$RUNNER"

    tmux kill-session -t "$session" 2>/dev/null || true
    tmux new-session -d -s "$session" "bash \"$RUNNER\" >\"$log\" 2>&1"

    printf "  → [%2d/%d] %-50s node=%-12s n_jobs=%d\n" \
        "$((i+1))" "$TOTAL" "$label" "$node" "$n_jobs"
    printf "           tmux attach -t %-30s log: %s\n" \
        "$session" "${log##$ROOT/}"
done

echo ""
echo "================================================================"
echo "All $TOTAL jobs dispatched."
echo "  Monitor:  tmux list-sessions | grep recon_"
echo "  Attach:   tmux attach -t recon_<shape>_<sweep>"
echo "  Logs:     $LOG_DIR"
echo "  SLURM:    squeue -u \$USER -o '%i %j %T %M %R' | grep recon_"
echo "================================================================"

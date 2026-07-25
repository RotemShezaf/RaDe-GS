#!/bin/bash
# dispatch_gt_geodesic_recon_1src.sh
#
# Submit up to N_SOURCES independent 1-CPU srun jobs per config for the 8
# shapes that still lack gt_geodesic_recon.npz.
#
# For each config, existing partials are scanned to find which source indices
# are already done.  From the REMAINING (not-yet-computed) sources, up to
# --n_sources are sampled randomly (seed --seed).  If fewer than --n_sources
# sources remain, all remaining sources are submitted.
#
# Each job: srun --cpus-per-task=1 --n_jobs 1 --source_idx IDX
# SLURM distributes jobs across all available nodes automatically.
#
# After all jobs finish, run --merge_only to produce gt_geodesic_recon.npz.
#
# USAGE
#   bash dispatch_gt_geodesic_recon_1src.sh [OPTIONS]
#
# OPTIONS
#   --dry_run             Print commands without executing
#   --merge_only          Merge existing partials for all 8 configs
#   --geodesic_method M   mmp (default) or fmm
#   --snap_threshold F    Bary snap threshold (default: 0.97)
#   --mem STR             Memory per srun (default: 40g)
#   --time STR            Wall-clock time per srun (default: 3:00:00)
#   --n_sources N         Max sources to sample per config (default: 16)
#   --seed N              RNG seed for sampling (default: 42)
#   --help|-h             Show this message

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../../../.." && pwd)"
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
COMPUTE_SCRIPT="$ROOT/GenerateData/compute_gt_geodesic_recon_mesh.py"
DATA_BASE="$ROOT/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"

# ── Defaults ──────────────────────────────────────────────────────────────────
DRY_RUN=false
MERGE_ONLY=false
GEODESIC_METHOD=mmp
SNAP_THRESHOLD=0.97
MEM=40g
TIME=3:00:00
N_SOURCES=16
SEED=42

# ── Parse args ────────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case $1 in
        --dry_run)           DRY_RUN=true;            shift ;;
        --merge_only)        MERGE_ONLY=true;         shift ;;
        --geodesic_method)   GEODESIC_METHOD="$2";    shift 2 ;;
        --snap_threshold)    SNAP_THRESHOLD="$2";     shift 2 ;;
        --mem)               MEM="$2";                shift 2 ;;
        --time)              TIME="$2";               shift 2 ;;
        --n_sources)         N_SOURCES="$2";          shift 2 ;;
        --seed)              SEED="$2";               shift 2 ;;
        --help|-h)
            grep '^#' "$0" | grep -v '^#!' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

# ── 8 selected configs (one per shape missing gt_geodesic_recon.npz) ─────────
declare -a CONFIGS=(
    "$DATA_BASE/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
    "$DATA_BASE/centaur5/high_res_subdivide_butterfly_3/light_0/sweep_u19"
    "$DATA_BASE/david0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
    "$DATA_BASE/dog0/high_res_subdivide_butterfly_3/light_0/sweep_u17"
    "$DATA_BASE/horse0/high_res_subdivide_butterfly_3/light_0/sweep_u8"
    "$DATA_BASE/michael2/high_res_subdivide_butterfly_3/light_0/sweep_u17"
    "$DATA_BASE/victoria0/high_res_subdivide_butterfly_3/light_0/sweep_u15"
    "$DATA_BASE/wolf0/high_res_subdivide_butterfly_3/light_0/sweep_u8"
)

# ── Merge-only mode ───────────────────────────────────────────────────────────
if $MERGE_ONLY; then
    echo "================================================================"
    echo "Merge-only: ${#CONFIGS[@]} configs"
    echo "================================================================"
    for path in "${CONFIGS[@]}"; do
        shape=$(basename "$(dirname "$(dirname "$(dirname "$path")")")")
        sweep=$(basename "$path")
        echo ""
        echo "  [$shape / $sweep]"
        if $DRY_RUN; then
            echo "  [DRY] $PY $COMPUTE_SCRIPT --gaussian_output $path --merge_only"
        else
            "$PY" "$COMPUTE_SCRIPT" --gaussian_output "$path" --merge_only
        fi
    done
    echo ""; echo "Done."; exit 0
fi

# ── Setup log dir ─────────────────────────────────────────────────────────────
STAMP=$(date +%Y%m%d_%H%M%S)
LOG_DIR="$SCRIPT_DIR/_recon1src_logs_$STAMP"
if ! $DRY_RUN; then
    mkdir -p "$LOG_DIR"
fi

echo "================================================================"
echo "GT Geodesic Recon — 1 srun per source"
echo "================================================================"
echo "  Configs:          ${#CONFIGS[@]}"
echo "  Max sources/cfg:  $N_SOURCES (seed=$SEED, from remaining only)"
echo "  Geodesic method:  $GEODESIC_METHOD"
echo "  Snap threshold:   $SNAP_THRESHOLD"
echo "  Memory per job:   $MEM"
echo "  Time per job:     $TIME"
echo "  Dry run:          $DRY_RUN"
if ! $DRY_RUN; then
    echo "  Log dir:          $LOG_DIR"
fi
echo ""

# ── Tracking TSV ─────────────────────────────────────────────────────────────
TSV=""
if ! $DRY_RUN; then
    TSV="$LOG_DIR/jobs.tsv"
    echo -e "shape\tsweep\tsrc_idx\tjob_name\tlog" > "$TSV"
fi

TOTAL_SUBMITTED=0

for path in "${CONFIGS[@]}"; do
    shape=$(basename "$(dirname "$(dirname "$(dirname "$path")")")")
    sweep=$(basename "$path")
    geo_npz="$path/geodesic_distance/gt_geodesic.npz"

    if [[ ! -f "$geo_npz" ]]; then
        echo "  WARN: gt_geodesic.npz not found — skipping $shape/$sweep" >&2
        continue
    fi

    # Find remaining (not-yet-computed) source indices; sample up to N_SOURCES
    read -r n_remaining INDICES < <("$PY" -c "
import numpy as np
from pathlib import Path

gt = np.load('$geo_npz')
src_gi = gt['source_gaussian_indices']
n = len(src_gi)

partial_dir = Path('$path/geodesic_distance/gt_partial_recon')
done = set()
if partial_dir.exists():
    for f in partial_dir.glob('sources_batch_*.npz'):
        done.update(np.load(str(f))['source_gaussian_indices'].tolist())

remaining = [i for i in range(n) if int(src_gi[i]) not in done]
rng = np.random.default_rng($SEED)
if len(remaining) > $N_SOURCES:
    sel = sorted(rng.choice(remaining, $N_SOURCES, replace=False).tolist())
else:
    sel = sorted(remaining)
print(len(remaining), ' '.join(str(i) for i in sel))
")

    if [[ -z "$INDICES" ]]; then
        echo "  [$shape / $sweep]  all sources done — skipping"
        continue
    fi

    echo "  [$shape / $sweep]  $n_remaining remaining → submitting: $INDICES"

    for src_idx in $INDICES; do
        job_name="r1s_${shape}_${sweep}_${src_idx}"
        log="$LOG_DIR/${shape}_${sweep}_src${src_idx}.log"

        INNER="source \$(conda info --base)/etc/profile.d/conda.sh \
&& conda activate geo_splat \
&& export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
&& $PY -u $COMPUTE_SCRIPT \
    --gaussian_output $path \
    --source_idx $src_idx \
    --geodesic_method $GEODESIC_METHOD \
    --snap_threshold $SNAP_THRESHOLD \
    --n_jobs 1"

        CMD="srun --cpus-per-task=1 --mem=$MEM --time=$TIME --job-name=$job_name bash -lc \"$INNER\""

        if $DRY_RUN; then
            echo "    [DRY] $CMD"
        else
            eval "$CMD" > "$log" 2>&1 &
            echo -e "$shape\t$sweep\t$src_idx\t$job_name\t$log" >> "$TSV"
        fi

        TOTAL_SUBMITTED=$(( TOTAL_SUBMITTED + 1 ))
    done
done

echo ""
if $DRY_RUN; then
    echo "================================================================"
    echo "DRY RUN — $TOTAL_SUBMITTED jobs would be submitted."
    echo "================================================================"
else
    echo "================================================================"
    echo "Submitted $TOTAL_SUBMITTED srun jobs (running in background)."
    echo ""
    echo "  Monitor:  squeue -u \$USER -o '%i %j %T %M %R' | grep r1s_"
    echo "  Job list: $TSV"
    echo "  Logs:     $LOG_DIR"
    echo ""
    echo "  When all jobs finish, run:"
    echo "  bash $0 --merge_only"
    echo "================================================================"
fi

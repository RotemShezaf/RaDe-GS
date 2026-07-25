#!/bin/bash
# Per-task sbatch script for step6c: 1 source per srun, sequential MMP.
#
# Expects: --export=TSV_FILE=...  (path to the TSV produced by dispatcher)
# Each TSV line: shape\tsweep\tbase\tslot
# SLURM_ARRAY_TASK_ID picks the line (1-based).

set -euo pipefail

if [[ -z "${TSV_FILE:-}" ]]; then
  echo "TSV_FILE env var required" >&2
  exit 2
fi
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
  echo "Must run as sbatch --array task" >&2
  exit 2
fi

line=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$TSV_FILE")
if [[ -z "$line" ]]; then
  echo "No TSV row for SLURM_ARRAY_TASK_ID=$SLURM_ARRAY_TASK_ID" >&2
  exit 2
fi

IFS=$'\t' read -r shape sweep base slot <<< "$line"

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
COMPUTE="$ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
DATA_ROOT="$ROOT/TrainData/TOSCA/processed"

src_end=$((slot + 1))

echo "==> [$(date)] shape=$shape sweep=$sweep slot=$slot"
echo "    base=$base"

# Belt-and-suspenders: avoid OMP oversubscription on a 1-cpu allocation.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1

cd "$ROOT"
exec "$PY" -u "$COMPUTE" \
    --gaussian_output "$base" \
    --shape "$shape" \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --num_sources 64 \
    --fps_seed 0 \
    --source_start "$slot" \
    --source_end   "$src_end" \
    --geodesic_method mmp \
    --output_subdir geodesic_distance_mmp_debug \
    --n_jobs 1

#!/bin/bash
# B3.5 — collapse residual slivers in embedded_mesh_fixedB/ for all shapes.
# Submits one SLURM job per fixedB mesh. Skips if collapse_stats.json exists.
#
# Each job: cpus=2, mem=4G, time=30:00 (collapse is ~1-3 min for 2M-vertex mesh).

set -euo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT="$ROOT/scripts/tosca/subdivide/geodesic/collapse_mesh_fixedB.py"
LOG_DIR=/home/rotem.shezaf/RaDe-GS/scripts/tosca/subdivide/geodesic/_B35_slurm_logs
mkdir -p "$LOG_DIR"

cd "$ROOT"
DATA_ROOT=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture

n_sub=0
n_skip=0
n_missing=0
while IFS= read -r -d '' meshdir; do
  mesh="$meshdir/geodesic_mesh_data.npz"
  if [[ ! -f "$mesh" ]]; then
    # B3 still in progress (dir pre-created); not really missing
    n_missing=$((n_missing+1))
    continue
  fi
  # gate: only dispatch after B3 finished (writes _orphan_fix_stats.json last)
  if [[ ! -f "$meshdir/_orphan_fix_stats.json" ]]; then
    n_skip=$((n_skip+1))
    continue
  fi
  if [[ -f "$meshdir/collapse_stats.json" ]]; then
    n_skip=$((n_skip+1))
    continue
  fi
  # build tag: <shape>__<sweep>
  shape=$(echo "$meshdir" | grep -oE 'ncc_3d_texture/[^/]+' | cut -d/ -f2)
  sweep=$(echo "$meshdir" | grep -oE 'sweep_[^/]+' | head -1)
  tag="B35_${shape}__${sweep}"
  jid=$(sbatch --parsable \
    --job-name="$tag" \
    --cpus-per-task=2 \
    --mem=4G \
    --time=30:00 \
    --output="$LOG_DIR/$tag.log" \
    --wrap "$PY -u $SCRIPT --mesh-npz $mesh --max-rounds 15")
  echo "submitted $jid  $tag"
  n_sub=$((n_sub+1))
done < <(find "$DATA_ROOT" -type d -name 'embedded_mesh_fixedB' -print0)

echo "---"
echo "submitted=$n_sub  skipped=$n_skip  missing=$n_missing"

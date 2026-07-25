#!/usr/bin/env bash
# B3 via SLURM: submit one sbatch per bak_pre_protected dir.
# Each job: protected_remesh_embedded.py + orphan-fix audit → embedded_mesh_fixedB/
# Job spec: --cpus-per-task=4 --mem=8G --time=2:00:00 (CGAL is single-threaded
# but mem-heavy; A3 nodes (gipdeep6/7) have 250GB+ and absorbed ~25 jobs fine).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=$PWD/scripts/tosca/subdivide/geodesic/geodesic_remesh_orphan_fix.py
LOG_DIR=/tmp/B3_slurm_logs
mkdir -p "$LOG_DIR"

LIST=/tmp/B3_bakpre_dirs.txt
find TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture \
     -maxdepth 9 -type d -name 'embedded_mesh.bak_pre_protected' \
     2>/dev/null | grep -v _step3d_stash | sort > "$LIST"

NTOTAL=$(wc -l < "$LIST")
echo "[B3] found $NTOTAL bak_pre_protected dirs"

NSUB=0; NSKIP=0
while IFS= read -r bak; do
  out_parent="$(dirname "$bak")"
  out_dir="$out_parent/embedded_mesh_fixedB"
  sweep="$(basename "$(dirname "$out_parent")")"
  shape="$(basename "$(dirname "$(dirname "$(dirname "$(dirname "$out_parent")")")")")"
  tag="${shape}__${sweep}"
  if [[ -f "$out_dir/_orphan_fix_stats.json" ]]; then
    echo "[skip-done] $tag"
    NSKIP=$((NSKIP+1))
    continue
  fi
  jid=$(sbatch --parsable --cpus-per-task=4 --mem=8G --time=2:00:00 \
        --output="$LOG_DIR/${tag}.log" \
        --job-name="B3_${tag}" \
        --wrap "$PY -u $SCRIPT --bak-dir $PWD/$bak --force")
  echo "[sub] $tag → job=$jid"
  NSUB=$((NSUB+1))
done < "$LIST"
echo "[B3] submitted=$NSUB  skipped=$NSKIP  total=$NTOTAL"

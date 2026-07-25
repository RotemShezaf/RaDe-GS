#!/usr/bin/env bash
# B3: Run Track-B (geodesic_remesh_orphan_fix.py) over every sweep that has
# an `embedded_mesh.bak_pre_protected/` dir, in parallel using xargs -P.
#
# Outputs go to sibling `embedded_mesh_fixedB/` of each bak dir.
# Skips sweeps where _orphan_fix_stats.json already exists.

set -euo pipefail
cd "$(dirname "$0")/../../../.."

PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SCRIPT=scripts/tosca/subdivide/geodesic/geodesic_remesh_orphan_fix.py
NCPU="${NCPU:-$(nproc)}"
# Cap parallelism: CGAL remesh is single-threaded but memory-heavy (~3-6GB/job)
NJ="${NJ:-8}"

# Build list of bak_pre_protected dirs (excluding stash subdirs).
LIST=/tmp/B3_bakpre_dirs.txt
find TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture \
     -maxdepth 7 -type d -name 'embedded_mesh.bak_pre_protected' \
     2>/dev/null | grep -v _step3d_stash > "$LIST"
echo "[B3] found $(wc -l < $LIST) bak_pre_protected dirs; running with -P $NJ"

# Run one in parallel via xargs.
mkdir -p /tmp/B3_logs
xargs -P "$NJ" -I {} bash -c '
  bak="$1"
  out_parent="$(dirname "$bak")"
  out_dir="$out_parent/embedded_mesh_fixedB"
  sweep="$(basename "$(dirname "$out_parent")")"
  shape="$(basename "$(dirname "$(dirname "$(dirname "$(dirname "$out_parent")")")")")"
  tag="${shape}__${sweep}"
  log="/tmp/B3_logs/${tag}.log"
  if [[ -f "$out_dir/_orphan_fix_stats.json" ]]; then
    echo "[skip-done] $tag"
    exit 0
  fi
  echo "[start] $tag → $log"
  "'"$PY"'" -u "'"$SCRIPT"'" --bak-dir "$bak" --force > "$log" 2>&1
  rc=$?
  echo "[done]  $tag rc=$rc"
' _ {} < "$LIST"

echo "[B3] all done"

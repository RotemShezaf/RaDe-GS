#!/bin/bash
# compare_build_butterfly.sh — build the BUTTERFLY mesh (fresh) for each active
# sweep into an NFS scratch dir, for the butterfly-vs-isotropic comparison.
# The isotropic side already exists (the active sweeps' embedded_mesh), so we
# only build butterfly here.  Output goes to _embedding_cmp/ (NFS-visible across
# nodes — NOT the node-local /tmp), and the active embedded_mesh is never touched.
#
# Usage:
#   bash compare_build_butterfly.sh            # launch round-robin srun
#   bash compare_build_butterfly.sh --dry      # print planned commands
#   bash compare_build_butterfly.sh --sources <txt>  # override sweep list
set -eo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3
SOURCES="$ROOT/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
OUT_ROOT="$ROOT/_embedding_cmp"
NODES=(gipdeep7 gipdeep9 gipdeep11 gipdeep12 gipdeep13 gipdeep14)
EMBED_BEFORE=1
DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry) DRY=1; shift ;;
    --sources) SOURCES="$2"; shift 2 ;;
    --embed_before) EMBED_BEFORE="$2"; shift 2 ;;
    *) echo "unknown $1" >&2; exit 2 ;;
  esac
done
mkdir -p "$OUT_ROOT"

JOBS=()
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  JOBS+=("$line")
done < "$SOURCES"
echo "butterfly comparison builds: ${#JOBS[@]} sweeps  ·  out=$OUT_ROOT  ·  embed_before=$EMBED_BEFORE"

i=0
for sw in "${JOBS[@]}"; do
  shape=$(echo "$sw" | awk -F/ '{print $9}')
  sweep=$(basename "$sw")
  in_dir="$sw/geodesic_distance/embedded_mesh"
  [[ -d "$in_dir" ]] || in_dir="$sw/geodesic_distance/embedded_mesh.bak_pre_protected"
  out_dir="$OUT_ROOT/${shape}_${sweep}/butterfly"
  # max_vertices: match the isotropic cap (read V_in if available, else 3.3M)
  maxv=3300000
  node="${NODES[$((i % ${#NODES[@]}))]}"
  log="$OUT_ROOT/${shape}_${sweep}.log"
  cmd="srun --nodelist=$node --cpus-per-task=8 --mem=100G --time=00:40:00 --job-name=bf_${shape}_${sweep} \
$PY -u $ROOT/GenerateData/tools/protected_remesh_embedded.py --embed_method butterfly \
--embed_before $EMBED_BEFORE --in_dir '$in_dir' --out_dir '$out_dir' --max_vertices $maxv &> '$log'"
  if [[ "$DRY" == 1 ]]; then
    echo "[$i] $node  $shape/$sweep -> $out_dir"
    [[ -d "$in_dir" ]] || echo "    WARN: no in_dir context at $in_dir"
  else
    echo "[$i] launching $shape/$sweep on $node"
    eval "$cmd &"
  fi
  i=$((i+1))
done
[[ "$DRY" == 1 ]] || { echo "Dispatched $i butterfly builds. Wait, then run compare_report.py."; wait; echo "ALL BUILDS DONE."; }

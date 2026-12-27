#!/usr/bin/env bash
# revalidate_all.sh — fresh validate_l0_v2.py run on EVERY shape of both roots of a dataset
# (v2 root: all levels; log root: 16 levels), one srun per (root, shape), P at a time, round-robin
# over big-memory nodes only (the v2 validator holds ~13 GB; gipdeep6 has 128 GB and OOM-kills).
#   bash scripts/real_shapes/revalidate_all.sh SMAL_r [P=24]      NODES="gipdeep11 gipdeep12" overrides the node list
set -uo pipefail
DS="$1"; P="${2:-24}"; cd "$(dirname "${BASH_SOURCE[0]}")/../.."
NODES="${NODES:-gipdeep11 gipdeep12 gipdeep13 gipdeep1 gipdeep7 gipdeep9 gipdeep10}"
PY="$HOME/miniconda3/envs/geo_splat/bin/python"; OUT="TrainData/$DS/_validation/recheck_$(date +%F)"; mkdir -p "$OUT"
one() { root="$1"; s="$2"; node="$3"; case "$root" in *log*) tag=log;; *) tag=v2;; esac
  srun --nodelist="$node" --cpus-per-task=2 --mem=30G --time=02:00:00 --job-name="val_${tag}_$s" \
    "$PY" scripts/tosca/subdivide_mesh/validate_l0_v2.py --shape "$s" --root "$root" > "$OUT/${tag}_$s.log" 2>&1
  echo "[$(date +%T)] $node $tag $s exit $? $(grep -E 'ALL PASS|FAIL' "$OUT/${tag}_$s.log" | tail -1)"; }
export -f one; export PY OUT
grep -v '^#' "TrainData/$DS/shapes.txt" | awk 'NF{print $1}' | while read s; do
  echo "TrainData/$DS/mesh_multilevel_log_v2 $s"; echo "TrainData/$DS/mesh_multilevel_subset_cascade_ladder_rf_v2 $s"; done \
  | awk -v nodes="$NODES" 'BEGIN{n=split(nodes,N," ")} {print $0, N[(NR-1)%n+1]}' \
  | xargs -P "$P" -L 1 bash -c 'one "$0" "$1" "$2"'
echo "REVALIDATE_DONE $DS"

#!/bin/bash
# Step 3d per-shape worker for the 2026-05-22 re-embed + protected-remesh batch.
#
# For one (shape, sweep) combo, this script:
#   (0) resolves BASE = .../ncc_3d_texture/<shape>/<subdiv>/light_0/<sweep>/geodesic_distance
#   (1) stashes existing embedded_mesh/  + embedded_mesh.bak_pre_protected/  to
#       .bak_pre_step3d_<STAMP>/ so re-run is safe & reversible
#   (2) PHASE A — re-embed via compute_gaussian_geodesic_distances_tosca.py
#         --embed_backend cgal  --snap_threshold 0.99
#         --snap_dist_threshold 0  (=> auto 1% of mean edge)
#         --fps_seed 0  --mesh_only  --force_mesh
#   (3) reads V_in from the freshly built embedded_mesh/geodesic_mesh.ply
#       and computes TARGET_V = min(V_in, 2_600_000)
#                    MAX_V    = max(TARGET_V + 100_000, int(1.05 * TARGET_V))
#   (4) PHASE B — runs GenerateData/tools/protected_remesh_embedded.py with
#       longest-edge-per-gaussian protection (default rule in updated tool)
#       writing into embedded_mesh/  (the Phase-A output becomes
#       embedded_mesh.bak_pre_protected as side effect of the tool? we do
#       it explicitly here to keep behavior identical to dispatch_remesh_all).
#
# Usage:  run_one_shape.sh <shape> <sweep>
set -eo pipefail

SHAPE="$1"; SWEEP="$2"
if [[ -z "$SHAPE" || -z "$SWEEP" ]]; then
  echo "usage: $0 <shape> <sweep>" >&2; exit 2
fi

ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
COMPUTE="$ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
PROTECT="$ROOT/GenerateData/tools/protected_remesh_embedded.py"
SOURCES_TXT="$ROOT/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
DATA_ROOT="$ROOT/TrainData/TOSCA/processed"
STAMP=$(date +%Y%m%d_%H%M%S)

# ---------------------------------------------------------------- resolve BASE
GAUSS_OUT=""
if [[ -f "$SOURCES_TXT" ]]; then
  LINE=$(grep -E "/ncc_3d_texture/${SHAPE}/[^/]+/light_0/${SWEEP}\$" "$SOURCES_TXT" | head -1)
  [[ -n "$LINE" ]] && GAUSS_OUT="$LINE"
fi
if [[ -z "$GAUSS_OUT" || ! -d "$GAUSS_OUT" ]]; then
  GAUSS_OUT=$(ls -d $ROOT/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/$SHAPE/high_res_subdivide_butterfly_*/light_0/$SWEEP 2>/dev/null | head -1)
fi
[[ -d "$GAUSS_OUT" ]] || { echo "[err] cannot find gaussian_output for $SHAPE/$SWEEP" >&2; exit 3; }

BASE="$GAUSS_OUT/geodesic_distance"
[[ -d "$BASE" ]] || { echo "[err] no $BASE" >&2; exit 3; }

echo "============================================================"
echo "[$SHAPE/$SWEEP] step3d START  stamp=$STAMP"
echo "  GAUSS_OUT=$GAUSS_OUT"
echo "  BASE=$BASE"
echo "============================================================"

# ----------------------------------------------- (1) STASH existing outputs
STASH_DIR="$BASE/_step3d_stash_$STAMP"
mkdir -p "$STASH_DIR"
for name in embedded_mesh embedded_mesh.bak_pre_protected gt_geodesic.npz gt_partial mesh_batch_cache computation_metadata.json; do
  if [[ -e "$BASE/$name" ]]; then
    mv "$BASE/$name" "$STASH_DIR/$name"
    echo "  stashed: $name  ->  $STASH_DIR/"
  fi
done

# ----------------------------------------------- (2) PHASE A — re-embed
source $(conda info --base)/etc/profile.d/conda.sh
conda activate geo_splat

cd "$ROOT"
LOG_A="$BASE/_step3d_phaseA_${STAMP}.log"
echo "[$SHAPE/$SWEEP] Phase A re-embed — log=$LOG_A"
$PY -u "$COMPUTE" \
    --gaussian_output "$GAUSS_OUT" \
    --shape "$SHAPE" \
    --data_root "$DATA_ROOT" \
    --mesh_type gt \
    --embed_gaussians \
    --mesh_only \
    --force_mesh \
    --embed_backend cgal \
    --snap_threshold 0.99 \
    --fps_seed 0 \
    2>&1 | tee "$LOG_A"

PHASE_A_PLY="$BASE/embedded_mesh/geodesic_mesh.ply"
[[ -f "$PHASE_A_PLY" ]] || { echo "[err $SHAPE/$SWEEP] Phase A produced no ply" >&2; exit 4; }

read V_IN < <($PY -c "import trimesh,sys; m=trimesh.load(sys.argv[1],process=False); print(len(m.vertices))" "$PHASE_A_PLY")
[[ -n "$V_IN" ]] || { echo "[err $SHAPE/$SWEEP] cannot read V_in" >&2; exit 4; }

HARDCAP=2600000
TARGET_V=$($PY -c "print(min($V_IN, $HARDCAP))")
MAX_V=$($PY -c "print(max(int($TARGET_V * 1.05), $TARGET_V + 100000))")
echo "[$SHAPE/$SWEEP] V_in=$V_IN  TARGET_V=$TARGET_V  MAX_V=$MAX_V  (cap=$HARDCAP)"

# ----------------------------------------------- (3) PHASE B — protected remesh
# Move Phase-A mesh aside as bak_pre_protected, then run remesh writing back to embedded_mesh/
cp -al "$BASE/embedded_mesh" "$BASE/embedded_mesh.bak_pre_protected" 2>/dev/null || \
    cp -r "$BASE/embedded_mesh" "$BASE/embedded_mesh.bak_pre_protected"

LOG_B="$BASE/_step3d_phaseB_${STAMP}.log"
echo "[$SHAPE/$SWEEP] Phase B protected_remesh — log=$LOG_B"
$PY -u "$PROTECT" \
    --in_dir  "$BASE/embedded_mesh.bak_pre_protected" \
    --out_dir "$BASE/embedded_mesh" \
    --target_vertices "$TARGET_V" \
    --max_vertices    "$MAX_V" \
    --iters 3 \
    2>&1 | tee "$LOG_B"

# ── post-Phase-B sanity gate: worst_ar must NOT be nightmare ─────────────
# The dup-coord sanitize should keep worst_ar in the low thousands; anything
# >= 1e6 means a phantom zero-area face slipped through the kill-list and
# the downstream geodesic computation would NaN out.
STATS_JSON="$BASE/embedded_mesh/protected_remesh_stats.json"
[[ -f "$STATS_JSON" ]] || { echo "[err $SHAPE/$SWEEP] missing $STATS_JSON" >&2; exit 5; }
WORST_AR=$($PY -c "import json,sys; print(json.load(open(sys.argv[1]))['mesh_quality']['worst_ar'])" "$STATS_JSON")
NIGHTMARE=$($PY -c "import sys; print(1 if float(sys.argv[1]) >= 1e6 else 0)" "$WORST_AR")
echo "[$SHAPE/$SWEEP] worst_ar=$WORST_AR  (gate: < 1e6)"
if [[ "$NIGHTMARE" == "1" ]]; then
    echo "[FAIL $SHAPE/$SWEEP] worst_ar=$WORST_AR exceeds 1e6 — nightmare AR (dup-coord sanitize failed)" >&2
    exit 6
fi

echo "[$SHAPE/$SWEEP] step3d DONE  stamp=$STAMP"

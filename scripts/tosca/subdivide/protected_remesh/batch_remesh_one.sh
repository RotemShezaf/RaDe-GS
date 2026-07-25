#!/bin/bash
# Run protected-remesh on a single (shape, sweep) combo.
# Determines input dir (prefer .bak_pre_protected > .bak_pre_remesh > embedded_mesh),
# computes target_V = min(3.3M, int(1.20 * V_in)), max_V = min(3.5M, int(1.35*V_in)),
# stashes current embedded_mesh / gt_geodesic / mesh_batch_cache / computation_metadata,
# then runs the tool.
#
# Usage:  batch_remesh_one.sh <shape> <sweep>
#   e.g.  batch_remesh_one.sh cat0 sweep_u16
set -eo pipefail

SHAPE="$1"; SWEEP="$2"
EMBED_METHOD="${3:-isotropic}"   # isotropic (default) | butterfly
EMBED_BEFORE="${4:-1}"           # butterfly only: embed level = max - this (1 or 2)
if [[ -z "$SHAPE" || -z "$SWEEP" ]]; then
  echo "usage: $0 <shape> <sweep> [isotropic|butterfly] [embed_before]" >&2; exit 2
fi

ROOT=/home/rotem.shezaf/RaDe-GS
# Resolve BASE from sources txt (handles _3 vs _4 vs other subdivide variants),
# fall back to glob, finally fall back to default _3.
SOURCES_TXT="$ROOT/DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
BASE=""
if [[ -f "$SOURCES_TXT" ]]; then
  LINE=$(grep -E "/$SHAPE/[^/]+/light_0/$SWEEP\$" "$SOURCES_TXT" | head -1 || true)
  [[ -n "$LINE" ]] && BASE="$LINE/geodesic_distance"
fi
if [[ -z "$BASE" || ! -d "$BASE" ]]; then
  CAND=$(ls -d $ROOT/TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/$SHAPE/high_res_subdivide_butterfly_*/light_0/$SWEEP/geodesic_distance 2>/dev/null | head -1)
  [[ -n "$CAND" ]] && BASE="$CAND"
fi
if [[ ! -d "$BASE" ]]; then
  echo "[skip] no geodesic_distance dir for $SHAPE/$SWEEP" >&2; exit 3
fi
echo "[$SHAPE/$SWEEP] BASE=$BASE"

# Choose input dir
if   [[ -d "$BASE/embedded_mesh.bak_pre_protected" ]]; then IN="$BASE/embedded_mesh.bak_pre_protected"
elif [[ -d "$BASE/embedded_mesh.bak_pre_remesh"    ]]; then IN="$BASE/embedded_mesh.bak_pre_remesh"
elif [[ -d "$BASE/embedded_mesh"                   ]]; then IN="$BASE/embedded_mesh"
else echo "[skip] no input mesh at $BASE" >&2; exit 3
fi

PLY="$IN/geodesic_mesh.ply"
if [[ ! -f "$PLY" ]]; then echo "[skip] missing $PLY" >&2; exit 3; fi

# V_in via /home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3 (trimesh)
read V_IN < <(/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3 -c "import trimesh,sys; m=trimesh.load(sys.argv[1],process=False); print(len(m.vertices))" "$PLY")
if [[ -z "$V_IN" ]]; then echo "[err] cannot read V_in from $PLY" >&2; exit 4; fi

# Targets per user: 10-30% finer, hard cap 3.3M.
HARDCAP=3300000
TARGET_V=$(python3 -c "print(min($HARDCAP, int(1.20 * $V_IN)))")
MAX_V=$(python3   -c "print(min(3500000, int(1.35 * $V_IN)))")
# Ensure MAX_V > TARGET_V even when target was capped
MAX_V=$(python3 -c "print(max($MAX_V, int($TARGET_V * 1.10), $TARGET_V + 100000))")

STAMP=$(date +%Y%m%d_%H%M%S)
echo "[$SHAPE/$SWEEP] IN=$IN  V_in=$V_IN  target_V=$TARGET_V  max_V=$MAX_V  stamp=$STAMP"

# Stash existing outputs (only if NOT already a .bak_pre_protected with same content)
if [[ "$IN" != "$BASE/embedded_mesh.bak_pre_protected" && -d "$BASE/embedded_mesh" ]]; then
  # Preserve the pristine input as bak_pre_protected the first time
  if [[ ! -d "$BASE/embedded_mesh.bak_pre_protected" ]]; then
    cp -al "$IN" "$BASE/embedded_mesh.bak_pre_protected" 2>/dev/null || cp -r "$IN" "$BASE/embedded_mesh.bak_pre_protected"
  fi
  mv "$BASE/embedded_mesh" "$BASE/embedded_mesh.bak_pre_v3_$STAMP"
fi
[[ -f "$BASE/gt_geodesic.npz" ]]            && mv "$BASE/gt_geodesic.npz"            "$BASE/gt_geodesic.npz.bak_pre_v3_$STAMP"
[[ -d "$BASE/mesh_batch_cache" ]]           && mv "$BASE/mesh_batch_cache"           "$BASE/mesh_batch_cache.bak_pre_v3_$STAMP"
[[ -f "$BASE/computation_metadata.json" ]]  && mv "$BASE/computation_metadata.json"  "$BASE/computation_metadata.json.bak_pre_v3_$STAMP"

# Use the pristine bak_pre_protected we just made (or pre-existing) as the input
SRC_IN="$BASE/embedded_mesh.bak_pre_protected"
[[ -d "$SRC_IN" ]] || SRC_IN="$IN"  # fallback (shouldn't happen)

source $(conda info --base)/etc/profile.d/conda.sh
conda activate geo_splat

LOG="$ROOT/_remesh_v3_${SHAPE}_${SWEEP}.log"
echo "[$SHAPE/$SWEEP] embed_method=$EMBED_METHOD embed_before=$EMBED_BEFORE"
# isotropic: append dup-coord-dropped Gaussians as ORPHAN vertices (keep
# gaussian_vertex_indices complete + findable; no sliver-creating re-embedding).
EXTRA=(--orphan_dropped)
[[ "$EMBED_METHOD" == "butterfly" ]] && EXTRA=(--embed_method butterfly --embed_before "$EMBED_BEFORE")
/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3 -u \
  "$ROOT/GenerateData/tools/protected_remesh_embedded.py" \
  --in_dir  "$SRC_IN" \
  --out_dir "$BASE/embedded_mesh" \
  --target_vertices "$TARGET_V" \
  --max_vertices "$MAX_V" \
  --iters 3 \
  "${EXTRA[@]}" \
  2>&1 | tee "$LOG"

echo "[done $SHAPE/$SWEEP] log=$LOG"

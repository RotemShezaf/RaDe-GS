#!/bin/bash
# Recreate ONE SDF sweep's embedded mesh in the CURRENT method:
#   backup old geo data -> fresh pristine embed (manifold, repairs orphans) -> isotropic
#   protected remesh with --orphan_dropped (orphans saved as orphan mesh vertices).
# Idempotent: skips if a fresh orphan-aware mesh + backup already exist.
set -e
SW="$1"
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3
CMD="$ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
SHAPE=$(echo "$SW" | sed 's#.*ncc_3d_texture/##; s#/.*##')
SWEEP=$(basename "$SW")
GD="$SW/geodesic_distance"
BAK="$SW/geodesic_distance.sdf_bak_2026-06-28"

if [ -d "$BAK" ] && [ -f "$GD/embedded_mesh/geodesic_mesh_data.npz" ] && \
   $PY -c "import numpy as np,sys; sys.exit(0 if 'orphan_gaussian_mask' in np.load('$GD/embedded_mesh/geodesic_mesh_data.npz').files else 1)" 2>/dev/null; then
  echo "[skip] $SHAPE/$SWEEP already recreated"; exit 0
fi

echo "[backup] $SHAPE/$SWEEP"
if [ -d "$GD" ] && [ ! -d "$BAK" ]; then mv "$GD" "$BAK"; fi
echo "[embed] $SHAPE/$SWEEP (fresh pristine, current code)"
$PY -u "$CMD" --gaussian_output "$SW" --shape "$SHAPE" --mesh_type gt --embed_gaussians --mesh_only --force_mesh --seed 42
echo "[remesh] $SHAPE/$SWEEP (isotropic + orphan_dropped)"
bash "$ROOT/scripts/tosca/subdivide/protected_remesh/batch_remesh_one.sh" "$SHAPE" "$SWEEP" isotropic 1
echo "[verify] $SHAPE/$SWEEP"
$PY -c "import numpy as np; d=np.load('$GD/embedded_mesh/geodesic_mesh_data.npz'); print('  verts',d['vertices'].shape[0],'orphan_mask','orphan_gaussian_mask' in d.files,'n_orph',int(d['orphan_gaussian_mask'].sum()) if 'orphan_gaussian_mask' in d.files else 'NA')"
echo "[done-recreate] $SHAPE/$SWEEP"

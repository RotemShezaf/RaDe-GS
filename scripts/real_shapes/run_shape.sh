#!/usr/bin/env bash
# run_shape.sh — ALL steps for ONE shape of FAUST_r / SMAL_r, inside one CPU allocation.
# Same steps and scripts as the TOSCA v2 + log-ladder builds (plans/plan_faust_smal_log_v2_2026-12-20.md):
#   1 level 0 (butterfly + isotropic remesh)      scripts/real_shapes/build_l0_only.py
#   2 halving ladder + 64 sources                 build_l0_v2_parallel.py stage --transfer index
#   3 exact distances (VTP) on level 0            build_l0_v2_parallel.py vtp, NPAR chunks at once
#   4 assemble + index transfer + manifest        build_l0_v2_parallel.py finalize
#   5 validation gate of the v2 root              _validate_v2_one.py
#   6 log ladder (16 levels 217600 -> 850)        build_log_ladder_v2.py
#   7 validation of the log ladder                validate_l0_v2.py --root <log root>
# Resumable: every step is skipped when its result exists. Usage:
#   bash scripts/real_shapes/run_shape.sh <FAUST_r|SMAL_r> <shape> [NPAR=16] [CHUNK=2] [UPTO=all|stage|finalize]
# UPTO=stage stops after step 2 and UPTO=finalize after step 4, so the single-thread steps (1, 2, 5-7)
# can run in small allocations and only step 3 holds many CPUs.
set -uo pipefail
DS="$1"; SHAPE="$2"; NPAR="${3:-16}"; CHUNK="${4:-2}"; UPTO="${5:-all}"; NSRC=64
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$ROOT"
PY="$HOME/miniconda3/envs/geo_splat/bin/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D="TrainData/$DS"; V2="$D/mesh_multilevel_subset_cascade_ladder_rf_v2"; LOGR="$D/mesh_multilevel_log_v2"
SUB=scripts/tosca/subdivide_mesh
ST="$D/_status"; mkdir -p "$ST" "$D/_validation/v2"
say() { echo "[$(date +%H:%M:%S)] $SHAPE: $*"; }
fail() { say "FAILED at $1"; echo "{\"shape\": \"$SHAPE\", \"ok\": false, \"failed_step\": \"$1\"}" > "$ST/$SHAPE.json"; exit 1; }
ok_json() { [ -f "$1" ] && "$PY" -c "import json,sys; sys.exit(0 if json.load(open('$1')).get('$2') in (True,'PASS') else 1)"; }
T0=$(date +%s)

say "step 1 level 0"
"$PY" scripts/real_shapes/build_l0_only.py --shape "$SHAPE" --processed "$D/processed" --out_root "$V2" --skip_existing || fail l0

GATE="$PY scripts/real_shapes/gate.py"
VJ="$D/_validation/v2/$SHAPE.json"
# steps 2-4 are done when the manifest exists and no transient file is left
if [ -f "$V2/$SHAPE/manifest_decl0_v2.json" ] && [ ! -f "$V2/$SHAPE/_geo_pending.json" ]; then
  say "steps 2-4 already done"
else
  if [ ! -f "$V2/$SHAPE/_geo_pending.json" ]; then
    say "step 2 ladder + sources"
    "$PY" $SUB/build_l0_v2_parallel.py stage --shape "$SHAPE" --out_root "$V2" --num_sources $NSRC --transfer index || fail stage
  fi
  [ "$UPTO" = stage ] && { say "stopping after step 2 (UPTO=stage)"; exit 0; }
  say "step 3 exact distances: $NSRC sources, chunks of $CHUNK, $NPAR at once"
  mkdir -p "$D/_logs/vtp/$SHAPE"
  seq 0 "$CHUNK" $((NSRC - 1)) | xargs -P "$NPAR" -I{} bash -c \
    "a={}; b=\$((a + $CHUNK)); '$PY' $SUB/build_l0_v2_parallel.py vtp --shape '$SHAPE' --out_root '$V2' --start \$a --end \$b --skip_existing > '$D/_logs/vtp/$SHAPE/part_'\$a'.log' 2>&1" || fail vtp
  say "step 4 finalize"
  # finalize returns 1 when ANY level has a defect; gate.py decides (level 0 / level 1 must be clean)
  "$PY" $SUB/build_l0_v2_parallel.py finalize --shape "$SHAPE" --out_root "$V2" || say "finalize: manifest not ok (see gate)"
fi
$GATE manifest "$V2/$SHAPE" --cleanup || fail finalize
[ "$UPTO" = all ] || { say "stopping after step 4 (UPTO=$UPTO)"; exit 0; }

if [ -f "$VJ" ]; then
  say "step 5 already done"
else
  say "step 5 validation gate (all levels + deep check of level 0)"
  "$PY" $SUB/_validate_v2_one.py --shape "$SHAPE" --root "$V2" --out_dir "$D/_validation/v2" || say "v2 validation: not PASS on every level (see gate)"
fi
$GATE v2val "$VJ" || fail validate_v2

say "step 6 log ladder"
"$PY" $SUB/build_log_ladder_v2.py --shape "$SHAPE" --in_root "$V2" --out_root "$LOGR" --skip_existing || fail log_ladder

if ok_json "$LOGR/$SHAPE/validate_v2.json" all_ok; then
  say "step 7 already PASS"
else
  say "step 7 validation of the log ladder"
  "$PY" $SUB/validate_l0_v2.py --shape "$SHAPE" --root "$LOGR" || fail validate_log
  ok_json "$LOGR/$SHAPE/validate_v2.json" all_ok || fail validate_log
fi
$GATE status "$ST/$SHAPE.json" "$V2/$SHAPE" "$VJ" $(( $(date +%s) - T0 ))
say "ALL DONE in $(( $(date +%s) - T0 )) s"

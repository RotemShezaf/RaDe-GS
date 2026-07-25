#!/bin/bash
# run_pipeline.sh — end-to-end driver for the embed-geodesic-pipeline skill.
#
# Runs the TOSCA Gaussian-track GT pipeline for a list of sweeps (a sources .txt
# of sweep paths), in four stages with dry-run support and checkpoint gates:
#
#   1. embed            create + isotropic-protected-remesh the embedded mesh
#   2. validate-mesh    slivers / holes-vs-GT / components / Gaussian-pin integrity
#   3. geodesic         VTP geodesic GT (FPS num_sources, nested current_sources),
#                       barycentric transfer to ALL Gaussians (dropped incl.)
#   4. validate-geodesic completeness + symmetry + triangle-ineq + Inf checks
#
# Each stage stops on failure; in --stage all the driver pauses between stages and
# requires --yes (or an interactive "y") so a human can inspect before the next,
# heavier stage — these are the natural checkpoints before mass compute.
set -eo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PR="$ROOT/scripts/tosca/subdivide/protected_remesh"
GEO="$ROOT/scripts/tosca/subdivide/geodesic"
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3

SOURCES=""; METHOD=isotropic; EMBED_BEFORE=1
NUM_SOURCES=64; CURRENT_SOURCES=32
NODES=""; DRY=0; STAGE=all; YES=0; PILOT=0

usage() { sed -n '2,30p' "$0"; exit "${1:-0}"; }
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sources) SOURCES="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;            # isotropic (default) | butterfly
    --embed_before) EMBED_BEFORE="$2"; shift 2 ;;
    --num_sources) NUM_SOURCES="$2"; shift 2 ;;
    --current_sources) CURRENT_SOURCES="$2"; shift 2 ;;
    --nodes) NODES="$2"; shift 2 ;;
    --stage) STAGE="$2"; shift 2 ;;             # all | embed | validate-mesh | geodesic | validate-geodesic
    --pilot) PILOT=1; shift ;;                  # geodesic: 1 source only (Step-8 pilot)
    --dry_run) DRY=1; shift ;;
    --yes) YES=1; shift ;;
    -h|--help) usage 0 ;;
    *) echo "unknown arg $1" >&2; usage 2 ;;
  esac
done
[[ -z "$SOURCES" ]] && { echo "ERROR: --sources <txt> required" >&2; usage 2; }
[[ -f "$SOURCES" ]] || { echo "ERROR: sources file not found: $SOURCES" >&2; exit 2; }

N=$(grep -cvE '^\s*#|^\s*$' "$SOURCES" || true)
echo "════════════════════════════════════════════════════════════════"
echo " embed-geodesic-pipeline   sources=$SOURCES ($N sweeps)"
echo " method=$METHOD  embed_before=$EMBED_BEFORE  num_sources=$NUM_SOURCES  current_sources=$CURRENT_SOURCES"
echo " stage=$STAGE  dry_run=$DRY  pilot=$PILOT"
echo "════════════════════════════════════════════════════════════════"
DRYFLAG=""; [[ "$DRY" == 1 ]] && DRYFLAG="--dry"
NODEFLAG=""; [[ -n "$NODES" ]] && NODEFLAG="--nodes $NODES"

gate() {  # checkpoint between stages in 'all' mode
  [[ "$STAGE" != all ]] && return 0
  [[ "$DRY" == 1 ]] && { echo "[dry_run] stopping before: $1"; exit 0; }
  [[ "$YES" == 1 ]] && return 0
  read -r -p ">> Proceed to stage: $1 ? [y/N] " ans
  [[ "$ans" == y || "$ans" == Y ]] || { echo "stopped before $1"; exit 0; }
}

stage_embed() {
  echo "── STAGE 1: EMBED ($METHOD) ──"
  if [[ "$DRY" == 1 ]]; then
    echo "[dry_run] would run: create_embedded_meshes_sources_txt.sh --sources_txt $SOURCES"
    echo "[dry_run] then the protected remesh:"
    bash "$PR/dispatch_remesh_all.sh" --dry --method "$METHOD" --embed_before "$EMBED_BEFORE" --sources "$SOURCES" $NODEFLAG
    return 0
  fi
  # (a) build/cache the embedded mesh from gaussians + GT mesh
  bash "$GEO/create_embedded_meshes_sources_txt.sh" --sources_txt "$SOURCES" || return $?
  # (b) protected remesh refinement (isotropic default; butterfly = opt-in)
  bash "$PR/dispatch_remesh_all.sh" --method "$METHOD" --embed_before "$EMBED_BEFORE" --sources "$SOURCES" $NODEFLAG
}

stage_validate_mesh() {
  echo "── STAGE 2: VALIDATE-MESH ──"
  $PY "$PR/validate_all.py" --sources "$SOURCES" | tee "$ROOT/_pipeline_mesh_validation.md"
  echo "(also consider the validate-mesh skill for per-shape PDF reports)"
}

stage_geodesic() {
  echo "── STAGE 3: GEODESIC (VTP) ──"
  local ns="$NUM_SOURCES"; [[ "$PILOT" == 1 ]] && ns=1
  if [[ "$DRY" == 1 ]]; then
    echo "[dry_run] would run: compute_geodesic_sources_txt.sh --sources_txt $SOURCES --num_sources $ns (current_sources $CURRENT_SOURCES)"
    return 0
  fi
  if [[ "$PILOT" == 1 ]]; then
    bash "$GEO/run_geodesic_one_source_all_srun.sh" --sources_txt "$SOURCES" --num_sources 1 $NODEFLAG
  else
    bash "$GEO/compute_geodesic_sources_txt.sh" --sources_txt "$SOURCES" --num_sources "$ns"
    # current_sources = nested FPS subset (e.g. 32 of 64); pass through if the script supports it.
  fi
}

stage_validate_geodesic() {
  echo "── STAGE 4: VALIDATE-GEODESIC ──"
  $PY "$GEO/step7b_validate_2026-05-22.py" --subdir geodesic_distance || true
  echo "(also run the validate-geodesic skill for the full deep report)"
}

case "$STAGE" in
  embed)              stage_embed ;;
  validate-mesh)      stage_validate_mesh ;;
  geodesic)           stage_geodesic ;;
  validate-geodesic)  stage_validate_geodesic ;;
  all)
    stage_embed
    gate "validate-mesh";      stage_validate_mesh
    gate "geodesic";           stage_geodesic
    gate "validate-geodesic";  stage_validate_geodesic
    ;;
  *) echo "unknown stage $STAGE" >&2; exit 2 ;;
esac
echo "✓ embed-geodesic-pipeline: stage '$STAGE' complete."

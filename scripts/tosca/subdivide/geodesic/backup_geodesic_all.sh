#!/usr/bin/env bash
# Phase 1: backup all geodesic_distance/ AND geodesic_distance_mmp_debug/ dirs
# under ncc_3d_texture as tarballs (one tar per sweep).
#
# Usage:
#   ./backup_geodesic_all.sh [--dry-run] [--out DIR]
#
# Default OUT = TrainData/TOSCA/backups/geodesic_pre_collapse_<TS>/
set -euo pipefail

DRY_RUN=0
TS="$(date +%Y%m%d_%H%M%S)"
OUT="TrainData/TOSCA/backups/geodesic_pre_collapse_${TS}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dry-run) DRY_RUN=1; shift;;
        --out) OUT="$2"; shift 2;;
        *) echo "unknown arg: $1" >&2; exit 1;;
    esac
done

ROOT="TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
if [[ ! -d "$ROOT" ]]; then
    echo "ERROR: $ROOT not found (run from RaDe-GS workspace root)." >&2
    exit 2
fi

mkdir -p "$OUT"
echo "Backup target dir: $OUT"
echo "Dry-run: $DRY_RUN"

# Discover sweep dirs that contain a geodesic_distance/ (mesh exists).
mapfile -t SWEEPS < <(find "$ROOT" -maxdepth 6 -type d -name "geodesic_distance" 2>/dev/null \
    | sed 's|/geodesic_distance$||' | sort -u)

echo "Found ${#SWEEPS[@]} sweep dirs with geodesic_distance/"

n_ok=0
n_skip=0
for sw in "${SWEEPS[@]}"; do
    shape="$(echo "$sw" | sed -n 's|.*/ncc_3d_texture/\([^/]*\).*sweep_\([^/]*\)$|\1__\2|p')"
    if [[ -z "$shape" ]]; then
        echo "  SKIP (cannot parse): $sw"
        n_skip=$((n_skip+1))
        continue
    fi
    tarfile="$OUT/${shape}__geodesic.tar.gz"
    if [[ -f "$tarfile" ]]; then
        echo "  EXISTS: $tarfile"
        n_skip=$((n_skip+1))
        continue
    fi
    members=()
    [[ -d "$sw/geodesic_distance/embedded_mesh" ]]    && members+=("geodesic_distance/embedded_mesh")
    [[ -f "$sw/geodesic_distance/gt_geodesic.npz" ]]  && members+=("geodesic_distance/gt_geodesic.npz")
    [[ -d "$sw/geodesic_distance/mesh_batch_cache" ]] && members+=("geodesic_distance/mesh_batch_cache")
    [[ -d "$sw/geodesic_distance_mmp_debug" ]]        && members+=("geodesic_distance_mmp_debug")

    if [[ ${#members[@]} -eq 0 ]]; then
        echo "  SKIP (no payload): $sw"
        n_skip=$((n_skip+1))
        continue
    fi

    echo "  -> $tarfile  (${#members[@]} members)"
    if [[ $DRY_RUN -eq 0 ]]; then
        tar --warning=no-file-changed -czf "$tarfile" \
            -C "$sw" "${members[@]}" \
            2>/dev/null || echo "    (tar exit nonzero, continuing)"
    fi
    n_ok=$((n_ok+1))
done

echo "Done. created=$n_ok skipped=$n_skip out=$OUT"

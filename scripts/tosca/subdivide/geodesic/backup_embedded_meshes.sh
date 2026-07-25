#!/bin/bash
#
# backup_embedded_meshes.sh — Rename every sweep's
# ``geodesic_distance/embedded_mesh`` directory to
# ``embedded_mesh.bak_pre_remesh`` so the rollout that follows can write a
# fresh cache built on top of the CGAL/pymeshlab-remeshed GT mesh.
#
# IDEMPOTENT: skips any sweep that already has a ``.bak_pre_remesh`` next to
# the embedded_mesh (or where ``embedded_mesh`` is missing).
#
# USAGE:
#   bash scripts/tosca/subdivide/geodesic/backup_embedded_meshes.sh \
#       --sources_txt DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#
# OPTIONS:
#   --sources_txt FILE   Path to txt with Gaussian output paths (required)
#   --dry_run            Print actions without performing them
#   --help|-h            Show this help

set -e

SOURCES_TXT=""
DRY_RUN=false

while [[ $# -gt 0 ]]; do
    case $1 in
        --sources_txt) SOURCES_TXT="$2"; shift 2 ;;
        --dry_run)     DRY_RUN=true;     shift   ;;
        --help|-h)
            sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'
            exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

if [ -z "$SOURCES_TXT" ]; then
    echo "Error: --sources_txt is required." >&2
    exit 1
fi
if [ ! -f "$SOURCES_TXT" ]; then
    echo "Error: sources_txt not found: $SOURCES_TXT" >&2
    exit 1
fi

n_moved=0
n_already=0
n_missing=0

while IFS= read -r line; do
    [[ -z "$line" || "$line" == \#* ]] && continue
    gauss_out="$line"
    em="$gauss_out/geodesic_distance/embedded_mesh"
    bak="$gauss_out/geodesic_distance/embedded_mesh.bak_pre_remesh"

    if [ -d "$bak" ]; then
        n_already=$(( n_already + 1 ))
        continue
    fi
    if [ ! -d "$em" ]; then
        n_missing=$(( n_missing + 1 ))
        continue
    fi
    if [ "$DRY_RUN" = true ]; then
        echo "  [dry-run] mv $em $bak"
    else
        mv "$em" "$bak"
        echo "  [moved]   $em -> .bak_pre_remesh"
    fi
    n_moved=$(( n_moved + 1 ))
done < "$SOURCES_TXT"

echo ""
echo "Backup summary: moved=$n_moved, already_backed_up=$n_already, no_embedded_mesh=$n_missing"

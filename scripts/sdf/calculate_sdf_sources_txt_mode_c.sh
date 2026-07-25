#!/bin/bash
#
# calculate_sdf_sources_txt_mode_c.sh — Dedicated Mode-C (Laplacian) runner.
#
# CONTRACT:
#   - Forces --search_mode laplacian.
#   - Forces --output_suffix mode_c so results land in
#     centers_sdf_mode_c.ply and never overwrite the generic centers_sdf.ply.
#   - Does NOT emit --side_override.  If you need one, edit this script —
#     don't pass it via --extra, since the comparison plan relies on the
#     default evaluator dispatch.
#   - Delegates everything else to calculate_sdf_sources_txt.sh.
#
# USAGE:
#   bash scripts/sdf/calculate_sdf_sources_txt_mode_c.sh [options]
#
# OPTIONS (forwarded to the generic runner):
#   --sources_txt FILE        Default: DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
#   --shapes LIST             Comma-separated shapes to keep
#   --animals LIST            Comma-separated animals to expand
#   --max_parallel N          Default: 1
#   --sequential              Alias for --max_parallel 1
#   --skip_existing           Skip if centers_sdf_mode_c.ply exists
#   --extra "ARGS"            Extra args appended to calculate_sdf.py
#   --dry_run                 Print commands without executing
#   --help|-h                 Show this help

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
GENERIC="$SCRIPT_DIR/calculate_sdf_sources_txt.sh"

if [ ! -x "$GENERIC" ] && [ ! -f "$GENERIC" ]; then
    echo "Error: generic runner not found: $GENERIC" >&2
    exit 1
fi

# Forbid users from sneaking --side_override or --search_mode in.
for arg in "$@"; do
    case "$arg" in
        --side_override|--search_mode|--output_suffix)
            echo "Error: $arg is forbidden in the Mode-C wrapper " \
                 "(use scripts/sdf/calculate_sdf_sources_txt.sh for free-form runs)." >&2
            exit 1 ;;
    esac
done

# Detect --extra and append our mode-c args INSIDE it; otherwise inject a fresh --extra.
HAS_EXTRA=false
NEW_ARGS=()
i=0
ARGS=("$@")
while [ $i -lt ${#ARGS[@]} ]; do
    a="${ARGS[$i]}"
    if [ "$a" = "--extra" ]; then
        HAS_EXTRA=true
        v="${ARGS[$((i+1))]}"
        # If user passed --extra "...", append our mode-c flags to the end.
        v="$v"   # keep as-is (we'll add via --search_mode / --output_suffix below)
        NEW_ARGS+=("$a" "$v")
        i=$((i+2))
    else
        NEW_ARGS+=("$a")
        i=$((i+1))
    fi
done

# Always-on Mode-C flags
NEW_ARGS+=("--search_mode" "laplacian" "--output_suffix" "mode_c")

echo "============================================================"
echo "calculate_sdf_sources_txt_mode_c — wrapping generic runner"
echo "============================================================"
echo "  Forced: --search_mode laplacian --output_suffix mode_c"
echo "  Forwarding ${#NEW_ARGS[@]} args to: $GENERIC"
echo ""

exec bash "$GENERIC" "${NEW_ARGS[@]}"

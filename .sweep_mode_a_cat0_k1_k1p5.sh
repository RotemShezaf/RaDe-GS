#!/bin/bash
# Inner script: Mode A sweep for cat0 sweep_u16 and sweep_u17 with K=1.0 and K=1.5
# Run via srun on a GPU node. Do NOT run directly on the login node.

set -e

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate geo_splat
cd /home/rotem.shezaf/RaDe-GS
export PYTHONPATH=/home/rotem.shezaf/RaDe-GS:$PYTHONPATH

BASE="TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0"
MESH="TrainData/TOSCA/matlab/high_res_off_files/cat0.off"
K_GRID="1.0,1.5"
HEURISTIC="furthest"
OUT_ROOT="tmp_sdf_sweeps/cat0_mode_a_k1_k1p5"
mkdir -p "$OUT_ROOT"

for SWEEP in sweep_u16 sweep_u17; do
    MODEL_DIR="$BASE/$SWEEP"
    SOURCE_DIR="$BASE"          # COLMAP data lives in light_0/, not the sweep subdir
    OUT_DIR="$OUT_ROOT/$SWEEP"
    echo ""
    echo "================================================================"
    echo "  cat0 / $SWEEP — Mode A sweep K in {$K_GRID}"
    echo "================================================================"
    python sdf_analysis/sweep_mode_a.py \
        -s "$SOURCE_DIR" -m "$MODEL_DIR" \
        --iteration -1 \
        --mesh_path "$MESH" \
        --tau 0.5 \
        --k_rad_grid "$K_GRID" \
        --heuristic_grid "$HEURISTIC" \
        --n_binary_steps 15 \
        --out_dir "$OUT_DIR"
done

echo ""
echo "================================================================"
echo "COMPARISON SUMMARY — cat0 Mode A (K=1.0 vs K=1.5)"
echo "================================================================"
python - <<'PYEOF'
import json, glob, os

out_root = "tmp_sdf_sweeps/cat0_mode_a_k1_k1p5"
print(f"{'sweep':<12} {'K':>5} {'MAE':>10} {'RMSE':>10} {'floater%':>9} {'sign%':>7}")
print("-" * 55)
for sweep in ["sweep_u16", "sweep_u17"]:
    jf = os.path.join(out_root, sweep, "sweep_results.json")
    if not os.path.exists(jf):
        print(f"{sweep:<12}  [no results yet]")
        continue
    with open(jf) as f:
        data = json.load(f)
    for r in sorted(data["results_sorted_by_score"], key=lambda x: x["K_RADIUS_BRACKET"]):
        print(f"{sweep:<12} {r['K_RADIUS_BRACKET']:>5.1f} "
              f"{r['mean_abs_err']:>10.5f} {r['rmse']:>10.5f} "
              f"{r['pct_floater']*100:>8.1f}% {r['sign_correct_pct']*100:>6.1f}%")
    print()
PYEOF

#!/bin/bash
# combine_f32_from_f64_parts.sh — build the sphere_iso_mm_80_f32_k4 patches.
# The f32_k4 dataset is NOT regenerated: it is the f64_k4 `_parts` (float64,
# kept on disk) re-combined with --dtype float32 into a separate all/ dir, so
# the two datasets hold IDENTICAL training examples and differ only in stored
# dtype (plan_sphere_iso_f64_k4 Phase 9 / D7a). ~23 GB output, pure IO.
# After the combine, the copied all/config.yaml is patched to dtype: float32
# (the copy carries the f64 generation provenance otherwise).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
PARTS="$ROOT/TrainData/datasets/gaussian_patches/sphere_iso_mm_80_f64_k4/_parts"
OUT="$ROOT/TrainData/datasets/gaussian_patches/sphere_iso_mm_80_f32_k4/all"

mkdir -p "$OUT"
"$PY" "$ROOT/scripts/sphere_mesh/patches/combine_to_all.py" \
  --parts "$PARTS" --out "$OUT" --rings 2 3 4 --dtype float32 "$@"

# Provenance hygiene: the config.yaml copied up from a part records the f64
# generation; the f32_k4 all/ files are float32.
"$PY" - "$OUT/config.yaml" <<'EOF'
import sys, yaml
p = sys.argv[1]
cfg = yaml.safe_load(open(p))
cfg['dtype'] = 'float32'
cfg['_combined_from'] = 'sphere_iso_mm_80_f64_k4/_parts (float64) via combine_to_all.py --dtype float32'
yaml.dump(cfg, open(p, 'w'), default_flow_style=False)
print(f"patched {p}: dtype -> float32")
EOF

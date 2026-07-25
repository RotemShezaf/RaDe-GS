#!/bin/bash
# validate_mesh_all.sh — mesh-only validation of the BUILT butterfly hierarchy for
# every shape in the list, as one srun job per shape (round-robin, throttled), then
# aggregate. Each job runs GenerateData.tosca_mesh._validate_mesh_only <shape> which
# writes <shape>/mesh_validation.json and prints PASS/FAIL.
set -eo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python
SHAPES_TXT="$ROOT/DataSets/configs/tosca/subdivide_mesh/dataset_90/gaussian_sources/tosca_mesh90_shapes.txt"
LOG_DIR="$ROOT/_mesh_val_logs"
NODES=(gipdeep12 gipdeep9 gipdeep7 gipdeep10)
CPUS=4; MEM=48G; TIME=00:40:00; MAX_PARALLEL=16; DRY=0
while [[ $# -gt 0 ]]; do case "$1" in
  --dry) DRY=1; shift;; --shapes_file) SHAPES_TXT="$2"; shift 2;;
  --nodes) read -ra NODES <<< "$2"; shift 2;; --max_parallel) MAX_PARALLEL="$2"; shift 2;;
  --mem) MEM="$2"; shift 2;; *) echo "unknown arg $1" >&2; exit 2;; esac; done
mkdir -p "$LOG_DIR"
mapfile -t SHAPES < <(sed -e 's/#.*//' "$SHAPES_TXT" | awk 'NF')
echo "Validating ${#SHAPES[@]} shapes across ${NODES[*]} (max_parallel=$MAX_PARALLEL)"
i=0
for s in "${SHAPES[@]}"; do
  node="${NODES[$((i % ${#NODES[@]}))]}"; log="$LOG_DIR/${s}.log"
  inner="source \$(conda info --base)/etc/profile.d/conda.sh && conda activate geo_splat && cd $ROOT && $PY -u -m GenerateData.tosca_mesh._validate_mesh_only $s"
  cmd="srun --nodelist=$node --cpus-per-task=$CPUS --mem=$MEM --time=$TIME --job-name=mval_${s} bash -lc '$inner' &> $log"
  if [[ "$DRY" == 1 ]]; then echo "[$i] $node $s"; else
    while (( $(jobs -rp | wc -l) >= MAX_PARALLEL )); do wait -n 2>/dev/null || true; done
    eval "$cmd &"; fi
  i=$((i + 1))
done
[[ "$DRY" == 1 ]] && exit 0
wait 2>/dev/null || true
echo "=== AGGREGATE ==="
$PY - "$SHAPES_TXT" <<'PYEOF'
import json, sys
from pathlib import Path
shapes=[l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]
root=Path("TrainData/TOSCA/mesh_multilevel")
npass=0; fails=[]; miss=[]
for s in shapes:
    f=root/s/"mesh_validation.json"
    if not f.exists(): miss.append(s); continue
    r=json.loads(f.read_text())
    if r.get("ok"): npass+=1
    else: fails.append((s, r.get("error") or f"src={r.get('sources_exact_all')} norm={r.get('normals_all')} nonmanf={r.get('nonmanifold_total')}"))
print(f"PASS {npass}/{len(shapes)}  fail={len(fails)}  missing={len(miss)}")
for s,why in fails: print(f"  FAIL {s}: {why}")
if miss: print(f"  MISSING: {miss}")
PYEOF
echo "done."

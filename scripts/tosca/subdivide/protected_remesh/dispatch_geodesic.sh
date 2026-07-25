#!/bin/bash
# dispatch_geodesic.sh — VTP geodesic GT for each sweep in a sources txt, one srun
# per sweep, round-robin across nodes.  FPS pool = --num_sources (default 64);
# --current_sources controls how many of that pool to compute (nested: 1 pilot,
# then 32, then 64).  Reuses the cached embedded_mesh (with orphans); orphans get
# a barycentric-fallback geodesic (isolated verts are stripped before the solver).
#
#   bash dispatch_geodesic.sh --sources <txt> --current_sources 1 --dry
set -eo pipefail
ROOT=/home/rotem.shezaf/RaDe-GS
PY=/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3
SOURCES=""; NUM_SOURCES=64; CURRENT=1; METHOD=vtp; SEED=42
NODES=(gipdeep9 gipdeep12 gipdeep13 gipdeep14); MEM=120G; TIME=06:00:00; DRY=0
SBATCH=1; EXCLUDE="gipdeep7,gipdeep11,gipdeep1"   # sbatch by default (survives teardown)
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sources) SOURCES="$2"; shift 2 ;;
    --num_sources) NUM_SOURCES="$2"; shift 2 ;;
    --current_sources) CURRENT="$2"; shift 2 ;;
    --method) METHOD="$2"; shift 2 ;;
    --nodes) IFS=',' read -ra NODES <<< "$2"; shift 2 ;;
    --exclude) EXCLUDE="$2"; shift 2 ;;
    --srun) SBATCH=0; shift ;;     # legacy: srun + wait (dies on teardown)
    --mem) MEM="$2"; shift 2 ;;
    --time) TIME="$2"; shift 2 ;;
    --dry) DRY=1; shift ;;
    *) echo "unknown $1" >&2; exit 2 ;;
  esac
done
[[ -f "$SOURCES" ]] || { echo "ERROR: --sources <txt> required/found" >&2; exit 2; }
LOG_DIR="$ROOT/_geodesic_logs"; mkdir -p "$LOG_DIR"

JOBS=()
while IFS= read -r line; do
  [[ -z "$line" || "$line" == \#* ]] && continue
  JOBS+=("$line")
done < "$SOURCES"
echo "geodesic: ${#JOBS[@]} sweeps  ·  method=$METHOD  num_sources=$NUM_SOURCES  current_sources=$CURRENT  ·  nodes=${NODES[*]}"

echo "mode=$([[ $SBATCH == 1 ]] && echo sbatch || echo srun)  exclude=$EXCLUDE"
PYCALL="$PY -u $ROOT/GenerateData/compute_gaussian_geodesic_distances_tosca.py"
i=0
for sw in "${JOBS[@]}"; do
  shape=$(echo "$sw" | awk -F/ '{print $9}')
  sweep=$(basename "$sw")
  node="${NODES[$((i % ${#NODES[@]}))]}"
  log="$LOG_DIR/${shape}_${sweep}_c${CURRENT}.log"
  args="--gaussian_output $sw --shape $shape --mesh_type gt --embed_gaussians \
--num_sources $NUM_SOURCES --current_sources $CURRENT --geodesic_method $METHOD --seed $SEED"
  if [[ "$SBATCH" == 1 ]]; then
    # Independent batch job — survives session/tmux teardown. SLURM picks any
    # non-excluded node with resources (pends if busy, never client-killed).
    cmd="sbatch --exclude=$EXCLUDE --cpus-per-task=8 --mem=$MEM --time=$TIME \
--job-name=geo_${shape}_${sweep} --output='$log' --wrap=\"$PYCALL $args\""
  else
    cmd="srun --nodelist=$node --cpus-per-task=8 --mem=$MEM --time=$TIME \
--job-name=geo_${shape}_${sweep} $PYCALL $args &> '$log'"
  fi
  if [[ "$DRY" == 1 ]]; then echo "[$i] $shape/$sweep -> $log"; [[ $i == 0 ]] && echo "    $cmd"
  elif [[ "$SBATCH" == 1 ]]; then echo "[$i] submit $shape/$sweep"; eval "$cmd"
  else echo "[$i] srun $shape/$sweep on $node"; eval "$cmd &"; fi
  i=$((i+1))
done
if [[ "$DRY" == 1 ]]; then :
elif [[ "$SBATCH" == 1 ]]; then echo "Submitted $i independent sbatch jobs (no wait — they survive teardown)."
else echo "Dispatched $i geodesic jobs; waiting ..."; wait; echo "ALL GEODESIC JOBS DONE."; fi

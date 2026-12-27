#!/usr/bin/env bash
# build_caps.sh — build + validate the spherical-cap evaluation meshes of E1
# (plans/plan_experiment_run_E1_E3_2026-12-17.md, step E1-2). CPU only.
#
#   bash scripts/sphere_mesh/iso_log/plan/build_caps.sh [--sets "cut16 gen16 gen32"]
#        [--shapes 80-84] [--cpus 4] [--node NODE] [--validate_only] [--dry_run]
#
# One srun per (set, sphere) on a compute node, all side by side; then one srun per set
# for the validation from disk (manifest_caps.json + validate_caps.json in the set root).
# Resumable: finished caps are skipped (--skip_existing).
# Sets -> roots: cut16 = TrainData/Sphere/mesh_caps_iso_cut16 (cut from the 1,740,800-vertex
# spheres, same vertices), gen16 = ..._gen16 (generated, same mesh size), gen32 = ..._gen32
# (generated, half the mesh size).
set -euo pipefail
cd "$(dirname "$0")/../../../.."
SETS="cut16 gen16 gen32"; SHAPES="80-84"; CPUS=4; NODE=""; VALIDATE_ONLY=false; DRY=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --sets) SETS="$2"; shift 2;;       --shapes) SHAPES="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;       --node) NODE="$2"; shift 2;;
    --validate_only) VALIDATE_ONLY=true; shift;;  --dry_run) DRY=true; shift;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
PY="$HOME/miniconda3/envs/geo_splat/bin/python"
GEN="GenerateData/sphere_mesh/create_sphere_cap.py"
SRUN=(srun --cpus-per-task="$CPUS" --time=04:00:00 --quiet)
[[ -n "$NODE" ]] && SRUN+=(--nodelist="$NODE")
expand() { "$PY" -c "
import sys
out=[]
for t in sys.argv[1].replace(' ','').split(','):
    if '-' in t:
        a,b=t.split('-'); out+=range(int(a),int(b)+1)
    elif t: out.append(int(t))
print(' '.join(map(str,out)))" "$1"; }
IDS=$(expand "$SHAPES")

if [[ "$VALIDATE_ONLY" != true ]]; then
  pids=()
  for set in $SETS; do
    logdir="TrainData/Sphere/mesh_caps_iso_${set}/_gen_logs"
    for i in $IDS; do
      cmd=("${SRUN[@]}" --job-name="cap_${set}_${i}" env OMP_NUM_THREADS="$CPUS" "$PY" "$GEN" --preset "$set" --shapes "$i" --skip_existing)
      if [[ "$DRY" == true ]]; then echo "[dry_run] ${cmd[*]}"; continue; fi
      mkdir -p "$logdir"
      "${cmd[@]}" > "$logdir/sphere${i}.log" 2>&1 &
      pids+=($!)
    done
  done
  fail=0
  for p in "${pids[@]:-}"; do [[ -n "$p" ]] && { wait "$p" || fail=1; }; done
  [[ "$DRY" == true ]] && exit 0
  for set in $SETS; do tail -q -n 2 TrainData/Sphere/mesh_caps_iso_${set}/_gen_logs/sphere*.log; done
  [[ $fail -ne 0 ]] && { echo "build_caps: at least one build FAILED (see _gen_logs)"; exit 1; }
fi

rc=0
for set in $SETS; do
  cmd=("${SRUN[@]}" --job-name="capval_${set}" "$PY" "$GEN" --preset "$set" --shapes "$SHAPES" --validate)
  if [[ "$DRY" == true ]]; then echo "[dry_run] ${cmd[*]}"; continue; fi
  "${cmd[@]}" || rc=1
done
exit $rc

#!/usr/bin/env bash
# run_diagnostics.sh — follow-up checks of 2026-12-07 (plan_haber_h_embedding_correction,
# Log "2026-12-07"). Run INSIDE a GPU host allocation (no srun). Resumable.
#
#   bash scripts/sphere_mesh/iso_log/haber/run_diagnostics.sh --mode onestep|seeded|hfix8 \
#       --name <checkpoint name> [--haber] [--parallel 6]
#
#   onestep  ONE-STEP test (--oracle_inputs): every update sees the exact distances of its
#            visited neighbours; sets = 16 trained levels, 8 in-between, h_min/2 (20 spheres),
#            h_min/4 (spheres 80-84). Results get the '_onestep' suffix.
#   seeded   standard propagation with the first ring around the source seeded
#            (--seed_mode all_visited); trained levels + h_min/2, /4. Suffix '_seeded'.
#   hfix8    h-embedding arms: embedded h frozen at h_min, on h_min/8 (spheres 80-84).
#   --haber  the checkpoint is a Haber arm (configs / checkpoints under ..._iso_log_haber)
set -eo pipefail
MODE=""; NAME=""; PAR=6; SUB="mesh_multilevel_iso_log"; HMIN=0.0465
while [[ $# -gt 0 ]]; do case "$1" in
  --mode) MODE="$2"; shift 2;; --name) NAME="$2"; shift 2;; --parallel) PAR="$2"; shift 2;;
  --haber) SUB="mesh_multilevel_iso_log_haber"; shift;; --h_min) HMIN="$2"; shift 2;;
  *) echo "unknown arg $1"; exit 2;; esac; done
cd "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)"
CONFIG="models/configs/sphere/$SUB/combined_${NAME}.yaml"
CKPT="checkpoints/sphere/$SUB/${NAME}/best_model.pth"
[ -f "$CONFIG" ] && [ -f "$CKPT" ] || { echo "missing $CONFIG or $CKPT" >&2; exit 2; }
G=TrainData/Sphere
fleet() {  # $1=set $2=mesh_root $3=levels $4=shapes $5=extra $6=suffix
  python scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py --train_config "$CONFIG" \
      --model_path "$CKPT" --ring 4 --tag "haber_${NAME}_$1" --mesh_root "$2" --levels "$3" \
      --shapes "$4" --parallel "$PAR" --extra="$5" --log_suffix="$6" \
      || echo "[diag] WARNING: fleet $1 $6 had failures"
}
echo "[diag] $(date '+%F %T') $MODE $NAME host=$(hostname)"
case "$MODE" in
  onestep)
    X="--oracle_inputs"; S=_onestep
    fleet trained "$G/mesh_multilevel_iso_log"     1-16 80-99 "$X" $S
    fleet between "$G/mesh_multilevel_iso_log_mid" 1-8  80-99 "$X" $S
    fleet fine2   "$G/mesh_multilevel_iso"         5    80-99 "$X" $S
    fleet fine4   "$G/mesh_multilevel_iso"         3    80-84 "$X" $S ;;
  seeded)
    X="--seed_mode all_visited --out_suffix _seeded"; S=_seeded
    fleet trained "$G/mesh_multilevel_iso_log"     1-16 80-99 "$X" $S
    fleet fine24  "$G/mesh_multilevel_iso"         5,3  80-99 "$X" $S ;;
  hfix8)
    fleet fine8 "$G/mesh_multilevel_iso" 1 80-84 "--h_override $HMIN" _hfix ;;
  *) echo "--mode onestep|seeded|hfix8"; exit 2;;
esac
echo "[diag] $(date '+%F %T') DIAG DONE $MODE $NAME"

#!/bin/bash
#
# Per-animal NCC-3D Gaussian sweep launcher.
#
# For each requested shape, run ONLY the sweep configs that already exist for that
# shape's ANIMAL in the gaussian-sources txt (e.g. cat1 -> the cat sweeps u16/u17/u20).
# One srun (N GPUs) on a chosen node; loops over animals, each calling
# benchmark_sweep_ncc3d.sh --configs <that animal's sweep set>.
#
# USAGE:
#   bash scripts/tosca/benchmark/sweep_per_animal_ncc3d_tmux.sh \
#       --shapes cat1,cat3,centaur2,david1,... --node gipdeep7 --gpus 3
#
# OPTIONS:
#   --shapes LIST        Comma-separated shapes to sweep (REQUIRED)
#   --node NAME          SLURM node                       (default: gipdeep7)
#   --gpus N             GPUs to request                  (default: 3)
#   --cpus N             CPUs to request                  (default: 8)
#   --time HH:MM:SS      SLURM time limit                 (default: 96:00:00)
#   --session NAME       tmux session name                (default: tosca_sweep_per_animal)
#   --conda_env NAME     Conda env                        (default: geo_splat)
#   --sources_txt PATH   Per-animal sweep sets come from here
#                        (default: DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt)
#   --max_parallel N     Parallel GPU jobs                (default: 3)
#   --max_parallel_cpu N Parallel CPU eval jobs           (default: 6)
#   --extra "ARGS"       Extra args to benchmark_sweep_ncc3d.sh (default: --no_wandb --skip_existing)
#   --dry_run            Print plan + srun command, run nothing
set -e

NODE="gipdeep7"; GPUS=3; CPUS=8; TIME="96:00:00"
SESSION="tosca_sweep_per_animal"; CONDA_ENV="geo_splat"
SHAPES=""
SOURCES_TXT="DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
MAX_PARALLEL=3; MAX_PARALLEL_CPU=6
EXTRA="--no_wandb --skip_existing"
DRY_RUN=false

while [[ $# -gt 0 ]]; do
  case $1 in
    --shapes) SHAPES="$2"; shift 2;;
    --node) NODE="$2"; shift 2;;
    --gpus) GPUS="$2"; shift 2;;
    --cpus) CPUS="$2"; shift 2;;
    --time) TIME="$2"; shift 2;;
    --session) SESSION="$2"; shift 2;;
    --conda_env) CONDA_ENV="$2"; shift 2;;
    --sources_txt) SOURCES_TXT="$2"; shift 2;;
    --max_parallel) MAX_PARALLEL="$2"; shift 2;;
    --max_parallel_cpu) MAX_PARALLEL_CPU="$2"; shift 2;;
    --extra) EXTRA="$2"; shift 2;;
    --dry_run) DRY_RUN=true; shift;;
    --help|-h) sed -n '2,/^set -e/p' "$0" | grep '^#' | sed 's/^# \?//'; exit 0;;
    *) echo "Unknown option: $1"; exit 1;;
  esac
done

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$PROJECT_ROOT"
[ -n "$SHAPES" ] || { echo "Error: --shapes is required"; exit 1; }
[ -f "$SOURCES_TXT" ] || { echo "Error: sources_txt not found: $SOURCES_TXT"; exit 1; }

animal_of() { sed -E 's/[0-9]+$//' <<<"$1"; }

# Build animal -> ordered-unique config set from the UNCOMMENTED sweep_u<NN> lines in the txt.
declare -A ANIMAL_CFGS
while IFS= read -r line; do
  line="${line%%#*}"; [[ -z "${line// }" ]] && continue
  shape=$(sed -E 's|.*/ncc_3d_texture/([^/]+)/.*|\1|' <<<"$line")
  cfg=$(sed -E 's|.*/sweep_(u[0-9]+).*|\1|' <<<"$line")
  [[ "$cfg" =~ ^u[0-9]+$ ]] || continue
  a=$(animal_of "$shape")
  case ",${ANIMAL_CFGS[$a]:-}," in *",$cfg,"*) ;; *) ANIMAL_CFGS[$a]="${ANIMAL_CFGS[$a]:+${ANIMAL_CFGS[$a]},}$cfg";; esac
done < "$SOURCES_TXT"

# Group requested shapes by animal.
declare -A GROUP
IFS=',' read -ra SHL <<< "$SHAPES"
for s in "${SHL[@]}"; do a=$(animal_of "$s"); GROUP[$a]="${GROUP[$a]:+${GROUP[$a]},}$s"; done

# Build the inner command (one benchmark_sweep_ncc3d.sh call per animal).
INNER="cd $PROJECT_ROOT && source \$(conda info --base)/etc/profile.d/conda.sh && conda activate $CONDA_ENV"
PLAN=""; SKIPPED=""
for a in $(printf '%s\n' "${!GROUP[@]}" | sort); do
  cfgs="${ANIMAL_CFGS[$a]:-}"
  shapes_csv="${GROUP[$a]}"
  if [ -z "$cfgs" ]; then SKIPPED="$SKIPPED $a:[$shapes_csv]"; continue; fi
  PLAN="$PLAN\n  $a  shapes=[$shapes_csv]  configs=[$cfgs]"
  INNER="$INNER && bash scripts/tosca/benchmark/benchmark_sweep_ncc3d.sh --shapes $shapes_csv --textures ncc_3d --colmap_resolutions high_res_subdivide_butterfly_3,high_res_subdivide_butterfly_4 --light_id 0 --iterations 45000 --resolution 1 --data_device cpu --configs $cfgs --max_parallel $MAX_PARALLEL --max_parallel_cpu $MAX_PARALLEL_CPU $EXTRA"
done

SRUN="srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '$INNER'"

echo "============================================================"
echo "Per-animal NCC-3D sweep  (node=$NODE gpus=$GPUS cpus=$CPUS session=$SESSION)"
echo "  sources_txt: $SOURCES_TXT"
echo -e "  plan:$PLAN"
[ -n "$SKIPPED" ] && echo "  SKIPPED (no sweeps in txt):$SKIPPED"
echo "============================================================"
echo "  srun: $SRUN"
echo ""
if [ "$DRY_RUN" = true ]; then echo "[DRY RUN] nothing executed."; exit 0; fi

if tmux has-session -t "$SESSION" 2>/dev/null; then
  tmux send-keys -t "$SESSION" "$SRUN" Enter
else
  tmux new-session -d -s "$SESSION"; sleep 0.5; tmux send-keys -t "$SESSION" "$SRUN" Enter
fi
echo "Attach with:  tmux attach -t $SESSION"

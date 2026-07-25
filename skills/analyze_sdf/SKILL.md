---
name: analyze_sdf
description: |
  Compare alpha-SDF search modes (alpha / derivative / laplacian / binary) on a
  single Gaussian-splatting output against a GT mesh. Produces RMSE / MAE /
  sign-accuracy and a winner declaration. Triggers a hyperparameter sweep for
  the losing mode only when results are within 5%.
created: 2026-05-19
source_plan: plans/plan_sdf_subdivide_sources_txt_and_mode_compare.md
---

# Methodology

## 1. Required inputs

| variable      | description                                                                                          |
|---------------|------------------------------------------------------------------------------------------------------|
| `SRC`         | Colmap source path (parent of `MODEL`).                                                              |
| `MODEL`       | Gaussian output dir containing `point_cloud/iteration_<N>/`.                                          |
| `GT_MESH`     | Ground-truth mesh PLY (e.g. `TrainData/TOSCA/processed/<shape>/mesh_*.ply`).                          |
| `OUT_DIR`     | `analysis/<scene_tag>/` — destination for `metrics.json` / `summary.md` / `tune_grid.csv`.            |

## 2. Mode compatibility — CRITICAL before launching any run

| Mode        | Requires `--side_override`  | Works without it?       | Notes |
|-------------|----------------------------|-------------------------|-------|
| `alpha`     | **YES** (above / below)    | NO — 100% floaters      | Bracket needs directional alpha bias; all-cameras bell puts esdf>0 on both sides. |
| `binary`    | **YES** (above / below)    | NO — 100% floaters      | Identical bracket to Mode A; same failure mode. |
| `derivative`| **YES** (all_cameras)      | NO — poor coverage      | Needs bell-peak signal from 360° cameras. |
| `laplacian` | Optional                   | Partial — sign unreliable | Inflection search OK; but sign assignment depends on reliable normals. |

**Root cause of Mode A/Binary failure without side_override** (confirmed cat0, May 2026):  
`esdf_left > 0` for ~99.9% of all Gaussians on TOSCA all-cameras data.
The 8×max_scale bracket endpoints are both in the low-alpha regime (alpha < tau)
→ no sign straddling → 100% floaters.  
Normal flipping: ~50% flipped (`normal_flipped ≈ n/2`) = orientation is unreliable → sign prediction unreliable for Mode C too.

## 3. Run modes (WITH side_override for valid results)

```bash
# Mode C: tolerates all-cameras but sign is unreliable without side_override
python calculate_sdf.py -s $SRC -m $MODEL --eval \
  --search_mode laplacian --output_suffix mode_c

# Mode A: REQUIRES side_override for a valid bracket
python calculate_sdf.py -s $SRC -m $MODEL --eval \
  --search_mode alpha --side_override above --output_suffix mode_a_above

# Mode B: REQUIRES all_cameras for the derivative bell-peak
python calculate_sdf.py -s $SRC -m $MODEL --eval \
  --search_mode derivative --side_override all_cameras --output_suffix mode_b

# Mode Binary: REQUIRES side_override (same as Mode A)
python calculate_sdf.py -s $SRC -m $MODEL --eval \
  --search_mode binary --side_override above --output_suffix mode_binary_above
```

Each run produces `point_cloud/iteration_<N>/centers_sdf_<suffix>.ply`.

## 3. Per-mode evaluation

```bash
python test_sdf_accuracy.py -m $MODEL --mesh_path $GT_MESH \
  --ply_name centers_sdf_<suffix>.ply \
  --json_name sdf_accuracy_<suffix>.json
```

The JSON exposes (among others):
- `global.rmse`, `global.mae`, `global.pearson_r`, `global.spearman_rho`
- `near_surface.rmse`, `near_surface.mae`, `near_surface.sign_accuracy`
- `sign_accuracy`, `inside_sign_accuracy`, `outside_sign_accuracy`,
  `balanced_sign_accuracy`
- `inside.rmse`, `outside.rmse`, `floater_frac`

## 4. Decision rule

Let A = mode under test (alpha), C = laplacian, B = binary.

For any pair (X, Y):
- `X` wins iff `RMSE_X ≤ 1.05 · RMSE_Y` AND `sign_acc_X ≥ sign_acc_Y`.
- If both pairwise checks fail → call it inconclusive → tune the loser.

Default ranking: pick the winner of (alpha vs laplacian) first, then break
ties against binary using the same rule.

## 5. Hyperparameter sweep (only if inconclusive)

Loser-specific sweep via env vars:

| mode      | env var                  | suggested grid                       |
|-----------|--------------------------|--------------------------------------|
| laplacian | `RADEGS_K_LAP`           | `{0.35, 0.5, 0.75, 1.0}`             |
| laplacian | `RADEGS_K_EPS_LAP`       | `{0.15, 0.25, 0.4}`                  |
| derivative| `RADEGS_K_DERIV`         | `{0.35, 0.5, 0.75}`                  |
| derivative| `RADEGS_K_EPS_DERIV`     | `{0.25, 0.5, 0.75}`                  |
| alpha     | `--fork_heuristic`       | `{furthest, nearest, mean, max_grad}`|
| alpha/bin | `RADEGS_K_RADIUS_BRACKET`| `{4.0, 8.0, 12.0}`                   |

Per grid cell: emit `centers_sdf_<mode>_<param_tag>.ply`, then
`sdf_accuracy_<mode>_<param_tag>.json`. Pick the cell maximising
`sign_accuracy` subject to `RMSE ≤ best · 1.05`. Re-apply §4.

## 6. Output artefacts (under `$OUT_DIR/`)

- `metrics.json` — per-mode summary `{rmse, mae, sign_accuracy, floater_frac,
  hyperparams, source_ply}`.
- `summary.md` — single-page markdown: input table, per-mode metric table,
  decision-rule trace, declared winner, reproduction commands.
- `tune_grid.csv` (only if §5 ran) — `mode, param_tag, K1, K2, rmse, mae,
  sign_accuracy, floater_frac`.

## 7. Warning signs

- `sign_accuracy < 0.5` with large sample size → systematic sign reversal.  
  Cause: wrong normal orientation (SDF-consistency flipping failed for this dataset+side_override combo).  
  Action: re-run with appropriate `--side_override`.
- `pearson_r < 0.1` → SDF magnitudes uncorrelated with GT.  
  Combined with `sign_acc < 0.5`: mode is producing random SDF relative to GT. Do not tune — fix side_override first.
- `left_outside ≈ n_gaussians` in bracket diagnostics → Mode A/Binary 100% floaters.  
  Action: add `--side_override above` or `--side_override below`.
- `normal_flipped ≈ n/2` (50%) → normal orientation unreliable; sign predictions will be noisy across all modes.
- Mode with `finite_ratio < 0.01` → treat as **FAILED**; loses unconditionally in decision rule §5.

## 8. Contract reminders (per project convention)

- **`--side_override` is required** for Mode A / Binary (above/below) and Mode B (all_cameras).
  Without it they produce 100% floaters on TOSCA all-cameras data.
- Mode C can run without side_override but sign accuracy is unreliable (empirically 32% on cat0).
- `--output_suffix mode_<x>` must always be set to avoid overwriting canonical `centers_sdf.ply`.
- `centers_sdf_<suffix>.ply` lives under `MODEL/point_cloud/iteration_<latest>/`.

## 8. Reusable invocation template

```bash
SRC=...; MODEL=$SRC/sweep_uK; GT_MESH=TrainData/TOSCA/processed/<shape>/mesh_*.ply
OUT=analysis/<scene_tag>
mkdir -p "$OUT"

for mode in alpha laplacian binary; do
  case $mode in alpha) tag=mode_a;; laplacian) tag=mode_c;; binary) tag=mode_binary;; esac
  python calculate_sdf.py -s $SRC -m $MODEL --eval --search_mode $mode --output_suffix $tag
  python test_sdf_accuracy.py -m $MODEL --mesh_path $GT_MESH \
    --ply_name centers_sdf_${tag}.ply --json_name sdf_accuracy_${tag}.json
done
# then assemble $OUT/summary.md from the three sdf_accuracy_*.json files
```

---

## 9. Empirical results — cat0/sweep_u17 (2026-05-19, no side_override)

**Setup:** 148,823 Gaussians, 787 cameras (all-cameras), iteration 45000.  
**GT mesh:** `TrainData/TOSCA/processed/cat0/mesh_high_res_arc0.857965_subdivide_butterfly_3_res_0.106563.ply`

| Mode    | Coverage | RMSE  | Pearson r | Sign acc | bal. sign acc | Verdict |
|---------|----------|-------|-----------|----------|---------------|---------|
| Mode C  | 84.3%    | 0.319 | +0.070    | **32.4%** | 48.1%        | **FAILED** — sign reversed; r≈0 |
| Mode A  | 0.0%     | —     | —         | —        | —             | **FAILED** — 100% floaters |
| Binary  | 0.0%     | —     | —         | —        | —             | **FAILED** — 100% floaters |

- 98.4% of GT evaluations have GT SDF < 0 (inside mesh); Mode C predicts 68% as outside → systematic sign reversal.
- Bracket diagnostics: `esdf_left > 0` for 148,717/148,823 → Mode A/Binary cannot form valid bracket.
- `normal_flipped = 74918/148823` (50.3%) → normal orientation is random → unreliable sign for all modes.

**Conclusion:** A meaningful mode comparison requires `--side_override` matching each mode's design assumption.
Specifically: Mode A/Binary need `above` or `below`; Mode C needs either `all_cameras` or a reliable normal-orientation signal.

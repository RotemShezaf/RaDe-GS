# sdf_analysis — Per-Gaussian Signed Distance Function

Analysis, debug, and sweep scripts for estimating the signed distance from each 3D Gaussian center to the implicit surface defined by the trained opacity field.

---

## Background

After training a Gaussian splatting model, each Gaussian center may be **on** the surface, **inside** it, or a floating outlier. Knowing this signed distance per Gaussian is useful as a Transformer feature and for floater filtering.

The opacity field `α(t)` along the Gaussian's minimum-scale axis (its "normal") encodes the surface: `α` rises from 0 → ~1 as the probe approaches the surface center, then falls back. The surface crossing `α = τ` (default `τ = 0.5`) is one estimate of the surface position. More sophisticated methods use the derivative peak or the Laplacian inflection.

The core computation is in two files **at the project root**:
- [`calculate_sdf.py`](../calculate_sdf.py) — CLI: computes SDF for a full trained model, writes `centers_sdf.ply`
- [`calculate_centers_sdf.py`](../calculate_centers_sdf.py) — API: per-Gaussian binary search + all three search modes

---

## Search Modes

The SDF is estimated by probing `α(t)` along the Gaussian normal and locating the surface position:

### Mode A — `alpha=τ` crossing (`--search_mode alpha`)

Binary search for the point `t*` where `α(t*) = τ`. Stable and simple. Works well on TOSCA where irregular geometry makes derivative-based methods noisy.

```
t_surface = root of (α(t) - τ = 0)
SDF = -t_surface          (negative = inside)
```

**Key parameter**: `RADEGS_K_RADIUS_BRACKET` (default 8.0) — bracket half-width in units of `max_scale`.

### Mode B — derivative peak (`--search_mode derivative`)

Locates the `t` where `dα/dt = 0` (the peak of alpha along the normal). Theoretically this is the Gaussian center projected onto the surface.

### Mode C — Laplacian inflection (`--search_mode laplacian`)

Locates the inflection point where `d²α/dt² = 0`. Requires a narrow bracket (`K_LAP = 0.5 × min_scale`) to avoid the flat tails where α ≈ 0 on both sides.

**Key parameters**: `RADEGS_K_LAP` (default 0.5), `RADEGS_K_EPS_LAP` (default 0.25).  
Best config found on Saddle: `K_LAP=0.5, K_EPS_LAP=0.25` → 13.5% floater, median error 2.15e-3. See [MODE_C_TUNING_REPORT.md](MODE_C_TUNING_REPORT.md).

### `max(α)` — argmax of profile

Simplest possible: `t_surface = argmax α(t)`. No derivatives. Compared in `analyze_max_alpha.py`.

---

## Analysis Workflow

```
# Step 1 — GPU: cache alpha profiles (run once per scene)
python sdf_analysis/save_raw_alpha_profiles.py \
    -s <colmap_source> -m <model_output> \
    --n_gaussians 500 --n_points 1000 \
    --side_override all_cameras \
    --surface_type HyperbolicParaboloid \
    --out_dir analysis_output/raw_alpha_profiles_s500_p1000_all_cameras

# Step 2 — CPU: compare methods on cached profiles
python sdf_analysis/analyze_max_alpha.py
python sdf_analysis/analyze_max_laplacian.py

# Step 3 — GPU: deeper Mode C analysis
python sdf_analysis/analyze_mode_c_inflections.py \
    -s <source> -m <model> \
    --surface_type HyperbolicParaboloid \
    --out_dir analysis_output/mode_c_inflection_report

# Step 4 — GPU: debug single Gaussians
python sdf_analysis/debug_sdf_methods_single.py \
    -s <source> -m <model> \
    --gauss_idx 0 1 2 3 4 \
    --surface_type HyperbolicParaboloid \
    --side_override above \
    --out_dir analysis_output/phase1_debug

# Step 5 — GPU: Mode C hyperparameter sweep
python sdf_analysis/sweep_mode_c.py \
    -s <source> -m <model> \
    --surface_type Saddle --tau 0.5 \
    --side_override all_cameras \
    --out_dir /tmp/sweep_C_saddle

# Step 6 — GPU: compute and save SDF for all Gaussians
python calculate_sdf.py \
    -s <source> -m <model> \
    --search_mode alpha \
    --side_override above          # for polynomial surfaces
    # OR:
    --mesh_path <path/to/cat0.off> # for TOSCA
    # --n_extra_views 50           # optional Fibonacci augmentation
```

---

## Script Reference

### Profile caching and offline analysis

| Script | Purpose |
|--------|---------|
| `save_raw_alpha_profiles.py` | GPU: render and cache alpha profiles to `.npz` |
| `process_inflections_from_raw_alpha.py` | CPU: post-process cached profiles with different thresholds/smoothing |
| `robust_inflection_detector.py` | Utility class: Savitzky-Golay + thresholded inflection detection |

### Method comparison (CPU, load from cached `.npz`)

| Script | Purpose |
|--------|---------|
| `analyze_max_alpha.py` | `max(α)` vs `min_deriv` vs `max_laplacian` vs hybrid |
| `analyze_max_laplacian.py` | `max(d²α/dt²)` vs `min(dα/dt)` bias and correlation |
| `analyze_mode_c_inflections.py` | Mode C inflection: coverage, distance-between-inflections, error to GT |
| `analyze_sdf_correlation.py` | Pearson/Spearman correlation between `centers_sdf.ply` and GT distance (polynomial) |
| `analyze_sdf_correlation_tosca.py` | Same correlation analysis for TOSCA |
| `analyze_far_gaussians.py` | Characterise Gaussians far from the mesh (floaters) |
| `analyze_far_gaussians_v2.py` | Deeper floater analysis: best discriminating features |
| `diagnose_signal_vs_bias.py` | Diagnose if `min_deriv` robustness is signal vs alpha bias |

### Single-Gaussian debug (GPU)

| Script | Purpose |
|--------|---------|
| `debug_sdf_methods_single.py` | Plot `α(t)`, `dα/dt`, `d²α/dt²` + all mode candidates for selected Gaussian indices |
| `debug_alpha_derivative_profile.py` | Sweep K_DERIV; visualize derivative profiles |
| `debug_alpha_peak_vs_surface.py` | Is the rendered surface shifted, or is alpha broken? |
| `debug_alpha_on_surface.py` | Sparsity check: is `α ≈ 0.5` at GT surface points? |
| `debug_dual_alpha.py` | Debug dual-side alpha probing (above + below normal) |
| `debug_newton_sdf.py` | Newton-step SDF root-finding debug |
| `debug_synth_views.py` | Quick check: do synthetic Fibonacci views render anything? |
| `validate_laplacian_sdf.py` | Large-sample GPU study: Mode B (peak) + Mode C (inflections) vs GT projection |
| `test_sdf_accuracy.py` | Evaluate `centers_sdf.ply` accuracy against GT (mesh raycast or analytic polynomial) |

### Hyperparameter sweeps (GPU)

| Script | Purpose |
|--------|---------|
| `sweep_mode_a.py` | Sweep `K_RADIUS_BRACKET` for Mode A |
| `sweep_mode_c.py` | Sweep `K_LAP × K_EPS_LAP` grid for Mode C |
| `sweep_laplacian_intervals.py` | Extended Laplacian bracket parameter sweep |

### Utilities

| Script | Purpose |
|--------|---------|
| `extra_views.py` | Generate Fibonacci-sphere synthetic viewpoints for alpha augmentation |

---

## Key Output Paths

| Path | Description |
|------|-------------|
| `<model>/point_cloud/iteration_N/centers_sdf.ply` | Per-Gaussian SDF: columns x,y,z,sdf |
| `analysis_output/raw_alpha_profiles_s500_p1000_all_cameras/raw_alpha.npz` | Cached profiles: alpha_profiles(500,1000), t_world(500,1000), gt_t(500) |
| `analysis_output/mode_c_inflection_report/` | per_gaussian.csv, summary.json, report.txt |
| `analysis_output/method_comparison_max_alpha.png` | Error histogram + GT vs detected scatter plots |
| `analysis_output/max_laplacian_vs_min_deriv.png` | Feature error correlation plots |

---

## Command Reference: `calculate_sdf.py`

```
python calculate_sdf.py -s <source> -m <model> [options]

Key options:
  --search_mode   alpha | derivative | laplacian | binary
  --side_override above | below | all_cameras
  --surface_type  Paraboloid | HyperbolicParaboloid | Saddle  (polynomial only)
  --mesh_path     path/to/shape.off                           (TOSCA)
  --tau           float (default 0.5) — alpha iso-level for surface
  --n_extra_views int   — add N synthetic Fibonacci sphere views
  --hemisphere    full | above | below                        (for extra views)
  --output_suffix str   — write centers_sdf_{suffix}.ply instead
  --use_all_cameras     — bypass side filtering, use all training views
```

### SDF sign convention

`sdf = 0.5 - alpha_integrated`:
- `sdf < 0` → center **inside** the surface cloud (alpha > 0.5)
- `sdf > 0` → center **outside** (alpha < 0.5)
- `sdf = inf` → floater (no zero-crossing found)

### Side filtering

Polynomial surfaces: cameras on only one side see the surface correctly.  
- Use `--side_override above` (or `below`) to restrict to same-side cameras.  
- Use `--side_override all_cameras` for Mode B/C which use all-view alpha profiles.

TOSCA: provide `--mesh_path` — the script automatically detects which cameras face each surface region.

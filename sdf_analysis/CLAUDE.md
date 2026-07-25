# sdf_analysis/ — Per-Gaussian SDF Analysis

## Purpose

This folder contains all **analysis, debug, and sweep scripts** for the per-Gaussian signed distance function (SDF) research track. The SDF gives each Gaussian center a signed distance to the implicit surface, making it a candidate feature for the geodesic Transformer.

The **core pipeline files** live at the project root (not here) because they are also called from train/patch-generation scripts:

| File | Location | Role |
|------|----------|------|
| `calculate_sdf.py` | root | CLI entry point — runs SDF for a trained Gaussian model |
| `calculate_centers_sdf.py` | root | Core per-Gaussian binary search + all three search modes |

---

## Research Goal

Find the most accurate method to estimate, for each Gaussian center, the signed distance to the surface defined by the opacity field `α = τ`. This SDF will eventually be used as a feature input to the `GaussianPatchTransformer` (see [models/CLAUDE.md](../models/CLAUDE.md)).

**Current status: Experimental.** Multiple modes are being compared; no definitive winner across both polynomial and TOSCA data.

---

## Three Search Modes

All modes probe the alpha field `α(t)` along the Gaussian's minimum-scale axis (fitted normal) at `center + t * normal`:

| Mode | Signal used | Heuristic |
|------|------------|-----------|
| **A** — `alpha` | `α(t) = τ` crossing | Binary search inside `±K_RADIUS_BRACKET × max_scale` |
| **B** — `derivative` | `dα/dt = 0` peak | Root of derivative (opacity ridge) |
| **C** — `laplacian` | `d²α/dt² = 0` inflection | Laplacian sign change at `K_LAP × min_scale` bracket |
| `max(α)` | `argmax α(t)` | Simplest; no derivatives |

**Key env-var tuning constants (in `calculate_centers_sdf.py`):**

```
RADEGS_K_RADIUS_BRACKET      default 8.0   — Mode A bracket half-width
RADEGS_K_RADIUS_BRACKET_LADDER               — Mode A adaptive ladder e.g. "4,8,16"
RADEGS_K_LAP                 default 0.5   — Mode C bracket half-width
RADEGS_K_EPS_LAP             default 0.25  — Mode C finite-diff step
```

### Current Hypothesis

- **Theoretically**, Mode C (inflection = Laplacian zero-crossing) should be most accurate because `dα/dt` peaks at the surface boundary.
- **Empirically**, Mode A works better for TOSCA — likely because TOSCA Gaussians are irregular and Laplacian/derivative methods amplify numerical noise.
- Mode C tuning results on Saddle (polynomial): best `K_LAP=0.5, K_EPS_LAP=0.25`, floater ~13.5%, median error ~2.15e-3. See [MODE_C_TUNING_REPORT.md](MODE_C_TUNING_REPORT.md).

---

## Script Inventory

### Core Analysis (CPU, load cached profiles)

These scripts all load `analysis_output/raw_alpha_profiles_s500_p1000_all_cameras/raw_alpha.npz`.  
**Run `save_raw_alpha_profiles.py` once on a GPU node first**, then run these freely on CPU.

| Script | What it does |
|--------|-------------|
| `analyze_max_alpha.py` | Compare `max(α)` vs `min_deriv` vs `max_laplacian` vs hybrid |
| `analyze_max_laplacian.py` | Compare `max(d²α/dt²)` vs `min(dα/dt)`, check if averaging helps |
| `analyze_mode_c_inflections.py` | Full Mode C: coverage, distances between inflections, error to GT |
| `analyze_sdf_correlation.py` | Pearson/Spearman correlation between alpha-SDF and GT distance (polynomial) |
| `analyze_sdf_correlation_tosca.py` | Same correlation analysis for TOSCA shapes |
| `analyze_far_gaussians.py` | Analyze Gaussians far from the reconstructed mesh (floater characterisation) |
| `analyze_far_gaussians_v2.py` | Deeper floater analysis: find best discriminating features |
| `diagnose_signal_vs_bias.py` | Is min-deriv robustness TRUE signal or alpha bias? |

### GPU Analysis / Debug (require CUDA + trained model)

| Script | What it does |
|--------|-------------|
| `save_raw_alpha_profiles.py` | **Run first**: cache alpha profiles + GT signed-t to `.npz` |
| `process_inflections_from_raw_alpha.py` | CPU post-processing: vary threshold/smoothing without GPU |
| `robust_inflection_detector.py` | Savitzky-Golay + magnitude-threshold inflection utility (importable) |
| `debug_sdf_methods_single.py` | Per-Gaussian debug: plot α(t), dα/dt, d²α/dt² for selected indices |
| `debug_alpha_derivative_profile.py` | Sweep K_DERIV; plot alpha profile + derivative |
| `debug_alpha_peak_vs_surface.py` | Is the rendered surface shifted, or is alpha broken? |
| `debug_alpha_on_surface.py` | Check if α ≈ 0.5 at GT surface points (sparsity diagnostic) |
| `debug_dual_alpha.py` | Debug dual alpha probing (above + below normal) |
| `debug_newton_sdf.py` | Newton-step SDF root-finding debug |
| `debug_synth_views.py` | Check if synthetic Fibonacci views actually render anything |
| `validate_laplacian_sdf.py` | Large-sample GPU study: Mode B peak + Mode C inflections vs GT normal projection |
| `test_sdf_accuracy.py` | Evaluate `centers_sdf.ply` accuracy against GT (mesh raycast or analytic polynomial) |
| `verify_furthest_crossing.py` | Phase 3 verification: furthest multi-crossing is closer to surface — empirical test |
| `visualize_two_inflections.py` | Visualize the two Mode C inflection points detected at a fixed profile index |
| `run_phase6_aggregate.py` | Aggregate per-mode `test_sdf_accuracy` JSONs into a side-by-side summary table |

### Hyperparameter Sweeps (GPU, write JSON results)

| Script | What it does |
|--------|-------------|
| `sweep_mode_a.py` | Sweep `K_RADIUS_BRACKET` for Mode A; compare vs analytic GT |
| `sweep_mode_c.py` | Sweep `K_LAP × K_EPS_LAP` for Mode C; compute score = floater% + 50×median|err| |
| `sweep_laplacian_intervals.py` | Phase 5 sweep of Laplacian bracket parameters |

### Utilities

| Script | What it does |
|--------|-------------|
| `extra_views.py` | Generate synthetic Fibonacci-sphere viewpoints for alpha augmentation |

**Note**: `extra_views.py` is imported by `calculate_sdf.py` at root via `from sdf_analysis.extra_views import make_extra_fibonacci_views`.

### Reports

| File | Content |
|------|---------|
| `MODE_C_TUNING_REPORT.md` | Full Mode C sweep results on Saddle; chose K_LAP=0.5, K_EPS=0.25 |

---

## Analysis Workflow

```
# 1. GPU: generate and cache alpha profiles (run once per model)
python sdf_analysis/save_raw_alpha_profiles.py \
    -s <source> -m <model> \
    --n_gaussians 500 --n_points 1000 \
    --side_override all_cameras \
    --surface_type Paraboloid \
    --out_dir analysis_output/raw_alpha_profiles_s500_p1000_all_cameras

# 2. CPU: compare methods on cached profiles
python sdf_analysis/analyze_max_alpha.py
python sdf_analysis/analyze_max_laplacian.py
python sdf_analysis/analyze_mode_c_inflections.py \
    -s <source> -m <model> --surface_type Paraboloid

# 3. GPU: debug individual Gaussians
python sdf_analysis/debug_sdf_methods_single.py \
    -s <source> -m <model> \
    --gauss_idx 0 1 5 10 \
    --surface_type Paraboloid --side_override above \
    --out_dir analysis_output/phase1_debug

# 4. GPU: hyperparameter sweep (Mode C)
python sdf_analysis/sweep_mode_c.py \
    -s <source> -m <model> \
    --surface_type Saddle --tau 0.5 --side_override all_cameras \
    --out_dir /tmp/sweep_C_saddle

# 5. GPU: compute SDF for all Gaussians (main pipeline)
python calculate_sdf.py \
    -s <source> -m <model> \
    --search_mode alpha          # or derivative / laplacian
    --side_override above        # for polynomial
    # --mesh_path <path.off>     # for TOSCA
```

---

## Key Output Files

| Path | Format | Contents |
|------|--------|---------|
| `<model>/point_cloud/iteration_N/centers_sdf.ply` | PLY: x,y,z,sdf | Per-Gaussian SDF written by `calculate_sdf.py` |
| `analysis_output/raw_alpha_profiles_s500_p1000_all_cameras/raw_alpha.npz` | NPZ | alpha_profiles(500,1000), t_world(500,1000), gt_t(500) |
| `analysis_output/mode_c_inflection_report/` | CSV + JSON + TXT | Per-Gaussian inflection stats + summary |
| `analysis_output/method_comparison_max_alpha.png` | PNG | Method error histogram / scatter |

---

## Non-Obvious Design Notes

- **SDF sign convention**: `sdf < 0` means the Gaussian center is **inside** the surface (negative = inside). `sdf = 0.5 - alpha_integrated` → centers inside the Gaussian cloud have alpha → 1, so `sdf → 0.5 - 1 = -0.5`.
- **Floaters**: Gaussians with no zero-crossing within the search bracket are set to `inf` — they are "outside" with no surface contact.
- **Side filtering**: Polynomial surfaces need camera-side filtering (above/below) to avoid using cameras on the opposite side of the surface. TOSCA uses `--mesh_path` for surface-aware view selection. `--use_all_cameras` bypasses this.
- **Mode B uses `side_override=all_cameras`** because the derivative peak is visible from all views; Mode A uses `above` or `below` only.
- **K_LAP > 1.0 is not recommended** — floater rate collapses to >60% with no precision benefit (see MODE_C_TUNING_REPORT.md §3.1).

# Mode C (Laplacian) Hyperparameter Sweep — Report

## 1. Setup

- **Scene:** `TrainData/Polynomial/SyntheticColmapData_04/02/blue_texture/Saddle/level_03` (analytic Saddle GT)
- **Gaussians:** 58,421
- **Cameras:** 700 (`--side_override all_cameras`)
- **τ:** 0.5
- **Binary-search steps:** 12
- **Mode:** C (Laplacian / second-derivative inflection)
- **Fork heuristic:** `max_grad` (alt selected when |∂α/∂t| at the alt root is larger than at the main root, i.e. the inflection that sits on a steeper alpha transition)

### Grid

| param | values |
|---|---|
| `K_LAP`     | 0.5, 1.0, 1.5, 2.0, 3.0 |
| `K_EPS_LAP` | 0.1, 0.25, 0.5 |

`K_LAP` controls the symmetric per-Gaussian search bracket along the normal `[c − K_LAP·σ_n, c + K_LAP·σ_n]`; `K_EPS_LAP` is the ε offset around centre used to evaluate the second derivative numerically (`(α(c−ε) − 2α(c) + α(c+ε))/ε²`-style sign test). The two together govern (a) how many Gaussians get a valid sign-change bracket vs. floater, and (b) the precision of the inflection-point root.

GT signed distance: `sdf_gt = −(proj − centre) · normal`, where `proj = project_gaussians_to_surface(centre, "Saddle")`.

`score = pct_floater + 50·median|err|` (lower is better — penalises both coverage loss and root-finding bias).

## 2. Results (sorted by score)

| rank | K_LAP | K_EPS | floater % | median|err| | mean|err| | p90|err| | RMSE | sign-correct % | score |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.5 | 0.25 | **13.5** | 0.00215 | 0.00480 | 0.01305 | 0.00824 | 57.4 | **0.243** |
| 2 | 0.5 | 0.50 | **9.0**  | 0.00316 | 0.00590 | 0.01712 | 0.00941 | 57.4 | 0.248 |
| 3 | 0.5 | 0.10 | 27.7     | **0.00185** | 0.00411 | 0.01055 | 0.00685 | 60.8 | 0.370 |
| 4 | 1.0 | 0.50 | 34.3     | 0.00271 | 0.00412 | 0.00883 | 0.00678 | 52.5 | 0.479 |
| 5 | 1.0 | 0.25 | 57.3     | 0.00260 | 0.00453 | 0.01054 | 0.00754 | 51.4 | 0.703 |
| 6 | 1.5 | 0.50 | 60.4     | 0.00370 | 0.00847 | 0.02528 | 0.01444 | 44.6 | 0.788 |
| 7 | 1.0 | 0.10 | 69.5     | 0.00313 | 0.00511 | 0.01189 | 0.00855 | 47.3 | 0.852 |
| 8 | 1.5 | 0.25 | 75.4     | 0.00385 | 0.00785 | 0.02312 | 0.01324 | 49.6 | 0.947 |
| 9 | 2.0 | 0.50 | 85.8     | 0.00317 | 0.00712 | 0.01785 | 0.01382 | 49.1 | 1.017 |
| 10 | 1.5 | 0.10 | 85.2     | 0.00404 | 0.00792 | 0.02270 | 0.01361 | 48.6 | 1.054 |
| 11 | 2.0 | 0.25 | 93.1     | 0.00347 | 0.00499 | 0.00930 | 0.00864 | 51.4 | 1.104 |
| 12 | 2.0 | 0.10 | 96.0     | 0.00379 | 0.00478 | 0.00881 | 0.00737 | 49.2 | 1.150 |
| 13–15 | 3.0 | * | ≥97 | (not better than 12) | | | | | ≥1.18 |

(Full JSON: `/tmp/sweep_C_saddle/sweep_results.json`. Per-config NPZ arrays in same dir.)

## 3. Findings

### 3.1 K_LAP dominates

Floater rate is overwhelmingly driven by `K_LAP`. The Laplacian sign change `(E_lo<0)&(E_mid>0)` ∧ `(E_mid>0)&(E_hi<0)` requires α to first rise then fall across the bracket; for narrow Gaussians this only holds when the bracket is **comparable to** the per-Gaussian normal extent, not several σ wide. As `K_LAP` grows from 0.5 → 2.0 the bracket stretches into regions where α has already saturated to ~0 on both sides, killing the inner inflection signature and pushing >90% of points to floater.

- K_LAP = 0.5 → 9–28% floater
- K_LAP = 1.0 → 34–70% floater
- K_LAP ≥ 1.5 → 60–96% floater

### 3.2 K_EPS_LAP trades coverage vs. precision

At fixed `K_LAP=0.5`:

- `K_EPS=0.10` → tightest finite-difference stencil → **best median error (1.85e-3)** but stricter sign test → **27.7% floater**
- `K_EPS=0.25` → balanced → 13.5% floater, 2.15e-3 median
- `K_EPS=0.50` → loosest stencil → **lowest floater (9.0%)** but blurs root → 3.16e-3 median

This is a textbook bias/coverage trade-off in numerical second-derivatives.

### 3.3 Sign correctness saturates at ~57%

All `K_LAP=0.5` configs cluster at sign_correct ≈ 57–61%. Because the Saddle GT |sdf| is tiny near the surface (median 1.7e-3, mean 3.8e-3), Mode-C output errors of 1.8–3.2e-3 are *of the same order* as |GT|, so even a correct inflection localisation flips the sign roughly half the time near the zero level set. This is **not** a Mode-C defect — it is a measurement-resolution ceiling for this scene. A more discriminating sign metric (e.g. only score sign on |GT| > 5·median|err|) would be needed to draw stronger conclusions; it is out of scope for this sweep.

### 3.4 max_grad heuristic is well-behaved

With `max_grad`, when both inner and outer brackets fire the alt root is preferred when its alpha-gradient magnitude is larger — this consistently pushes toward the steeper (sharper) inflection, which is the more reliable surface localiser. Combined with `K_LAP=0.5`, `forked` ≈ 32k/58k and the alt is chosen ~60% of the time — sensible behaviour.

## 4. Chosen hyperparameters

> **K_LAP = 0.5, K_EPS_LAP = 0.25, fork_heuristic = `max_grad`**

Rationale:
- **Lowest score (0.243)** — best joint coverage + precision.
- Floater rate (13.5%) is acceptable and is a 4× improvement over the previous unintentional default we saw at the top of session (K_LAP=1.0 K_EPS=0.25 → 57.3% floater).
- Median error 2.15e-3 sits right next to the GT precision floor (median |GT| = 1.7e-3), so further root refinement would have no measurable payoff.
- No code change required: these *are* already the values defined in `calculate_centers_sdf.py`:
  ```python
  K_LAP            = float(os.environ.get("RADEGS_K_LAP",     "0.5"))
  K_EPS_LAP        = float(os.environ.get("RADEGS_K_EPS_LAP", "0.25"))
  ```

### Production-tuning options (env-var overrides remain available)

| use case | override |
|---|---|
| **Maximum coverage** (tolerate +1ms mean error) | `RADEGS_K_EPS_LAP=0.5` (floater 9.0%) |
| **Maximum precision** (tolerate ~2× floater) | `RADEGS_K_EPS_LAP=0.1` (med err 1.85e-3) |
| **Default**            | `RADEGS_K_LAP=0.5 RADEGS_K_EPS_LAP=0.25` |

`K_LAP > 1.0` is **not recommended** — coverage collapses with no error benefit.

## 5. Outputs

- Full sweep JSON: `/tmp/sweep_C_saddle/sweep_results.json`
- Per-config arrays: `/tmp/sweep_C_saddle/sdf_KLAP*_KEPS*_max_grad.npz` (each holds `sdf`, `sdf_gt`, `centers`, `normals`)
- Sweep harness: [sweep_mode_c.py](sweep_mode_c.py)

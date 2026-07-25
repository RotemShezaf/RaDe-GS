# Plan: SDF Improvements — Laplacian Mode + Furthest-Crossing Interval Selection

## TL;DR
Two improvements to the per-Gaussian SDF binary search in [calculate_centers_sdf.py](calculate_centers_sdf.py):

1. **Laplacian (Mode C)** — alongside the existing zero-of-derivative search (Mode B), add a zero-of-Laplacian search using a 3-point stencil on α to detect inflection points.
2. **Replace the "sharpest interval" tie-break** in both Mode A (α=τ crossing) and the new Mode B/C (zero-of-derivative / zero-of-Laplacian). When multiple candidate sub-intervals are valid, run the binary search on **both** in parallel and choose the converged crossing **furthest from the Gaussian center** along the normal.

Validation, parameter sweeps, and a single-Gaussian comparison harness are added as separate scripts.

---

## Phases

### Phase 1 — Single-Gaussian Debug/Compare Harness *(unblocks all later validation)*
1.1 Create `debug_sdf_methods_single.py` — for ONE selected Gaussian (by index), profile α(t) along its normal at high resolution, compute candidate "surface points" by:
  - Mode A (α=τ),
  - Mode B (dα/dt=0),
  - Mode C (d²α/dt²=0, both inflections),
  - GT (mesh raycast or analytic polynomial).
  Plot α, dα/dt (FD), d²α/dt² (3-point stencil) along the normal; mark all candidate points; report signed errors vs GT.
1.2 GPU-accelerated. CLI: `--model_path --iteration --gauss_idx [...] --surface_type/--mesh_path --eps_alpha --eps_deriv`.
1.3 Saves PNG plots and a JSON with per-method errors.

### Phase 2 — Laplacian Validation Study *(parallel with Phase 3)*
2.1 Create `validate_laplacian_sdf.py` — for ALL Gaussians (or a large sample), GPU-batched:
  - For each Gaussian, finely sample α(t) along the normal at center ± k·max_scale.
  - Locate true peak (Mode B target) and true inflection points (Mode C target) numerically.
  - Compare distance-to-GT-surface for the peak vs each inflection vs (inflection_avg).
  - Report: per-method signed-error histogram, RMSE/MAE, sign-accuracy, % of Gaussians where inflection beats peak.
2.2 Run on a reference scene (HyperbolicParaboloid + a TOSCA cat scene).
2.3 Output: PNG plots + `laplacian_validation.json` + concise stdout summary table.

### Phase 3 — Refactor: Replace Tie-Break with "Furthest-Crossing" *(parallel with Phase 2)*
3.1 Extract the inner three-interval routine into a reusable vectorized helper `_pick_subinterval_furthest(...)` that:
  - Takes the 3 candidate sub-intervals (T0, T1, T2) with their "sign-change" predicates.
  - Where exactly one is valid → pick it (unchanged).
  - Where multiple are valid (T0 & T2 typically) → continue binary search on both candidates **in parallel** for the remaining `n_binary_steps - step` iterations using the same machinery, then pick the converged point with **larger** `((p − center)·n).abs()` (furthest along the normal axis from center, equivalent to Euclidean since search is on the normal line).
3.2 Apply uniformly to:
  - Mode A (α=τ crossing) — current code at lines ~424–470.
  - Mode B (dα/dt=0) — current code at lines ~346–405.
  - Mode C (d²α/dt²=0) — new.
3.3 Remove the `sharp_T0 / sharp_T2` magnitude heuristic at lines ~363–370 and ~438–447 entirely.

### Phase 4 — Implement Laplacian Mode (Mode C)
4.1 Add CLI arg `--search_mode {alpha, derivative, laplacian}` to [calculate_sdf.py](calculate_sdf.py) (default = current behavior). Plumb through to `calculate_centers_sdf()`.
4.2 The Laplacian flag must work both with `--side_override all_cameras` AND with `--side_override above/below/None`. (Per your direction: previously derivative-mode was tied to `all_cameras`; now `--search_mode` is independent of `side_override`.)
4.3 Implement Mode C:
  - Initial bracket: `center ± K_LAP × max_scale × normal` (initial constants K_LAP and K_EPS_LAP TBD by Phase 5).
  - At each binary-search step, evaluate α at three points around the candidate `q`: α(q − ε·n), α(q), α(q + ε·n). Laplacian sign ≈ `sign( α(q−ε·n) − 2·α(q) + α(q+ε·n) )` (negative at peak, positive outside; sign change at inflection).
  - Use the new `_pick_subinterval_furthest` helper.
  - Bell has TWO inflections → bracket selection must keep one side: pick the **near-side inflection** (the one between center and probe-positive). Document choice; revisit after Phase 2 results.
4.4 Floater detection: bracket invalid if no Laplacian sign change.

### Phase 5 — Optimal Bracket/Step Size for Laplacian
5.1 Create `sweep_laplacian_intervals.py` — GPU sweep of `(K_LAP, K_EPS_LAP)` over a 2D grid (e.g. K_LAP ∈ {0.25, 0.5, 0.75, 1.0, 1.5}, K_EPS_LAP ∈ {0.1, 0.25, 0.5, 0.75, 1.0}).
5.2 Metric: % valid brackets + RMSE vs GT on the validation scene.
5.3 Output: heatmap PNG + JSON; pick optimum, update constants `K_LAP`, `K_EPS_LAP` in `calculate_centers_sdf.py`.

### Phase 6 — End-to-End Comparison
6.1 Run [calculate_sdf.py](calculate_sdf.py) with `--search_mode {alpha, derivative, laplacian}` × `{side_override above, all_cameras}` on:
  - Polynomial scene (HyperbolicParaboloid).
  - One TOSCA cat scene.
6.2 Run [test_sdf_accuracy.py](test_sdf_accuracy.py) on each output; collect metrics.
6.3 Re-run `debug_sdf_methods_single.py` on a few representative Gaussians to confirm; cross-check with a TOSCA shape.

---

## Relevant Files

- [calculate_centers_sdf.py](calculate_centers_sdf.py) — core engine.
  - Insert helper `_pick_subinterval_furthest(...)` near top.
  - Refactor Mode A loop (~lines 424–470) and Mode B loop (~lines 346–405) to use helper; remove `sharp_T0/T2`.
  - Add Mode C branch parallel to Mode B (with `K_LAP`, `K_EPS_LAP` constants).
  - Decouple `search_mode` from `side_override` in the dispatch logic.
- [calculate_sdf.py](calculate_sdf.py) — add `--search_mode` CLI arg, pass through.
- New: `debug_sdf_methods_single.py` — Phase 1 harness.
- New: `validate_laplacian_sdf.py` — Phase 2 study.
- New: `sweep_laplacian_intervals.py` — Phase 5 sweep.
- [test_sdf_accuracy.py](test_sdf_accuracy.py) — reused as-is for Phase 6 metrics.
- [analyze_sdf_correlation.py](analyze_sdf_correlation.py) and [analyze_sdf_correlation_tosca.py](analyze_sdf_correlation_tosca.py) — reused as-is.

---

## Verification

1. **Unit-level (Phase 3):** Verify the "furthest-crossing" rule using **real α from a trained Gaussian model** (not a synthetic bell). On the polynomial scene:
   - Pick Gaussians whose normal-line α-profile (computed via the actual `evaluage_alpha` evaluator on GPU) has multiple α=τ crossings (or multiple dα/dt=0 crossings).
   - Run the refactored three-interval helper on those Gaussians.
   - Assert: (a) the helper picks the converged crossing with larger `|t|`; (b) that crossing is closer to the GT mesh surface (lower signed-distance magnitude via mesh raycast / analytic SDF) than the rejected near-side crossing. If (b) fails on a non-trivial fraction of Gaussians, the "furthest = better" hypothesis is wrong and the picker rule must be revisited before proceeding.
2. **Phase 1:** Visual inspection of `debug_sdf_methods_single.py` on 5 Gaussians from the polynomial scene — α/dα/d²α curves and candidate markers must be plausible.
3. **Phase 2:** `laplacian_validation.json` should report whether near-side inflection or peak is closer to GT (decision input for Mode C).
4. **Phase 5:** Heatmap shows a clear interior optimum (or an edge optimum, in which case extend the grid).
5. **Phase 6:** [test_sdf_accuracy.py](test_sdf_accuracy.py) JSON for `--search_mode laplacian` reports RMSE/MAE/sign-accuracy comparable to or better than baseline. No regression for `alpha`/`derivative` modes (refactor only changes the tie-break path).

---

## Decisions

- **"Furthest from Gaussian center" = Euclidean 3D distance**, equivalent to `|t|` since search is on the normal line.
- **Tie-break replacement is global** — applied to both Mode A and Mode B; the old "sharpest" heuristic is removed entirely.
- **Laplacian is added as a new mode**, not a replacement: CLI flag `--search_mode {alpha, derivative, laplacian}`.
- **`--search_mode` is decoupled from `--side_override`** — Laplacian must be testable with `side_override=above` AND with `all_cameras`.
- **Reports format**: PNG plots + JSON metrics + concise stdout summary (no markdown report files).
- **Single-Gaussian debug**: brand-new dedicated script `debug_sdf_methods_single.py`.

## Out of Scope
- Changing α evaluator (`evaluage_alpha` / `evaluage_alpha_surface_aware`).
- Changing normal extraction (`get_gaussian_normals`).
- Changing floater detection criteria beyond Mode C's bracket validity.
- Modifying [test_sdf_accuracy.py](test_sdf_accuracy.py) or correlation analyzers.

## Further Considerations (decide during execution)
1. **Which inflection to use in Mode C?** — Two candidates: (a) the inflection on the side where the camera sees first; (b) average of the two inflections (= peak, equivalent to Mode B). Recommend (a) as the canonical Mode C; revisit based on Phase 2 results.
2. **Parallel-search budget for "furthest-crossing":** Non-issue — the two-valid-intervals branch can fire **at most once per Gaussian**, at the initial three-way split. Reasoning: if T0 (below center) and T2 (above center) are both valid, then T1 (the interval straddling the center) cannot have a sign change of the same predicate, so the three-way-split condition is not met inside either child branch. After the first split each Gaussian is on a single sub-interval and standard binary search proceeds. Therefore: run both branches to full convergence with no extra budget concern.
3. **Initial K_LAP / K_EPS_LAP guess** before sweep: start at K_LAP=0.5, K_EPS_LAP=0.25 (smaller ε than Mode B because second-difference is noisier). Phase 5 will tune.

## Runtime Requirements (must follow)
- **Conda env:** All scripts run under `shape_splat` (`/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python`). Other envs are not supported for this workflow.
- **GPU:** Every script in this plan (`debug_sdf_methods_single.py`, `validate_laplacian_sdf.py`, `sweep_laplacian_intervals.py`, plus `calculate_sdf.py` runs) **must execute on GPU**. Tensors created in new scripts must use `device='cuda'`; verify with `torch.cuda.is_available()` at startup and abort if false. Never silently fall back to CPU.

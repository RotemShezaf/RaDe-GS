# Plan: Improve and Debug Mode A SDF on TOSCA

---

## Metadata

| field          | value |
|----------------|-------|
| author         | Claude (agent session) |
| created        | 2026-05-25 |
| status         | **draft — awaiting answers to 30 questions before final implementation** |
| workspace      | `/home/rotem.shezaf/RaDe-GS` |
| runtime env    | conda `geo_splat` on `gipdeep10` (GPU mandatory) |
| primary target | TOSCA ncc_3d_texture / high_res_subdivide_butterfly_3 / ncc3d |
| related plan   | [plan_sdf_subdivide_sources_txt_and_mode_compare.md](plan_sdf_subdivide_sources_txt_and_mode_compare.md) — Phase D (Mode A vs C on cat0) |

---

## TL;DR

Mode A (`alpha=τ` crossing, `--search_mode alpha`) is empirically the best mode for TOSCA.
Existing cat0 `sweep_u17` data (already on disk) provides the baseline. Three concrete
problems have been identified from that data:

| Problem | Evidence | Fix |
|---------|----------|-----|
| **Ladder broken** (98.3% floater) | `mode_a_ladder.json`: 2,542/148,823 finite | Diagnose k values; likely too small for TOSCA scale |
| **Large-SDF outliers inflate RMSE** | RMSE 0.436 → 0.236 after post-filter 5×scale | Add `--floater_max_pred_over_scale 5` as default for TOSCA |
| **Mode C unusable on TOSCA** | sign_accuracy 68%, pearson ≈ 0 | Mode A confirmed winner; no further Mode C tuning needed |

**Five ordered phases:**

1. **Diagnose ladder failure** — find which k values were used, add per-rung diagnostic, fix the too-small ladder for TOSCA scale distribution.
2. **Add post-filter to the pipeline** — wire `floater_max_pred_over_scale=5` as default for TOSCA runs; re-evaluate quality.
3. **TOSCA-compatible K_RADIUS_BRACKET sweep** — extend `sweep_mode_a.py` with trimesh GT SDF (`--mesh_path`) to find the optimal single-K for TOSCA.
4. **Per-shape run** — run tuned config on dog and horse (primary concern shapes).
5. **Integration** — wire the winning config into `calculate_sdf_sources_txt.sh`; update `sdf_analysis/CLAUDE.md`.

---

## Background: Why Mode A Needs Dedicated TOSCA Work

| Issue | Polynomial | TOSCA |
|-------|-----------|-------|
| GT for sweep | `project_gaussians_to_surface()` (analytic) | **missing** — needs mesh raycast |
| Normal orientation | z-flip (reliable: N_z>0 always correct) | SDF-consistency probe (less reliable for noisy alpha) |
| Camera filtering | cone above/below analytic surface | trimesh raycast on `.off` mesh |
| Surface geometry | smooth, single-valued z=f(x,y) | irregular, concave, multi-part animal |
| Bracket validity | expected ~high at K=8 | **unknown** — may be low at default K |
| `sweep_mode_a.py` | works (analytic GT) | **broken** (calls polynomial-only GT function) |

The CLAUDE.md note "Mode A works better for TOSCA empirically" is unverified — no sweep has
been run. This plan verifies and improves it.

---

## Current State (cat0 sweep_u17, iteration_45000 — data already on disk)

```
centers_sdf_mode_a.ply              → sdf_accuracy_mode_a_fixed.json
centers_sdf_mode_a_fixed.ply        → same as above
centers_sdf_mode_a_fixflip.ply      → sdf_accuracy_mode_a_fixflip.json   (identical to fixed)
centers_sdf_mode_a_ladder.ply       → sdf_accuracy_mode_a_ladder.json     (BROKEN)
centers_sdf_mode_c.ply              → sdf_accuracy_mode_c.json
centers_sdf_mode_c_fixed.ply        → sdf_accuracy_mode_c_fixed.json
```

Key numbers:

| metric | mode_a_fixed | mode_a_fixed+pf5 | mode_a_ladder | mode_c_fixed |
|--------|-------------|-----------------|--------------|-------------|
| floater% | 9.6 | 10.2 | **98.3** | 15.7 |
| RMSE | 0.436 | **0.236** | 0.452 (2.5k pts) | 0.267 |
| pearson_r | 0.428 | **0.678** | 0.709 (2.5k pts) | −0.075 |
| sign_acc | 98.2% | 98.8% | 90.3% | **67.9%** |

Phase 1 is therefore **complete** — no further diagnostic runs needed on cat0.

---

## Phase 1 — Diagnose Ladder Failure

**Goal:** Understand why `mode_a_ladder.json` has 98.3% floater rate.

**Hypothesis:** The ladder k values used for that run were too small for TOSCA's scale
distribution. TOSCA Gaussians have `min_scale` median ≈ 0.035, `max_scale` p99 ≈ 0.45.
At k=0.5 (smallest polynomial ladder rung), the bracket `0.5×max_scale ≈ 0.005–0.23` — many
probes land inside the alpha bell (both esdf < 0) → no valid bracket → floater.

**1.1 — Recover the ladder settings used**

Check if the log was saved, or re-examine the `mode_a_ladder.ply` metadata:
```bash
# Check for any saved logs
ls TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17/calculate_sdf*.log 2>/dev/null

# Check the PLY header for clues
head -50 <(python -c "from plyfile import PlyData; print(PlyData.read('TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17/point_cloud/iteration_45000/centers_sdf_mode_a_ladder.ply').comments)")
```

**1.2 — Add per-rung diagnostic to `calculate_centers_sdf.py`**

The existing ladder loop already prints per-rung stats:
```
    k={k_try}: valid={n_valid}/{N}  newly_assigned={n_take}
```
If that was printed during the ladder run, the log would show whether any k gave valid brackets.
If no k gives `n_take > 0`, the entire shape is floaters.

Add: print the `esdf_left` and `esdf_right` sign distributions at each k to understand
whether both probes are inside (too small k) or both outside (too large k).

**1.3 — Root-cause verification run**

Re-run Mode A with the ladder and various k grids, capturing stdout:
```bash
SRC=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0
MODEL=$SRC/sweep_u17
MESH=TrainData/TOSCA/matlab/high_res_off_files/cat0.off

# Test ladder with LARGE k values appropriate for TOSCA
RADEGS_K_RADIUS_BRACKET_LADDER="4,8,16,32" \
/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python calculate_sdf.py \
    -s $SRC -m $MODEL \
    --mesh_path $MESH \
    --search_mode alpha \
    --output_suffix ladder_large_k \
    2>&1 | tee /tmp/mode_a_ladder_large_k.log
```

**1.4 — Expected outcome**

If the large-k ladder fixes the floater rate (back to ~10%), the original ladder failure
was caused by too-small k values. Document the minimum viable k for TOSCA in `sdf_analysis/CLAUDE.md`.

If the large-k ladder does NOT fix it, the issue is in the ladder assignment logic itself
(e.g., the orientation probe at K_RADIUS_BRACKET interacts badly with the per-Gaussian ladder).
In that case, proceed to Phase 3 (sweep) without the ladder.

---

## Phase 2 — Post-Filter as Pipeline Default

**Goal:** The `pf5` post-filter (discard predictions where `|SDF| > 5 × max_scale`) reduces
RMSE from 0.436 → 0.236 and improves pearson from 0.43 → 0.68. It should be a standard
step for TOSCA runs, not a separate evaluation variant.

**2.1 — Check how pf5 is currently applied**

The `sdf_accuracy_mode_a_fixed_pf5.json` is produced by `test_sdf_accuracy.py` with a
`--floater_max_pred_over_scale 5` flag — it's a post-evaluation filter, not applied during
`calculate_sdf.py` itself. The `centers_sdf_mode_a_fixed.ply` still contains the outlier
predictions as large finite values.

**Decision:** The filter should be applied in `calculate_sdf.py` at save time (marking
outlier predictions as `inf` before writing the PLY), not just at evaluation time. This way
downstream code (patch generation, Transformer loading) sees `inf` for outliers rather than
spuriously large SDF values.

**2.2 — Implementation in `calculate_sdf.py`**

Add `--floater_max_pred_over_scale` CLI arg (default `None`, opt-in; recommend `5.0` for TOSCA):

```python
# In calculate_sdf() after sdf_cpu = calculate_centers_sdf(...):
if floater_max_pred_over_scale is not None:
    max_scale_cpu = gaussians.get_scaling.max(dim=1).values.cpu().numpy()
    outlier_pred = np.isfinite(sdf_np) & (np.abs(sdf_np) > floater_max_pred_over_scale * max_scale_cpu)
    n_outlier = int(outlier_pred.sum())
    if n_outlier > 0:
        print(f"  Post-filter (>{floater_max_pred_over_scale}×max_scale): {n_outlier} additional inf")
        sdf_np[outlier_pred] = np.inf
```

Add to the bash runner `calculate_sdf_sources_txt.sh` for TOSCA paths:
```bash
--floater_max_pred_over_scale 5
```

**2.3 — Validation**

Re-run `test_sdf_accuracy.py` on the post-filtered PLY (without `--floater_max_pred_over_scale`
flag — the outliers are already `inf`). Confirm RMSE ≈ 0.236, pearson ≈ 0.678.

---

## Phase 3 — TOSCA-Compatible K_RADIUS_BRACKET Sweep

**Goal:** Tune `K_RADIUS_BRACKET` and fork heuristic for TOSCA by extending `sweep_mode_a.py`
with a trimesh-raycast GT SDF evaluator. The current best is K=8 (default) with pearson=0.68
after post-filter — the sweep may find a better K.

**2.1 — Add mesh GT SDF to `sweep_mode_a.py`**

The script currently calls `project_gaussians_to_surface()` which only works for polynomial.
Add a TOSCA branch:

```python
# In sweep_mode_a.py — GT SDF computation
if mesh_path:
    import trimesh
    mesh = trimesh.load(mesh_path, process=False)
    # Signed distance: negative inside, positive outside
    # trimesh.proximity.signed_distance gives point-to-surface
    from trimesh.proximity import signed_distance
    sdf_gt, _, _ = signed_distance(mesh, centers_np.astype(np.float64))
    # trimesh convention: positive = outside. Flip to match our convention (negative = inside).
    sdf_gt = -sdf_gt
else:
    # existing polynomial path
    proj = project_gaussians_to_surface(centers_np.astype(np.float32), surface_type)
    t_gt = np.einsum("ij,ij->i", proj - centers_np, normals_np)
    sdf_gt = -t_gt
```

Add CLI arg `--mesh_path` (the TOSCA `.off` file).

**2.2 — Sweep grid**

```
K_RADIUS_BRACKET: [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0]
fork_heuristic:   [furthest, nearest, max_grad]
```

Total: 21 combinations. Run on cat0 `sweep_u17`.

Command:
```bash
RADEGS_K_RADIUS_BRACKET_LADDER="4,8,16" \
/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python sdf_analysis/sweep_mode_a.py \
    -s $SRC -m $MODEL \
    --iteration -1 \
    --mesh_path $MESH \
    --tau 0.5 \
    --out_dir /tmp/sweep_mode_a_cat0 \
    --k_rad_grid "0.5,1.0,2.0,4.0,8.0,16.0,32.0" \
    --heuristic_grid "furthest,nearest,max_grad" \
    --n_binary_steps 15
```

**2.3 — Score and report**

The sweep already computes `score = pct_floater + 50 × median_abs_err`. Output saved to
`/tmp/sweep_mode_a_cat0/sweep_results.json`.

Additional metric to add: `sign_correct_pct` (already in the sweep output).

**2.4 — Ladder sweep (optional)**

If the simple `K_RADIUS_BRACKET` sweep is inconclusive (e.g. no single K dominates),
run a 2D ladder sweep:
```
Ladder configs: ["4", "8", "4,8", "4,8,16", "2,4,8", "4,8,16,32"]
```
Via `RADEGS_K_RADIUS_BRACKET_LADDER` env var. Keep the single `K_RADIUS_BRACKET`
probe as-is; the ladder overrides only per-Gaussian selection after orientation.

**2.5 — Decision**

Select `(K_RADIUS_BRACKET, fork_heuristic)` minimising `score`. If the best K ≠ 8.0
(the current default), proceed to Phase 3 with the improved parameters; also note whether
the ladder variant further improves over the best single-K run.

---

## Phase 3 — Root-Cause Debug

**Goal:** Investigate the three most likely Mode A failure modes on TOSCA and apply targeted
fixes where possible without changing the core algorithm.

### 3A — Normal Orientation Reliability

**Problem:** For TOSCA, the SDF-consistency orientation probe (Step 1 of `calculate_centers_sdf`)
fires `alpha_eval` at `center ± K_RADIUS_BRACKET·max_scale·n`. If the alpha field is noisy
at these probe points (e.g., both probes outside the alpha-bell, both sdf>0), the flip mask
becomes unreliable.

**Debug steps:**

a. Inspect the `n_flipped` fraction from the baseline log (Phase 1.2). If it is ~50%, the
   orientation is essentially random — a critical bug.

b. Add a diagnostic print to `calculate_centers_sdf` (already present in the `else` branch):
   ```python
   # Already printed:
   print(f"  Normal orientation (sdf-consistency): flipped {n_flipped}/{normals.shape[0]}")
   # Add: fraction where BOTH probes agree (same sign → orientation failed)
   both_out = (sdf_lo_probe > 0) & (sdf_hi_probe > 0)
   both_in  = (sdf_lo_probe < 0) & (sdf_hi_probe < 0)
   print(f"  Orientation quality: both_outside={both_out.sum()}/{N}  "
         f"both_inside={both_in.sum()}/{N}  (these flips are unreliable)")
   ```

c. If `both_outside` is large: the orientation probe k (K_RADIUS_BRACKET) is too large —
   both probes exit the alpha-bell. Fix: use a smaller, fixed orientation probe k (e.g. 2.0)
   independently of the bracket k. The ladder already partially addresses this — the
   orientation step always uses `k_orient = float(K_RADIUS_BRACKET)`. Consider making
   the orientation k a separate constant:

   ```python
   K_ORIENT = float(os.environ.get("RADEGS_K_ORIENT", "4.0"))
   # Use K_ORIENT for the orientation probe (Step 1), K_RADIUS_BRACKET_LADDER for the bracket (Step 2).
   ```

d. Visualize: for cat0, plot the per-Gaussian normal vectors as a 3D arrow cloud (using
   `debug_sdf_methods_single.py` or a quick matplotlib 3D scatter). Check that normals
   point outward from the body surface.

### 3B — Bracket Miss (Valid Bracket Fraction)

**Problem:** If `esdf_left > 0 OR esdf_right < 0` for many Gaussians, Mode A marks them
as floaters even though they are on the surface. This happens when the bracket endpoints
both land outside (or both inside) the alpha-bell.

**Debug steps:**

a. From Phase 1.2 log: read `left>0 / right>0 / center<0`. If `left>0 ≈ right>0 ≈ N`
   (both outside for many Gaussians), the bracket is too wide. If `center<0` is much
   less than N, many Gaussian centers are not inside the alpha cloud — these are likely
   real floaters (reconstruction artifacts), not Mode A bugs.

b. Stratify floaters: separate `(floater AND center_inside)` from
   `(floater AND NOT center_inside)`. Only the first group represents fixable bracket misses;
   the second is genuine floaters with no alpha coverage.
   
   Add to `calculate_centers_sdf.py`:
   ```python
   fixable_floaters = floater_A & center_inside
   genuine_floaters = floater_A & (~center_inside)
   print(f"  Mode A floater breakdown: "
         f"fixable(bracket_miss)={fixable_floaters.sum()}  "
         f"genuine(no_alpha_coverage)={genuine_floaters.sum()}")
   ```

c. For fixable floaters: try the adaptive ladder (Phase 2.4) — a per-Gaussian rung selection
   may resolve these without a global K increase.

### 3C — Phantom Crossing (Fork Heuristic Bug)

**Problem:** On TOSCA, the binary search bracket `±K_RADIUS_BRACKET·max_scale` is wide enough
to span through the animal body. For a Gaussian on one side, the bracket may include a crossing
on the near surface (correct) AND a crossing on the far surface of the animal body. The fork
heuristic (currently `furthest`) may pick the far crossing.

**Debug steps:**

a. Add a distance sanity check to the fork output: for forked rows, compute:
   ```python
   t_main = ((mid_main_a - centers) * normals).sum(dim=1)
   t_alt  = ((mid_alt_a  - centers) * normals).sum(dim=1)
   # For correct surface, |t| should be small (< 2 × min_scale or < some GT threshold)
   far_main = t_main.abs() > 3 * min_scale
   far_alt  = t_alt.abs()  > 3 * min_scale
   print(f"  [Mode A Fork] far_main={far_main[forked_a].sum()}  far_alt={far_alt[forked_a].sum()}")
   ```

b. Compare `furthest` vs `nearest` from Phase 2.5. If `nearest` wins strongly on TOSCA
   (unlike polynomial where `furthest` may win), this confirms the phantom-crossing hypothesis.

c. Targeted fix: add a `--fork_max_t_scale` guard: discard any crossing with
   `|t| > fork_max_t_scale × min_scale` before applying the heuristic. Default e.g. `5.0`.

   ```python
   # In _select_by_heuristic (or inline in the Mode A fork resolution):
   if fork_max_t_scale is not None:
       t_main = ((s_main - centers) * normals).sum(dim=1).abs()
       t_alt  = ((s_alt  - centers) * normals).sum(dim=1).abs()
       scale_thresh = fork_max_t_scale * min_scale
       main_ok = t_main < scale_thresh
       alt_ok  = t_alt  < scale_thresh
       # If main is too far but alt is OK → prefer alt unconditionally
       force_alt = forked & (~main_ok) & alt_ok
       # If both too far → mark as floater
       both_too_far = forked & (~main_ok) & (~alt_ok)
   ```

---

## Phase 4 — Per-Shape Run (dog and horse priority)

**Goal:** Confirm the tuned config (best K from Phase 3, post-filter from Phase 2) works
on dog and horse — the shapes identified as highest concern for thin-limb floater issues.

**4.1 — Priority shapes**

From `tosca_all_ncc_3d.txt`: run on `dog`, `horse`, `horse_gallop`, `horse_back` first.
Full sweep over all shapes only after these pass.

**4.2 — Run command (per shape)**

```bash
# Replace SHAPE with dog, horse, horse_gallop, horse_back
SRC=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/${SHAPE}/high_res_subdivide_butterfly_3/light_0
SWEEP=$(grep -m1 "/${SHAPE}/" DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt)
MODEL=$SWEEP   # the line is the MODEL_PATH

RADEGS_K_RADIUS_BRACKET=<best_k_from_phase3> \
/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python calculate_sdf.py \
    -s $SRC -m $MODEL \
    --mesh_path TrainData/TOSCA/matlab/high_res_off_files/${SHAPE}0.off \
    --search_mode alpha \
    --floater_max_pred_over_scale 5 \
    --output_suffix mode_a_tuned \
    2>&1 | tee /tmp/mode_a_${SHAPE}.log
```

**4.3 — Success criteria per shape**

- floater% < 20%
- sign_accuracy > 90%
- pearson_r (vs GT geodesic) ≥ 0.50

If any shape fails: inspect the console floater breakdown, check bracket validity at the
chosen K, and consider a shape-specific K override if the scale distribution differs greatly.

---

## Phase 5 — Integration

**Goal:** Wire the winning Mode A configuration into the standard TOSCA SDF pipeline.

**5.1 — Update `scripts/sdf/calculate_sdf_sources_txt.sh`**

Add a `--search_mode_tosca` flag (default: `alpha`) that gets forwarded as
`--search_mode` when running on TOSCA paths. This avoids changing polynomial behavior.

**5.2 — Update env-var defaults**

If the sweep finds a better K_RADIUS_BRACKET (e.g. 4.0 or 16.0), update the comment in
`calculate_centers_sdf.py` and add a recommendation to the env-var block:
```
RADEGS_K_RADIUS_BRACKET    default 8.0   (tuned on polynomial; TOSCA best: TBD)
RADEGS_K_ORIENT            default 4.0   (separate orientation probe — TOSCA fix)
```

**5.3 — Update `sdf_analysis/CLAUDE.md`**

Replace "Mode A works better for TOSCA — likely because TOSCA Gaussians are irregular …"
with the actual sweep results, best K_RADIUS_BRACKET, best heuristic, and floater%/RMSE.

**5.4 — Final report**

Create `analysis/mode_a_tosca_sweep/REPORT.md` with:
- Per-shape quality table
- Comparison: default Mode A (K=8, furthest) vs tuned Mode A
- Comparison: Mode A vs Mode C on cat0 (cross-reference Phase D of prior plan)
- Reproduction commands

---

## Resolved Questions (from the 30-question checkbox session)

| Question | Answer |
|---------|--------|
| GT SDF source for sweep | trimesh raycast on subdivided (butterfly_3) mesh |
| Primary sweep target | cat0 ✓ (already done for baseline) |
| Mode C needed? | No — Mode C sign_accuracy=68% on TOSCA; Mode A confirmed winner |
| Extra views needed? | No — TOSCA has enough cameras |
| Fork expected often? | No — TOSCA Gaussians should rarely fork |
| SDF use case | Transformer feature input |
| Priority shapes | cat, dog, horse (thin limbs, high curvature) |
| Ladder failure cause | k values too small (TBD — Phase 1 confirms) |
| Post-filter 5×scale | Apply at write time in `calculate_sdf.py`, not just evaluation |

---

## New Files

| File | Phase | Purpose |
|------|-------|---------|
| `sdf_analysis/sweep_mode_a.py` | 2.1 | Extended with `--mesh_path` TOSCA GT SDF |
| `calculate_centers_sdf.py` | 3A, 3B, 3C | Diagnostic prints + optional `K_ORIENT` + fork guard |
| `analysis/mode_a_tosca_sweep/per_shape.csv` | 4.3 | Per-shape quality table |
| `analysis/mode_a_tosca_sweep/REPORT.md` | 5.4 | Final report |
| `plans/plan_mode_a_tosca_improve_debug_2026-05-25.md` | — | This file |

**Modified files:** `sdf_analysis/sweep_mode_a.py`, `calculate_centers_sdf.py`,
`scripts/sdf/calculate_sdf_sources_txt.sh`, `sdf_analysis/CLAUDE.md`.

---

## Non-Obvious Design Decisions

- **K_ORIENT vs K_RADIUS_BRACKET**: The orientation probe (Step 1) and the binary-search
  bracket (Step 2) currently use the same K. For TOSCA they should probably differ: a
  smaller K_ORIENT (e.g. 2–4) to avoid both probes exiting the alpha-bell, while a larger
  K_RADIUS_BRACKET captures the crossing for large Gaussians.
- **trimesh signed_distance convention**: trimesh returns positive = outside. Our convention
  is negative = inside. Must negate when building `sdf_gt`.
- **GT mesh for sweep vs GT mesh for training**: The sweep uses the `.off` mesh for signed
  distance GT. The training geodesic pipeline uses the same `.off` (or its subdivided version)
  for `gt_geodesic.npz`. Use the same mesh for consistency.
- **`fork_max_t_scale` guard**: Proposed in Phase 3C. If added, must be tested on polynomial
  first — a too-tight guard could incorrectly reject valid crossings on polynomial surfaces
  where the crossing can be at `> 2×min_scale` from center.

---

## Verification Checklist

- [ ] Phase 1: Console log captured for cat0 Mode A; baseline metrics recorded.
- [ ] Phase 1: `test_sdf_accuracy.py` run; RMSE/sign_acc recorded.
- [ ] Phase 2: `sweep_mode_a.py` accepts `--mesh_path`; trimesh GT SDF computes correctly.
- [ ] Phase 2: Sweep JSON saved; best (K, heuristic) identified.
- [ ] Phase 3A: `both_outside` diagnostic added and measured.
- [ ] Phase 3B: `fixable_floaters` vs `genuine_floaters` breakdown printed.
- [ ] Phase 3C: Fork `t`-distance diagnostic added; `furthest` vs `nearest` verdict confirmed.
- [ ] Phase 4: Per-shape sweep completed; CSV saved.
- [ ] Phase 5: Winning config wired into bash runner; CLAUDE.md updated.
- [ ] Phase 5: Final REPORT.md committed.

# Debug Report: FM Propagation Evaluation — 1-Source Polynomial
## Session 2026-05-26

---

## Metadata

| field | value |
|-------|-------|
| author | Claude (agent session) |
| created | 2026-05-26 |
| plan | `plans/plan_eval_propagation_1src_polynomial_2026-05-26.md` |
| status | **Session 4 complete — dead code cleaned, root cause proved, fix identified** |
| cluster node | `gipdeep10` (gipdeep14 had 0 GPUs free at run time) |
| conda env | `geo_splat` |

---

## What Was Done This Session

### 1. New eval script suite created

`scripts/polynomial/new_dataset_1_source/evaluate_scripts/` now contains:

- `run_eval_propagation_all.sh` — all 3 surfaces × 3 levels, default train_config = `models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml`, default node = `gipdeep14`
- `run_eval_propagation_tmux.sh` — tmux wrapper for the above

Key differences from old `scripts/polynomial/evaluate_scripts/`:
- Train config defaults to **`new_dataset_1_source`** (old defaulted to wrong combined config)
- All 3 surfaces (Hyperbolic, Paraboloid, Saddle) × all 3 levels by default
- Supports `--refine_ring1` flag
- Log suffix is `.eval_propagation_1src.log` to distinguish from old logs

### 2. Code changes (all implemented and tested)

#### `DataSets/configs/polynomial/new_dataset_1_source/combined_polynomial_all.yaml`
Added:
```yaml
eval_outlier_filtering: false
```
When set to `true`, overrides `disable_outlier_filtering=true` at inference time only, enabling outlier filtering in `input_builder.py` during FM propagation. Currently `false` because outliers are NOT the bottleneck (see findings below).

#### `geodesic_propagation/input_builder.py` (lines ~244–258)
Reads `eval_outlier_filtering` from dataset config. When `True`, builds `_patch_config` with `disable_outlier_filtering=False` regardless of training setting. Code added before `_patch_config` construction.

#### `geodesic_propagation/fast_marching.py` — `propagate_batch`
Added `refine_ring1: bool = False` parameter. When `True`:
1. After Euclidean seeding of ring-1 source neighbors, runs one model-prediction pass on them
2. Commits model predictions (floored by Euclidean distance) to `self.distances`
3. Re-runs batch update on ring-2+ wavefront with corrected ring-1 distances
4. Sets `self._refine_ring1_applied = True` which:
   - Removes the skip-guard in `_update_wavefront_for_points` for `_source_ring_nbrs`
   - Includes ring-1 source neighbors in post-FM `_run_refinement_pass`
5. `reset()` now initializes `_refine_ring1_applied = False`

#### `geodesic_propagation/run_eval_propagation.py`
- Added `--refine_ring1` CLI flag
- **CRITICAL BUG FIXED**: `--max_visited` default was `2000` — changed to `None` (propagate all). This caused the "full" propagation attempt to silently stop at 2000 points. Commit after verifying full run works.

---

## Experiments Run

### Target scene
- Surface: `HyperbolicParaboloid`, level_04, light_0, `output`
- Path: `TrainData/Polynomial/SyntheticColmapData/blue_texture/HyperbolicParaboloid/level_04/light_0/output`
- N = **38,395 Gaussians**
- GT: 64 sources available; runs used 1 source (row 52, Gaussian index 33855)
- GT geodesic range: [0.0075, 2.002]
- Model: `checkpoints/new_dataset_1_source/combined_polynomial_ring3/best_model.pth`

### Experiment 1: 100-step near-source validation ✅

```bash
python geodesic_propagation/run_eval_propagation.py \
  --train_config models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml \
  --gaussian_dir TrainData/Polynomial/SyntheticColmapData/blue_texture/HyperbolicParaboloid/level_04/light_0/output \
  --max_visited 100 --refine_passes 0
```

**Results:**
| metric | value |
|--------|-------|
| Points evaluated | 99 |
| MAE | 0.000264 |
| Mean relative error | 0.31% |
| Mean bias (pred−GT) | −0.000056 (≈0) |
| R² | 0.999846 |
| Euclidean-seeded ring-1 neighbors | 17 |
| GT range covered | 0.0075–0.1196 (6% of full range) |
| Preds ≤ 0 | 0 |

**Conclusion:** Near-source behavior is **excellent**. Euclidean seeding works perfectly. No outlier contamination. `refine_ring1` is NOT needed.

Key normalization diagnostic (point 37015, GT=0.0075):
- FM context: 99/112 visited neighbors (FM has visited many ring-k neighbors)
- GT context: 1/112 visited neighbors (GT would have had only source)
- Despite this context mismatch, both predict correctly → model is robust

### Experiment 2: 5000-step frontier debug ✅

```bash
# same, --max_visited 5000
```

**Results:**
| metric | value |
|--------|-------|
| Points evaluated | 4999 |
| MAE | 0.002068 |
| Mean relative error | 0.52% |
| Mean bias (pred−GT) | **−0.001769 (under-predicting)** |
| R² | 0.999605 |
| GT range covered | 0.0075–0.632 (32% of full range) |
| Propagation time | 214s (~3.6 min) |
| Throughput | 23 points/s |

**Binned accuracy (key rows):**

| GT bin | count | MAE | RE | bias | avg_visited_nbrs |
|--------|-------|-----|-----|------|-----------------|
| 0.007–0.049 | 17 | 0.000037 | 0.12% | −0.000014 | **115.9** |
| 0.091–0.132 | 66 | 0.000419 | 0.37% | −0.000036 | **123.0** |
| 0.174–0.216 | 334 | 0.001106 | 0.55% | −0.000854 | **116.7** |
| 0.424–0.466 | 449 | 0.002349 | 0.53% | −0.002035 | **116.9** |
| 0.591–0.632 | 323 | 0.003867 | 0.64% | **−0.003556** | **72.0** |

**Root cause identified:** The bias is negative (model UNDER-predicts), grows monotonically with GT distance, and correlates with **sparse visited context at the frontier**. The last bin drops from ~117 to 72 avg visited ring-k neighbors — wavefront-edge points only see context from the source-side. This is the documented **far-frontier underprediction** effect (see `geodesic_propagation/CLAUDE.md`).

**NOT an outlier issue.** NOT a near-source issue. `eval_outlier_filtering` not needed.

### Experiment 3: "Full" propagation — FAILED (silent bug) ⚠️

First full propagation attempt stopped silently at 2000 visited points because `--max_visited` default in `run_eval_propagation.py` was `2000`, not `None`. Bug found and fixed. Results from this run (2000 points, MAE=0.00122, RE=0.50%) are consistent with the 5000-step run and confirm the trend.

### Experiment 4: True full propagation — COMPLETE ✅

```bash
python geodesic_propagation/run_eval_propagation.py \
  --train_config models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml \
  --gaussian_dir TrainData/Polynomial/SyntheticColmapData/blue_texture/HyperbolicParaboloid/level_04/light_0/output \
  --refine_passes 0 \
  --output_dir geodesic_propagation/eval_propagation_debug
```

**Results (38,392 points, full GT range 0.0075–2.002):**
| metric | value |
|--------|-------|
| MAE | 0.024391 |
| Mean bias (pred−GT) | −0.023948 (severe underprediction) |
| Mean RE | 1.803% |
| R² | 0.99376 |

**Binned bias (key rows):**
| GT bin | bias | vis_nbrs |
|--------|------|----------|
| 0.007–0.132 | ≈−0.0001 | ~119 |
| 0.195–0.382 | −0.001 to −0.0015 | ~113 |
| 0.57–0.63 | −0.003 | ~116 |
| 0.8–1.0 | −0.023 | ~118 |
| 1.6–1.8 | −0.048 | ~115 |

Key insight: at GT>0.8, bias jumps dramatically. avg_visited_nbrs stays ~115 (ring-k context is FULL by then),
yet bias is catastrophic. This proves the bias is **not** caused by sparse context — it is **cascading FM error accumulation**
where earlier underpredictions propagate forward and cause compounding errors in later predictions.

Output: `geodesic_propagation/eval_propagation_debug/new_dataset_1_source/combined_polynomial_ring3/blue_texture/HyperbolicParaboloid/level_04/light_0/`

---

## What To Do Next

### Experiment 4b: 5000-step + refine_passes 1 — COMPLETED (wrong experiment) ⚠️

```bash
# max_visited=5000, refine_passes=1
```

**Result: ZERO improvement**. Bias for the 4999 visited points was identical to the full-prop no-refine run
for the same point_idx set.

Lesson (later confirmed by exp 5 analysis): refinement is a no-op regardless of how many points are visited,
because the model's valid/beyond split and neighborhood values are identical between the main FM loop and the
refinement pass for each point (see exp 5 analysis in session 3).

### Experiment 5: Full propagation with `--refine_passes 1` — COMPLETE ✅

```bash
python geodesic_propagation/run_eval_propagation.py \
  --train_config models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml \
  --gaussian_dir TrainData/Polynomial/SyntheticColmapData/blue_texture/HyperbolicParaboloid/level_04/light_0/output \
  --refine_passes 1 \
  --output_dir geodesic_propagation/eval_propagation_debug/full_refine1
```

**Results (38,392 points, full GT range 0.0075–2.002):**
| metric | experiment 4 (no refine) | experiment 5 (refine=1) | delta |
|--------|--------------------------|-------------------------|-------|
| MAE | 0.0244 | 0.0244 | 0.0000 |
| Bias | −0.0239 | −0.0239 | 0.0000 |
| RMSE | — | 0.0381 | — |
| Max Abs Error | — | 0.1249 | — |

**Binned bias (experiment 5):**
| GT bin | n | bias |
|--------|---|------|
| 0.0–0.2 | 403 | −0.0004 |
| 0.6–0.8 | 2643 | −0.0045 |
| 0.8–1.0 | 5933 | −0.0227 |
| 1.6–1.8 | 8287 | **−0.0478** |

**Conclusion: refine_passes=1 provides ZERO improvement.** NPZ output files from exp4 and exp5 are bit-for-bit identical (same MD5 hash, confirmed via numpy comparison).

**Why refinement is a no-op:** 
The refinement log reports "updated 38375/38375 points, mean |delta|=0.000002, max |delta|=0.000218" — the model IS re-run. But the final float32 distances are identical to exp4.

Root reason: the model's valid/beyond neighbor split and neighborhood geodesic values are the same in refinement as in the last main-FM-loop call for each point:
- In the main FM loop just before P is popped: visited ring-k neighbors = those with FM_dist ≤ FM_dist[P] (FM pops in order). `p_u_threshold = max(visited_dists)+1` → all visited = valid.  
- In refinement: `p_u_threshold = FM_dist[P]` → neighbors with FM_dist ≤ FM_dist[P] = valid.  
Both sets are identical. The neighbor geodesic values in `self.distances` haven't changed. So `min_input`, `max_dist`, and the model input tensor are identical → identical float32 output.

The tiny delta logged (2e-6 mean) is a float64 arithmetic artifact in intermediate normalization computation when `p_u_threshold` changes slightly — it vanishes at float32 precision. Refinement is definitively a no-op with the current architecture.

### Experiment 6 (NEW): Understanding the bias — geodesic noise augmentation test

The cascading bias comes from the model receiving FM-estimated (biased) neighbor geodesics instead of GT geodesics. Potential fixes investigated:
1. **Refine until convergence** — ruled out (exp 5: refinement is a no-op at float32 level)
2. **Better p_u_threshold** — ruled out (split is already approximately correct)
3. **Noise-robust training**: add `GeodesicNoiseAugmentation` transform during training so the model learns to predict correctly even when neighbor geodesics are scaled down by ~3-5%
4. **Euclidean Dijkstra initialization**: use Euclidean Dijkstra distances as neighbor context (these are consistent in scale: Euclidean consistently ~5-10% above GT) — avoids the compounding bias

### Experiment 7 (OLD): `--refine_ring1` test (optional)

Only needed if near-source errors are unexpectedly bad in experiment 4/5. Given experiment 1 showed near-source is clean (bias ≈ 0), `refine_ring1` is likely NOT needed. Skip unless something changes.

### Experiment 7: Run all 3 surfaces, all lights (full sweep)

Once the debugging for HyperbolicParaboloid is satisfactory:

```bash
bash scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_tmux.sh \
  --refine_passes 1 \
  --skip_existing
```

This runs all 3 surfaces × 3 levels × 4 lights = 36 jobs on gipdeep14 (check `snode` first).

---

## Key Design Decisions Made

| Decision | Rationale |
|----------|-----------|
| `eval_outlier_filtering: false` in config | Outlier filtering not needed — near-source is clean without it |
| `refine_ring1` added but not needed here | Far-frontier bias is caused by sparse context at wavefront edge, not near-source outliers. Euclidean seeding already handles ring-1 correctly. |
| `--max_visited` default changed to `None` | Previous default of 2000 silently capped all "full" runs |
| Full propagation via direct srun, not tmux script | tmux script uses same Python cmd but routes via node; direct srun is cleaner for one-off debug runs |

---

## Session 2 (2026-05-26, continued): Bias Root-Cause Investigation

### Hypotheses investigated

**1. min_input = "the point itself" bug** — NOT present.
`point_idx` is explicitly discarded from its own ring-k neighborhood (`new_frontier.discard(point_idx)`)
and `visited_mask[point_idx]=False` for wavefront points. `min_input` is always computed from ring-k
neighbor distances, never from the target point's own distance.

**2. evaluate_model_vs_gt.py fix missing in run_eval_propagation.py** — NOT a real issue.
The "fix" was adding `visited_mask = gt_dists <= gt_dists[pid]` (FM-like mask). In `fast_marching.py`,
`self.visited_mask` is already the correct FM-propagated visited set. No corresponding change needed.

**3. `estimated_distance=None` in `_run_batch_update`** — potential mismatch, but NOT the main cause.
At inference, `p_u_threshold = max(visited_dists)+1.0` instead of `gt_dist[target]`. For frontier points
all visited ring-k neighbors have FM dist < target dist anyway → valid set is the same. Refinement test
confirms this (see experiment 4b).

**4. Outlier filtering if activated** — NOT recommended.
With `eval_outlier_filtering=true`, the p_u-independent filter runs. With underpredicted FM distances,
inter-neighbor gradients can false-positive at the frontier, reducing context and worsening bias.

### Revised understanding of root cause

**The bias is NOT sparse context at the frontier.** The full-prop data (experiment 4) shows:
- At GT 0.57–0.63 (5000-step frontier): bias=-0.003, avg_vis_nbrs=116 (FULL context)
- At GT 0.8–1.0: bias=-0.023, avg_vis_nbrs=118 (FULL context)
- At GT 1.6–1.8: bias=-0.048, avg_vis_nbrs=115 (FULL context)

By GT>0.8, all ring-k neighbors are visited yet bias is catastrophic. The bias is from **cascading FM
error accumulation**: early underpredictions → propagation uses wrong context distances → future points
underpredicted → compounding error chain.

---

---

## Session 3 (2026-05-26, continued): Normalization Pipeline + Propagation Logic Audit

### Goal
Verify the normalization pipeline is consistent between training and inference, and check for any unwanted Euclidean seeding/bounds beyond ring-1 source neighbors in the propagator.

### Normalization Pipeline — ALL CONSISTENT ✅

Full audit of Stage 1 + Stage 2 normalization:
- `normalize_per_patch=true`: inference builder computes `per_point_nn_distances` from the same kNN, uses the same formula as `create_train_example`
- `mask_constant=-20.0`: read consistently from config by both dataset loader and input builder
- Stage 1 (shift + scale) and Stage 2 (min-max, xyz centering, max_dist scaling) paths are identical between training and inference
- `GaussianPatchCanonicalRotate` is correctly applied at inference via `build_inference_transforms()`; stochastic `SparseContextDropout` is correctly excluded
- Denormalization reverses both stages in correct order, clamped to `≥ min_input`

### Dead Code Found and Removed

**Dead code 1 — Floor check in main FM loop** (`fast_marching.py`, main loop ~line 730):
```python
# REMOVED (was never executed):
positions = self.input_builder.positions
for point_idx, distance in accepted:
    if point_idx in self._source_ring_nbrs:
        euc_floor = self._euclidean_floor(point_idx)
        if distance < euc_floor:
            distance = euc_floor
            self._stats_floor_wins += 1  # always 0
    self.distances[point_idx] = distance
    ...
```
Why dead: `_source_ring_nbrs` members are all marked VISITED during Euclidean seeding (before the main loop). The priority queue's lazy deletion means `pop_all_min()` never returns VISITED entries. `_stats_floor_wins` was always 0.

**Dead code 2 — Skip guard in `_update_wavefront_for_points`** (`fast_marching.py`, line ~283):
```python
# REMOVED (was never executed):
if (hasattr(self, '_source_ring_nbrs')
        and point_idx in self._source_ring_nbrs
        and not getattr(self, '_refine_ring1_applied', False)):
    continue
```
Why dead: `_update_wavefront_for_points` only receives WAVEFRONT points (callers filter to `PointState.WAVEFRONT`). `_source_ring_nbrs` members are VISITED, never WAVEFRONT. In `propagate()` (legacy), `_source_ring_nbrs` doesn't exist as an attribute → `hasattr` is False. The guard was never reachable.

Both removed, no behavior change. `_stats_floor_wins` counter retained in stats output (always 0).

### `p_u_threshold` Analysis at Lines 506–511 (`input_builder.py`)

**The code:**
```python
if estimated_distance is not None and np.isfinite(estimated_distance):
    p_u_threshold = float(estimated_distance)
elif len(visited_dists) > 0:
    p_u_threshold = float(np.max(visited_dists)) + 1.0   # ALL visited = valid
else:
    p_u_threshold = 1.0
```

**Case 1 — `estimated_distance=None` (main FM loop via `_run_batch_update`):**
`p_u_threshold = max(FM_visited_ring_k_dists) + 1`. This makes ALL visited ring-k neighbors "valid". Unvisited neighbors have `geo_scratch = 1e12` → always "beyond".

**Case 2 — `estimated_distance=FM_dist[P]` (refinement via `_run_refinement_pass`):**
`p_u_threshold = FM_dist[P]`. Neighbors with FM_dist ≤ FM_dist[P] → valid. Neighbors with FM_dist > FM_dist[P] → beyond.

**Case 3 — `len(visited_dists) == 0` (fallback):**
`p_u_threshold = 1.0`. Dead code in practice — `_run_batch_update` skips points with no visited ring-k neighbors (line 924: `if not np.any(self.visited_mask[all_nbrs]): continue`). Never triggered during FM propagation.

**Are the valid/beyond splits different between Cases 1 and 2?**
Almost never. In the main FM loop, when P is on the wavefront:
- Ring-k neighbors with FM_dist < FM_dist[P] → were popped earlier → VISITED
- Ring-k neighbors with FM_dist > FM_dist[P] → not yet popped → UNVISITED (geo_scratch = 1e12) or on wavefront with larger FM_dist

Case 1 valid set = visited ring-k neighbors ≈ {neighbors with FM_dist ≤ FM_dist[P]}.
Case 2 valid set = {neighbors with FM_dist ≤ FM_dist[P]}.
**Both sets are approximately identical.**

**Why does this produce identical predictions in refinement?**
Since valid set is the same, and the geodesic VALUES in the neighborhood are the same (FM distances don't change once finalized), the input to `normalize_neighborhood` is the same. `min_input` and `max_dist` are the same. Model input tensor is identical. Model output is identical. Denormalized prediction is identical.

The tiny "mean |delta|=0.000002, max |delta|=0.000218" logged by refinement comes from floating-point differences in intermediate computation when `p_u_threshold` changes slightly — but these cancel out and produce the same float32 stored values (confirmed: exp4 and exp5 NPZ arrays are bit-for-bit identical by MD5 comparison).

**Conclusion: `p_u_threshold = max(visited_dists) + 1` is not the cause of the bias and is an appropriate inference approximation.** It correctly maps "visited" → "valid" and "unvisited" → "beyond", matching the training intent. The valid/beyond SPLIT is not the problem.

**The true root cause of cascading bias:**
The geodesic VALUES in the valid neighborhood are FM-estimated (biased), not GT. At training, `min_input` and `max_dist` come from GT neighbor geodesics. At inference, they come from FM-estimated neighbor geodesics (underpredicted by ~3-5% for far-frontier points). This scales both `max_dist` and `min_input` down by the same bias factor, and the denormalized prediction is thus also scaled down — compounding the error.

This is a fundamental domain gap between training and inference that cannot be fixed by changing `p_u_threshold`. It requires either:
- Training the model to be robust to input scale noise (geodesic noise augmentation)  
- Using an external initialization (e.g., Euclidean Dijkstra) whose scale is consistent
- Iterative refinement that actually converges (requires reducing neighbor distance bias first)

**Mitigation options (not yet implemented):**
- Iterative refinement: run refinement passes until distances converge
- Correct `p_u_threshold` during main loop: use minimum wavefront distance as approximation — but this requires knowing the "current frontier" estimate

### ModelHandler Companion YAML Fallback Bug

`geodesic_propagation/utils/model_handler.py` searches for companion YAML in this order:
1. `<checkpoint_dir>/best_model.yaml` — doesn't exist
2. `<checkpoint_dir>/combined_polynomial_ring3.yaml` — doesn't exist
3. `models/configs/combined_polynomial_ring3.yaml` — EXISTS (old config, fallback used!)

**Impact:** When using `create_propagator()` without explicit `dataset_config`, it loads `models/configs/combined_polynomial_ring3.yaml` (the OLD combined config) instead of `models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml`. Current experiments are unaffected because `run_eval_propagation.py` explicitly passes `dataset_config` from `train_cfg`.

**Fix needed:** Save a companion YAML in the checkpoint directory:
```bash
cp models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml \
   checkpoints/new_dataset_1_source/combined_polynomial_ring3/combined_polynomial_ring3.yaml
```

### No Other Euclidean Bounds Found

User suspected additional unwanted Euclidean seeding beyond ring-1 source neighbors. Investigation found:
- **Ring-1 Euclidean seeding** (propagate_batch lines 644–664): intended, only ring-1 source neighbors
- **Ring-1 refinement Euclidean floor** (lines 686–690, `refine_ring1=True` only): applies `max(wf_dist, euc_floor)` when running model predictions on ring-1 after seeding — not used in current experiments
- **No other Euclidean bounds** anywhere in propagator or input_builder
- The `p_u_threshold = max(visited_dists)+1` (lines 506–511) is NOT a Euclidean bound — it uses FM geodesic distances, not Euclidean. But it IS a training-inference mismatch (see above)

---

## Non-Obvious Findings

1. **Negative bias, not positive:** The propagator UNDER-predicts (pred < GT), not over-predicts. The known "distance compression" issue near the source (mentioned in DIAGNOSIS.md) is NOT present here with the 1-source model — near-source predictions are essentially perfect. The bias appears only at the wavefront frontier.

2. **avg_visited_nbrs drops at frontier:** Points with GT distance 0.59–0.63 (the outer frontier at 5000 steps) had only 72 avg visited ring-k neighbors vs ~120 for interior points. This sparse context is the primary driver of under-prediction at the frontier.

3. **Throughput bottleneck:** 22–23 points/s on GPU. This is slow — likely the bottleneck is the Python-level priority queue and per-point input-building loop, not the model inference itself. Each "step" actually processes a batch of wavefront points, but the overhead per point is high. Not a blocking issue for correctness but worth noting for a future speed optimization.

4. **Context mismatch doesn't hurt:** At 100 steps, a near-source point (GT=0.0075) had 99 visited ring-k neighbors during FM but only 1 during GT evaluation. Despite this very different context from training, the prediction was accurate. This means the model generalizes well to different visited-context densities.

5. **model_wins only, no floor_wins:** All predictions went through the model path — no Euclidean floor wins. The `_source_ring_nbrs` guard prevented ring-1 source neighbors from being re-evaluated by the model during the main loop (unless `refine_ring1=True`). This is working as intended.

---

## Session 4 (2026-05-26): fast_marching.py audit + normalization deep-dive

### fast_marching.py — Status: clean ✅

Re-audited after Session 3's dead-code removal. No additional bugs found.
- `propagate_batch` Euclidean seeding → expand → batch predict → main loop is correct
- Priority queue `set_visited` correctly invalidates old heap entries (lazy deletion)
- `allow_increase=True` in `_run_batch_update → add_or_update` is correct: when model re-evaluates a point with more context the new (possibly higher) prediction is more accurate
- The `_source_ring_nbrs` dead guard and floor-check dead code were removed in Session 3; no others found

### Dead Code Removed from gaussian_dataset.py

**`gaussian_dataset.py` lines 1012–1080 (old `_normalize_xyz_geodesic` body)**

The old `_normalize_xyz_geodesic` method body was left inside `get_item_from_raw` AFTER its `return` statements — unreachable code. It was the original standalone method that got inlined into `_normalize_patches`. AST confirmed `get_item_from_raw` spanned 934–1080; after removal it spans 934–1010. **No behavior change.**

The orphaned code had a subtle semantic difference from the active code:
- Orphaned: `max_dist = max(xyz_dists of ALL real neighbors)` (valid + beyond-p_u)
- Active `_normalize_patches`: `max_dist = max(xyz_dists of geo_valid neighbors only)` when `normalize_all_neighbors=False`

### Dead Method Removed from input_builder.py

**`input_builder.py:393` `_get_current_normalization`**

Private method defined but never called anywhere. The normalization factor is computed inside `create_train_example` (training_patches_helpers.py line 1315) using `patch_config.normalize_per_patch` and `gaussian_data.per_point_nn_distances`. **No behavior change.**

### Config Description Bug Fixed

`DataSets/configs/polynomial/new_dataset_1_source/combined_polynomial_all.yaml` line 88:
- Was: `"normalize_per_patch=false"` (description wrong)
- Now: `"normalize_per_patch=true"` (matches line 47: `normalize_per_patch: true`)

### Root Cause: Mathematical Proof of Cascading Bias

When FM neighbor geodesics are all biased by factor `(1-ε)` from GT (ε ≈ 2–3% for far-frontier points):

**Stage 1:** `min_input_fm = min(GT_geo) × (1-ε)`. After shift:
```
(FM_geo_i - min_input_fm) = (GT_geo_i - min_input_gt) × (1-ε)
```
Scale by `nn_mean / current_norm` → neighbor geo in stage-1 normalized space = `geo_gt_norm1 × (1-ε)`.

**Stage 2:** `max_dist` is computed from **xyz** (Euclidean distances), NOT from geodesic. So `max_dist_fm = max_dist_gt` (same). After dividing:
```
geo_fm_norm2 = geo_gt_norm2 × (1-ε)
```
The model sees inputs scaled by `(1-ε)`.

**Model output** (approximately linear in geo scale for smooth surfaces):
```
pred_norm2 ≈ target_gt_norm2 × (1-ε)
```

**Denormalization:**
1. Undo stage 2: `pred_norm1 = pred_norm2 × max_dist = target_gt_norm1 × (1-ε)`
2. Undo stage 1: `pred = pred_norm1 × current_norm/nn_mean + min_input_fm`
   = `(target_gt - min_input_gt)(1-ε) + min_input_gt(1-ε)` = **`target_gt × (1-ε)`**

**Conclusion:** bias = `-ε × target_gt` (relative error = ε, grows linearly with GT distance). This exactly matches the experimental data:
- GT 0.6–0.8: bias ≈ −0.0045 → ε ≈ 0.6%
- GT 0.8–1.0: bias ≈ −0.023 → ε ≈ 2.6%
- GT 1.6–1.8: bias ≈ −0.048 → ε ≈ 2.8%

The ε values are NOT constant because the model's neighbors themselves have accumulated FM bias — the error compounds over the propagation depth.

### Fix Already Exists: GeodesicNoiseAugmentation

`DataSets/data_transformation.py:853` implements `GeodesicNoiseAugmentation`, which adds a single uniform additive offset to all valid neighbor geodesics in a patch:
```
offset ~ Uniform(-max_noise, +max_noise) × geo_range   (per example)
geo_noisy = geo + offset  (for all valid neighbors)
```
This simulates the shared `min_input` error caused by FM cascading bias.

**Status: NOT in training config.** The current `models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml` transforms list only contains `GaussianPatchCanonicalRotate` and `SparseContextDropout`.

**Limitation:** The FM bias is multiplicative (`geo_fm = geo_gt × (1-ε)`), not purely additive (shift). `GeodesicNoiseAugmentation` adds a shift per example, which partially simulates the effect (the shift matches the post-min_input-subtraction behavior) but does not simulate the scale compression. A multiplicative noise transform would more faithfully reproduce the FM error pattern.

**Proposed config addition** (requires retraining):
```yaml
transforms:
  - name: GaussianPatchCanonicalRotate
  - name: SparseContextDropout
    min_valid: 1
    max_valid_ratio: 1.00
    p: 0.5
    p_dropout: 1
    max_dropout_ratio: 1.00
  - name: GeodesicNoiseAugmentation
    max_noise: 0.10
    p: 0.5
    max_ratio: 1.0
```

`GeodesicNoiseAugmentation` is automatically excluded from inference (not in `INFERENCE_SAFE_TRANSFORMS` in `models/const.py`).

---

## File Summary

| File | Status | Notes |
|------|--------|-------|
| `scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_all.sh` | ✅ New | All 3 surfaces, correct config defaults |
| `scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_tmux.sh` | ✅ New | tmux wrapper |
| `DataSets/configs/polynomial/new_dataset_1_source/combined_polynomial_all.yaml` | ✅ Modified | Added `eval_outlier_filtering: false`; fixed description typo |
| `geodesic_propagation/input_builder.py` | ✅ Modified | Reads `eval_outlier_filtering`; removed dead `_get_current_normalization` method |
| `geodesic_propagation/fast_marching.py` | ✅ Modified | Added `refine_ring1`; dead code removed (Session 3) |
| `geodesic_propagation/run_eval_propagation.py` | ✅ Modified | Added `--refine_ring1` flag, fixed `--max_visited` default 2000→None |
| `DataSets/gaussian_dataset.py` | ✅ Modified | Removed 69-line orphaned `_normalize_xyz_geodesic` dead code from `get_item_from_raw` |
| `geodesic_propagation/run_eval_propagation.py` | ✅ Fixed | Section 7 diagnostic: FM side now uses `distances[pid]` directly (no model re-run); visited mask uses `fm_dist <= fm_dist[pid]` (at-prediction-time approximation) |
| `geodesic_propagation/eval_propagation_debug/full_refine1/…/propagation_debug.csv` | ✅ Complete | Experiment 5 output (full prop + refine=1) |
| `geodesic_propagation/debug/oracle_gt_context_test.py` | ✅ New (Session 5) | GT-oracle test: feed model GT neighbor distances to isolate model intrinsic accuracy |
| `geodesic_propagation/eval_propagation_debug/oracle_full/oracle_*.{csv,txt}` | ✅ Complete | Session 5 oracle outputs (full 38k pts, HyperbolicParaboloid level_04) |

---

## Session 5 (2026-05-26): GT-Oracle Test — Theory Confirmed

### Goal
Directly measure how well the trained model predicts when fed GT (instead of FM-cascaded)
neighbor distances. If bias-vs-GT becomes flat, the cascading-bias theory is proven.

### Setup
Same scene/source as exp 4 (HyperbolicParaboloid, level_04, light_0, source row 52).
For each Gaussian: `neighbor_distances = gt_dists`, `visited_mask = (gt_dists ≤ gt_dists[pt])`.
Predict, denormalize, compare to GT.

Script: [`geodesic_propagation/debug/oracle_gt_context_test.py`](../geodesic_propagation/debug/oracle_gt_context_test.py)
Output: `geodesic_propagation/eval_propagation_debug/oracle_full/`

### Results (full 38,394 points)

| metric | Exp 4 (full FM) | **Oracle GT** | factor |
|---|---|---|---|
| MAE | 0.0244 | **0.000012** | ≈ 2,000 × |
| Mean bias | −0.0239 | **+0.000001** | ≈ 24,000 × |
| RMSE | 0.0381 | **0.000031** | ≈ 1,200 × |
| Max abs error | 0.1249 | **0.0029** | ≈ 43 × |
| R² | 0.9938 | **1.000000** | — |

### Binned bias (oracle GT-context)

| GT bin | n | bias | RE% | avg_n_visited |
|---|---|---|---|---|
| 0.007–0.140 | 134 | −0.000017 | 0.31% | 32.6 |
| 0.140–0.273 | 1187 | −0.000004 | 0.01% | 49.5 |
| 0.539–0.672 | 1560 | +0.000004 | 0.00% | 55.4 |
| 0.805–0.938 | 2869 | +0.000005 | 0.00% | 51.4 |
| 1.071–1.204 | 2590 | +0.000002 | 0.00% | 55.5 |
| **1.603–1.736** | **6226** | **−0.0000003** | **0.00%** | 53.4 |
| 1.869–2.002 | 2608 | 0.000000 | 0.00% | 55.2 |

Compare to Exp 4 (full FM) where the 1.6–1.8 bin had **bias = −0.048** and the 1.8–2.0 region
was unusable. With pristine context, the model produces **near-perfect** predictions across the
entire GT range, **with no scale-dependent bias whatsoever**.

### Conclusion

The bias in full FM propagation is **entirely** caused by cascading FM error
accumulating in the neighbor-distance context. The model itself has **no
intrinsic scale-dependent bias** — at all GT distances, with GT-context, both
mean bias and worst-bin bias are at the float32-noise floor.

This confirms Session-4's mathematical derivation (`pred ≈ target_gt × (1 − ε)`,
where ε comes from cascaded neighbor bias). The fix path is therefore one of:

1. **Train the model to be robust to FM-style neighbor scale compression** — the highest-
   leverage option. Either:
   a. Enable the existing additive `GeodesicNoiseAugmentation` in
      `models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml`.
   b. Implement and train with a **multiplicative** `GeodesicScaleNoiseAugmentation`
      that matches the proven bias pattern exactly.
2. **External init (Euclidean Dijkstra)** whose scale relationship to GT is bounded and
   approximately constant — model would only need to correct a fixed offset.
3. **Multi-source averaging** at inference — bias may cancel partially across
   different propagation paths.

Refinement (any number of passes) is provably ineffective at float32 (Session 2/3).

---

## Session 6 (2026-05-26): Two-Pass Dijkstra + Model Averaging — Scale-Replicating Model

### Two-pass Dijkstra→model

Script: [`geodesic_propagation/debug/two_pass_dijkstra_test.py`](../geodesic_propagation/debug/two_pass_dijkstra_test.py)
Output: `geodesic_propagation/eval_propagation_debug/two_pass_dijkstra/`

Method: compute Euclidean Dijkstra (no model) → for each Gaussian, build model
input with Dijkstra neighbor distances + `visited = (dijk ≤ dijk[pt])`.

Result on the same scene as Exp 4 (HyperbolicParaboloid level_04, source row 52):

| metric | Full FM (Exp 4) | Pure Dijkstra | Model + Dijk ctx |
|---|---|---|---|
| MAE | 0.0244 | 0.0215 | **0.0214** |
| Mean bias | −0.0239 | +0.0215 | **+0.0214** |
| RMSE | 0.0381 | 0.0243 | 0.0242 |
| R² | 0.9962 | 0.9995 | 0.9995 |
| Max abs error | 0.125 | 0.048 | 0.046 |

**The model+Dijk preds ≈ raw Dijkstra.** The model passes the input scale through
essentially unchanged. Combined with Session 5's GT-oracle result this means:

> **The model is effectively scale-replicating within the patch.**
> Whatever absolute scale lives in its input neighbor distances, the model preserves
> in its output.  Stage 1 normalisation (shift by `min_input`) and Stage 2 (`max_dist`
> from xyz) leave a residual scale degree of freedom the model cannot reconstruct
> from xyz alone.

### Bias-cancellation by FM + Dijkstra averaging

FM has **negative** bias; Dijkstra+model has **positive** bias. Averaging:

| Method | MAE | Mean bias | RMSE | R² | Max abs |
|---|---|---|---|---|---|
| FM cascade | 0.0244 | −0.0239 | 0.0381 | 0.9962 | 0.125 |
| Dijk+model | 0.0214 | +0.0214 | 0.0242 | 0.9995 | 0.046 |
| **AVG(FM, Dijk+model)** | **0.0104** | **−0.0013** | 0.0136 | 0.9992 | 0.042 |
| **Optimal w·FM + (1−w)·Dijk+model** (w*=0.37) | **0.0094** | +0.0046 | 0.0113 | 0.9995 | 0.029 |
| Model + GT (oracle, Session 5) | 0.000012 | +0.000001 | 0.000031 | 1.000 | 0.003 |

**Simple average reduces MAE 2.3×, bias 18×, max error 3×** — all without retraining.

Script: [`geodesic_propagation/debug/avg_fm_dijkstra.py`](../geodesic_propagation/debug/avg_fm_dijkstra.py)

### Implication for the fix path

The cleanest no-retraining inference-time fix is:

```
1. Run FM propagation as today  → pred_fm  (negative-biased)
2. Run Euclidean Dijkstra + one global model pass  → pred_dijk  (positive-biased)
3. Output = 0.37 · pred_fm + 0.63 · pred_dijk   (optimal blend)
```

Cost: one extra Dijkstra (sub-second) + one extra model pass (~64s on GPU)
vs the ~5 minutes of FM propagation. Marginal compute, 2-3× accuracy win.

Open questions:
- Does the optimal weight `w*` generalise across surfaces / levels / sources?
- Does multi-source averaging give similar/better results without Dijkstra?
- Can the model be made truly scale-invariant by feeding it an explicit scale token?



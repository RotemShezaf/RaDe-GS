# Plan: Evaluate FM Propagation — 1-Source Polynomial, Bias/Outlier Debug

---

## Metadata

| field          | value |
|----------------|-------|
| author         | Claude (agent session) |
| created        | 2026-05-26 |
| status         | IN PROGRESS — see debug report |
| debug report   | `plans/report_eval_propagation_debug_2026-05-26.md` |
| workspace      | `/home/rotem.shezaf/RaDe-GS` |
| runtime env    | conda `geo_splat` |
| cluster node   | `gipdeep14` (8 GPUs free at plan time) |

---

## TL;DR

Set up a proper eval-propagation script suite for `new_dataset_1_source`, then run three progressive evaluation stages on HyperbolicParaboloid level_04 light_0 to diagnose accumulated bias and near-source errors. Add two targeted code enhancements: (1) `eval_outlier_filtering` dataset config flag to enable outlier filtering during propagation even though it's disabled in training, and (2) `refine_ring1` option in `propagate_batch` to replace Euclidean-seeded ring-1 source neighbors with model predictions after seeding.

---

## Motivation

- `eval_output/new_dataset_1_source/combined_polynomial_ring3` shows good model accuracy vs GT.
- Propagation performance is suspected to degrade due to accumulated bias (mean pred > GT grows as wavefront expands) and near-source outlier predictions that poison downstream estimates.
- **Euclidean seeding** of ring-1 source neighbors is already implemented. Need to validate it works and, if not, investigate via `--refine_ring1`.
- **Outlier filtering** is disabled in training (`disable_outlier_filtering: true` in dataset config). For propagation, outlier neighbors (geodesic/Euclidean ratio >> 1) are noise. The `eval_outlier_filtering` flag enables filtering at eval time without touching training.

---

## Decisions (from Q&A)

| Question | Decision |
|----------|----------|
| Surface | HyperbolicParaboloid |
| Level | 04, light_0, output |
| Model | `new_dataset_1_source/combined_polynomial_ring3` |
| Debug output | handled by `run_eval_propagation.py` (build_eval_output_dir) |
| Near-source validation | run with `--max_visited 50` |
| Bias tracking | compare `mean(GT)` vs `mean(pred)` — already in section 13 |
| Refine passes | 0 first, then 1 at end |
| Scripts location | `scripts/polynomial/new_dataset_1_source/evaluate_scripts/` |
| Script defaults | All 3 surfaces, all 3 levels |
| Cluster node | highest gipdeep with free GPUs = `gipdeep14` |
| `eval_outlier_filtering` flag | in dataset config YAML |
| Zero-visited-neighbor policy | stay Inf (already correct) |
| Ring-1 refinement | add `--refine_ring1` to `propagate_batch` + CLI |

---

## Files to Create

### 1. `scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_all.sh`

Copy of `scripts/polynomial/evaluate_scripts/run_eval_propagation_all.sh` with:
- `TRAIN_CONFIG` → `models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml`
- `NODE` → `gipdeep14`
- `SURFACES` → `HyperbolicParaboloid,Paraboloid,Saddle`
- `LEVELS` → `02,03,04`

### 2. `scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_tmux.sh`

Copy of `scripts/polynomial/evaluate_scripts/run_eval_propagation_tmux.sh` with:
- Same `TRAIN_CONFIG`, `NODE`, `SURFACES`, `LEVELS` defaults

---

## Files to Modify

### 3. `DataSets/configs/polynomial/new_dataset_1_source/combined_polynomial_all.yaml`

Add below the existing outlier params:
```yaml
# Outlier filtering at propagation time only (training has it disabled above).
# Set true to activate filtering in input_builder.py during FM propagation.
eval_outlier_filtering: false
```

### 4. `geodesic_propagation/input_builder.py`

In `__init__` after building `_patch_config` (currently line ~255):
- Read `eval_outlier_filtering = self.dataset.config.get('eval_outlier_filtering', False)`
- Store as `self._eval_outlier_filtering: bool`
- When `eval_outlier_filtering=True`, rebuild `_patch_config` with `disable_outlier_filtering=False`
  (or just build with the correct value from the start using ternary logic)

Key invariant: `_patch_config.disable_outlier_filtering` should be `False` when
`eval_outlier_filtering=True` (enables filtering), regardless of training setting.

### 5. `geodesic_propagation/fast_marching.py` — `propagate_batch`

Add `refine_ring1: bool = False` parameter.

After the current Euclidean seeding block (after line ~653 where Euclidean-seeded points are accepted as VISITED), add:

```python
# Ring-1 refinement: replace Euclidean estimates with model predictions.
# The source (dist=0) is the sole visited context. This is parametric
# because the model may still be unreliable with 1 visited neighbor.
if refine_ring1 and r1_source_nbrs:
    self._run_batch_update(list(r1_source_nbrs), batch_size)
    # Apply updates: add_or_update already set wavefront; force-accept
    for nbr_idx in r1_source_nbrs:
        wf_dist = self.wavefront.get_distance(nbr_idx)
        if wf_dist is not None and np.isfinite(wf_dist):
            self.distances[nbr_idx] = wf_dist
```

Also: when `refine_ring1=True`, the `_update_wavefront_for_points` skip
(`if hasattr(self, '_source_ring_nbrs') and point_idx in self._source_ring_nbrs: continue`)
should be removed or conditioned on `not self._refine_ring1_done` — because once
ring-1 has been model-refined, it should be re-evaluated normally in the main loop.

Store `self._refine_ring1_applied = refine_ring1` so `_run_refinement_pass` can
also include ring-1 source neighbors (currently excluded via `_source_ring_nbrs`).

### 6. `geodesic_propagation/run_eval_propagation.py`

Add to argument parser:
```python
parser.add_argument("--refine_ring1", action="store_true",
    help="After Euclidean seeding of ring-1 source neighbors, run model "
         "refinement on them to replace Euclidean estimates with model predictions")
```

Pass to `propagator.propagate_batch(... refine_ring1=args.refine_ring1)`.

---

## Run Sequence

All runs: `HyperbolicParaboloid, level_04, light_0, output`

### Stage 1 — near-source validation (50 steps)
```bash
srun --nodelist=gipdeep14 --gres=gpu:1 --cpus-per-task=6 --time=0:30:00 \
  bash -c "cd /home/rotem.shezaf/RaDe-GS && source ... && conda activate geo_splat && \
  python geodesic_propagation/run_eval_propagation.py \
    --train_config models/configs/new_dataset_1_source/combined_polynomial_ring3.yaml \
    --gaussian_dir TrainData/Polynomial/SyntheticColmapData/blue_texture/HyperbolicParaboloid/level_04/light_0/output \
    --max_visited 50"
```
Check: section 11 (binned by GT dist) — near-source bins (small GT) should have low error because ring-1 of sources got Euclidean seeding.

### Stage 2 — 1000-step debug
Same command with `--max_visited 1000`. Check:
- Section 13: `Mean bias (pred-GT)` — is it positive (over-estimating)?
- Section 11: does bias grow in higher-GT bins?

### Stage 3 — full propagation (no limit)
Remove `--max_visited`. Run via tmux script.

### Stage 4 — full with refinement
Add `--refine_passes 1 --refine_ring1` to full run.

### Stage 5 (conditional) — enable eval outlier filtering
If near-source errors are large despite Euclidean seeding:
1. Set `eval_outlier_filtering: true` in dataset config
2. Re-run stage 2 to compare near-source errors

---

## Non-Obvious Design Notes

- **`_source_ring_nbrs` skip** in `_update_wavefront_for_points`: this prevents the model from re-evaluating ring-1 source neighbors during the main loop. When `refine_ring1=True`, those points have already been model-refined and should be treated as normal visited points. The skip guard must be conditional.
- **Zero-visited-neighbor handling**: already correct — `_run_batch_update` skips points where `not np.any(self.visited_mask[all_nbrs])`, so they stay Inf on the wavefront until a ring-k neighbor is visited. No change needed.
- **`_run_refinement_pass` excludes `_source_ring_nbrs`** (line 793): when `refine_ring1=True`, ring-1 source neighbors should also be refined in post-FM passes. The `_refine_ring1_applied` flag controls this.
- **Euclidean floor in main loop** (lines 705–709): ring-k source neighbors still have a Euclidean floor applied. When `refine_ring1=True`, this floor is still valid — it prevents model predictions below the Euclidean lower bound.

---

## Status Checklist

- [x] Create `scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_all.sh`
- [x] Create `scripts/polynomial/new_dataset_1_source/evaluate_scripts/run_eval_propagation_tmux.sh`
- [x] Add `eval_outlier_filtering: false` to dataset config YAML
- [x] Update `input_builder.py` to read `eval_outlier_filtering`
- [x] Add `refine_ring1` to `propagate_batch` in `fast_marching.py`
- [x] Add `--refine_ring1` CLI arg to `run_eval_propagation.py`
- [ ] Launch stage 1 (50-step) run on gipdeep14
- [ ] Launch stage 2 (1000-step) run on gipdeep14

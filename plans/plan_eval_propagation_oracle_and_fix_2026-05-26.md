# Plan: Oracle Test → Fix Cascading FM Bias (1-Source Polynomial)

**Date:** 2026-05-26
**Parent report:** [report_eval_propagation_debug_2026-05-26.md](report_eval_propagation_debug_2026-05-26.md)
**Parent plan:**  [plan_eval_propagation_1src_polynomial_2026-05-26.md](plan_eval_propagation_1src_polynomial_2026-05-26.md)

---

## Context (read this first)

Session 1–4 (parent report) proved the propagator under-predicts:

| GT bin | bias | avg_visited_nbrs |
|---|---|---|
| 0.0–0.2 | −0.0004 | ~119 |
| 0.6–0.8 | −0.0045 | ~116 |
| 0.8–1.0 | −0.023  | ~118 |
| 1.6–1.8 | **−0.048** | ~115 |

Bias grows with GT distance *even with full ring-k context*, so it is **not** caused by
sparse-context at the wavefront. The mathematical derivation in Session 4 shows the cause
is **multiplicative compression of neighbor geodesics** by factor `(1 − ε)`, propagating
forward as `pred = target_gt × (1 − ε)`, with ε itself growing because the model's
neighbors carry accumulated FM bias.

Refinement (1 pass and many) gives **zero** improvement at float32 — exp 4 and exp 5 NPZ
files are bit-identical (MD5-confirmed).

---

## Goal of this plan

1. **Confirm the multiplicative-bias theory** by running a clean GT-oracle test:
   for every Gaussian, run the model with **GT neighbor distances** as the context
   and check whether bias still grows with GT distance.
2. Choose the fix (augmentation vs. init-based) **based on the oracle outcome**.
3. Implement the chosen fix and re-evaluate.

---

## Decision Gate (after oracle test)

| Oracle outcome | Diagnosis | Next action |
|---|---|---|
| Bias ≈ 0 across all GT bins | Cascading FM error is the **only** cause | Retrain with `GeodesicNoiseAugmentation` (additive) + possibly a new multiplicative variant |
| Bias still grows with GT (smaller slope) | Mostly cascading FM, but model also has mild scale bias | Same as above + investigate scale invariance in the architecture |
| Bias still grows with GT (similar slope) | Model itself has scale bias; FM cascading is secondary | Retrain with augmentation **and** look for architectural fix |

---

## Steps

### Step 1 — GT-oracle test ✅ DONE

- Script: [`geodesic_propagation/debug/oracle_gt_context_test.py`](../geodesic_propagation/debug/oracle_gt_context_test.py)
- Output: `geodesic_propagation/eval_propagation_debug/oracle_full/`
- Result: MAE **0.000012**, mean bias **+0.000001**, R² **1.000000** across 38,394 points.
  Bias is flat across all GT bins from 0.007 to 2.002 (max bin bias ≤ 1.7e-5).
- **Verdict:** the model is intrinsically near-perfect. Bias in full FM propagation is
  **entirely** caused by cascading FM error.

### Step 2 — Decision: take the augmentation path

Per the Decision Gate above, "bias ≈ 0 across all GT bins" → train with
`GeodesicNoiseAugmentation` (additive) and (optionally) implement a multiplicative
variant for a side-by-side comparison.

### Step 3 — Implement chosen fix
Most-likely path (given Session 4 math):
1. Add `GeodesicNoiseAugmentation` to the training config.
2. If time permits, implement `GeodesicScaleNoiseAugmentation` (multiplicative) and
   train a second model for direct comparison.
3. Re-run full propagation eval on HyperbolicParaboloid level_04 and compare bias
   vs. the parent-report numbers.

### Step 4 — Cheap-win fixes (parallel)
1. Save companion YAML next to checkpoint
   (`checkpoints/new_dataset_1_source/combined_polynomial_ring3/combined_polynomial_ring3.yaml`).
2. Make `model_handler.py` fail loud rather than silently falling through to
   `models/configs/combined_polynomial_ring3.yaml`.

### Step 5 — Broader sweep
Once HyperbolicParaboloid bias is reduced, run all 3 surfaces × 3 levels via the
existing `scripts/polynomial/new_dataset_1_source/evaluate_scripts/` suite.

---

## Out of scope for this plan

- Multi-source averaging at inference (parked).
- Profile / speed optimisation of `propagate_batch` (parked; correctness first).
- TOSCA pipeline (independent track).

---

## Open questions (resolved as work proceeds)

- [ ] Is the bias-vs-GT slope flat in the GT-oracle test? *(answered by Step 1)*
- [ ] Does additive augmentation suffice or do we need multiplicative? *(answered after Step 3.1 retrain)*
- [ ] Does the architecture have any latent scale invariance we can exploit? *(parked)*

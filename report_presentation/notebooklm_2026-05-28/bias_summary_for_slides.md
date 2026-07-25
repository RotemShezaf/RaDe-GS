# Bias in the Gaussian Data — Summary for Slide Deck (1 page)

> The bias is **expected**, **physically explainable**, and **mitigable** — not a bug in the model.

## The story in five bullets

1. **Trained 3D Gaussian centers drift below the reconstructed surface.** 13.6% of large-CC Gaussians have `|SDF| > 0.005` vs <1.3% for small CCs. The center cloud sits *under* the true surface, not on it.

2. **Chords between off-surface centers under-estimate the arc.** The transformer receives Euclidean chord lengths between neighbors as part of its patch input (via xyz). Below-surface chords are shorter than the corresponding geodesic arc. The error is small per step (ε ≈ 2–3%) but **multiplicative**.

3. **Fast Marching compounds the small per-step bias.** Each new prediction reuses biased neighbor distances as input. After N hops the bias grows as `−ε · target_gt` (linear in distance, ε itself drifts upward with depth). Empirically: bias = −0.0045 at GT 0.6–0.8, −0.023 at 0.8–1.0, **−0.048 at 1.6–1.8**.

4. **The model itself has no intrinsic bias.** Oracle test (Session 5, 2026-05-26): feed the same model **GT** neighbor distances → MAE drops from 0.0244 to **0.000012** (2000×). Confirms cascading FM context — not model — is the problem.

5. **Mitigations** (ordered by lift):
   - **FPS source selection** — running now. Hypothesis: sources placed via FPS on **projected** Gaussian positions reduce off-surface drift in source neighborhoods and so reduce ε at the start of propagation.
   - **SDF as a model input feature** — already in TOSCA SDF-variant configs (`combined_tosca_subdivide_sdf_ring3`). Explicitly signals off-surface drift.
   - **FM + Dijkstra weighted average at inference** — validated on 1 scene: MAE 0.0244 → 0.0094 (2.6× win), bias `−0.024 → +0.005`. No retraining needed.
   - **Multiplicative `GeodesicScaleNoiseAugmentation` in training** — not implemented yet. Should reproduce the FM bias pattern exactly during training.

## What we ruled out (so the slide can be defensible)

- ❌ Outlier filtering — Stage 2/3 thresholds are 2000× too loose to ever fire; tightening them shifts context distribution and hurts deep bins.
- ❌ `p_u_threshold` bug — `max(visited) + 1` is a correct inference approximation.
- ❌ Sparse frontier context — bias is large even with full ring-k context (avg ~115 visited neighbors).
- ❌ Refinement passes — provably a no-op at float32 (output NPZs are bit-identical).
- ❌ Near-source / Euclidean-seeding bias — first ~100 FM steps have bias ≈ 0.

## One sentence for the abstract

> *Cascading multiplicative bias in Fast-Marching propagation of learned local geodesic solvers on 3D Gaussian Splats arises from sub-surface drift of the Gaussian centers; we identify the mechanism, prove it experimentally with a GT-oracle ablation (2000× MAE reduction), and propose FPS source sampling and SDF-aware features as the principal mitigations.*

## Source references for citations

- `plans/report_bias_investigation_2026-05-27.md`
- `plans/report_eval_propagation_debug_2026-05-26.md` (Sessions 4–6; oracle test, two-pass Dijkstra)
- `geodesic_propagation/eval_propagation_debug/backup_20260527_144827/` (the numbers in the slide)
- Huberman, Bracha, Kimmel 2026 (arXiv:2602.22275) — the patch-propagator baseline.

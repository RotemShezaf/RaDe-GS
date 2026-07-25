# Presenter Cheat-Sheet — 2026-05-28 Talk

Numbers and one-liners you might need to recall on the spot.

## Headline numbers

- **Raw-model MAE (1-source polynomial):** **1.22 × 10⁻⁵** grand mean.
- **Full FM propagation MAE (1-source polynomial):** **4.25 × 10⁻²** grand mean.
- **Gap:** ~**3 500×** — entirely from propagation, not the model.
- **GT-oracle MAE on the same scene:** **1.2 × 10⁻⁵** (≈ 2 000× drop vs full FM) — proves the model is bias-free; bias is a propagation artifact.

## Density catastrophe (HypParab, light_0, 1-source)

| Resolution | # Gaussians | MAE |
|---|---|---|
| level_04 | 38 392 | 0.022 |
| level_03 | 45 390 | 0.029 |
| level_02 | 84 357 | 0.101 |

Doubling the count ≈ **5× the MAE** — super-linear.

## Bias mechanism in one line

> **Gaussians sit slightly below the reconstructed surface; chords between sub-surface centers under-estimate the arc by ε ≈ 2–3%; Fast Marching reuses biased neighbor distances → `pred ≈ target_gt × (1 − ε)` cascade.**

Bias bins:
- GT 0.6–0.8 → bias −0.0045 (ε ≈ 0.6%)
- GT 0.8–1.0 → bias −0.023 (ε ≈ 2.6%)
- GT 1.6–1.8 → bias **−0.048** (ε ≈ 2.8%)

## Mitigations (order of expected lift)

1. **FPS sources on projected positions** — running now.
2. **SDF as model input feature** — active for TOSCA SDF-variant.
3. **FM + Dijkstra weighted average at inference** — validated on 1 scene: MAE 0.024 → 0.009 (2.6×), no retraining. Optimal blend `0.37·FM + 0.63·Dijkstra-context`.
4. **Multiplicative `GeodesicScaleNoiseAug` retrain** — proposed; matches the (1−ε) pattern exactly.

## Open issues to mention upfront

- **Saddle level_03 / level_04 propagation did not complete** in the 2026-05-27 14:48:27 snapshot.
- **TOSCA NCC SDF eval is in progress** — placeholder in §8.5 of the report and slides 21–22.

## Key fixes since v4

- Vertical → orthogonal projection of Gaussians onto polynomial.
- `normalize_all_neighbors` kwarg now forwarded to `GaussianPatchCanonicalRotate` (fixed 2026-05-24).
- `PatchConfig` propagates all `outlier_*` params from YAML (was silently using defaults).
- `--max_visited` default `2000` → `None` in `run_eval_propagation.py` (was silently capping full runs).
- 4 pieces of dead code removed from `fast_marching.py` / `gaussian_dataset.py` / `input_builder.py` — NPZ outputs bit-identical.

## What to skip if running short

- Slide 4 (pipeline diagram) — can compress with the outline slide.
- Slides 26–28 (backup: audit & dead code & code map) — skip unless asked.
- Slide 18 (error-vs-distance graph) — visual, easy to skip.

## What to NEVER skip

- Slides 11–12 (raw vs propagation MAE tables).
- Slide 17 (GT-oracle ablation — the proof the bias is cascading, not model).
- Slide 20 (mitigations).

## If they ask "what's the baseline?"

- The only baseline is the **reconstructed-mesh MMP geodesic** (the GT itself). No Euclidean baseline.

## If they ask "how does this compare to mesh-based geodesics?"

- Quantitative comparison with the Huberman / Bracha / Kimmel mesh patch propagator is on the roadmap; we have not yet run it on identical shapes. Our raw-model patch accuracy (1.22 × 10⁻⁵) is competitive on the polynomial family they also use; the cascading bias is specific to our off-surface-carrier setting and has no analogue in their mesh setting.

## If they ask "why 4-sources-uniform?"

- It's a side experiment, not the headline. The headline run is the 1-source dataset. 4-sources-uniform was tested in parallel; comparison numbers are in the backup if asked.

## If they ask "what about TOSCA?"

- The full reconstruction-mesh pipeline (butterfly-3 subdivision + NCC 3D texture + SDF + sliver-collapse + MMP-per-source + FMM-repair) is in production and the eval is **running now** — results will be in the next iteration of this report (or appended before submission if they come in tonight).

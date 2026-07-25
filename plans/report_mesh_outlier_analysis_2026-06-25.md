# Report: Mesh-Track Outlier Analysis + Normalization Debug (TOSCA mesh-multilevel)

**Date:** 2026-06-25 · **Plan:** [plan_mesh_outlier_analysis_2026-06-25.md](plan_mesh_outlier_analysis_2026-06-25.md)
**Eval analysed:** `geodesic_propagation/eval_output/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3`
(model `checkpoints/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3/best_model.pth`,
index-PE ring-3, `input_type: mesh`, levels 3–6).

---

## TL;DR

1. **Adapted the `analyze-outliers` skill to the mesh-vertex track** (auto-detected, Gaussian/polynomial path byte-identical). New mesh modes: `off_L0` (distance off the L0 surface), `ring1_anomaly` (local geodesic-vs-Euclidean consistency), `over` (over-prediction tail), `unreachable`, `starv`, plus signed-error/bias (replacing the SDF mode). SDF/off-surface machinery and the `n_valid_nbrs>80` fold detector are disabled for mesh.
2. **Built `debug_mesh_normalization.py`** and **verified the mesh normalization/denorm/config/transform pipeline is correct** — the denorm reproduces the eval CSV's `pred_dist` from `raw_pred` to **~1e-14** on every cat0 level. **No pipeline bug** (this was request #4's central worry).
3. **The error tail IS catastrophic and concentrated** — a handful of points (≈0.01% of vertices) carry **~40–100% of each CSV's squared error** (e.g. cat7/L3 RMSE **0.197 → 0.013** after removing 8 points). The dominant failure is **over-prediction at mid-range `gt`** (e.g. gt=23 → pred=66). MAE is excellent; RMSE is entirely tail-driven. **Root cause (decisively established, §5.1): LEVEL-mesh decimation SHORTCUT edges** — the coarse level triangulation welds two sides of a thin feature, giving the model a geodesically-distant 1-ring neighbor → over-prediction. The **GT is correct** (L0 field smooth, transfer faithful to 0.000, no slivers); the mesh-track analogue of the Gaussian KNN-leak. `ring1_anomaly` (`|Δgeo|/chord` tail) is the GT-free detector. Not off-L0.
4. **Request #3 answer (off-L0):** the rebuilt meshes lie **on the L0 surface to ~machine precision**; outliers are **not** off-L0 (only a handful at the finest level reach ~0.06% of the bbox diagonal). `surf_dist_to_L0.json` is **stale** (pre-`_rebuild_onL0`) and must not be read as current truth.
5. **Three detector bugs found & fixed during testing** (see §4) — the most important: my first detector reused the Gaussian `gt>p90` far-from-source gate and **missed the entire mesh tail** (mid-gt over-predictions). Fixed to key on the abs-error tail.

---

## 1. What was delivered

| Artifact | Location | Status |
|---|---|---|
| Mesh-aware analyzer | `~/.claude/skills/analyze-outliers/scripts/analyze_outliers.py` (guarded mesh branch) | done |
| Skill docs | same skill `SKILL.md` + `references/failure_modes.md` (mesh sections) | done |
| Norm/denorm debug | `scripts/tosca/subdivide_mesh/debug_mesh_normalization.py` | done |
| CLAUDE.md updates | `scripts/`, `DataSets/`, `geodesic_propagation/` | done |
| Plan + this report | `plans/` | done |

All changes are additive/guarded; the Gaussian/polynomial outlier path is unchanged (regression-checked on a polynomial CSV → old report format, correct).

## 2. Normalization/denorm pipeline — VERIFIED (request #4)

`debug_mesh_normalization.py` runs the **real** `GaussianInputBuilder` (same path as
`evaluate_model_vs_gt.py`), replicating the eval's deterministic source selection
(`seed=42`, `num_sources=4`) and FM-visited mask. Result on **all cat0 levels (3,4,5,6): ALL PASS**:

| check | result |
|---|---|
| `denorm.recompute_vs_csv` (CSV `raw_pred` → `denormalize_result` vs logged `pred_dist`) | **max 1.4e-14** (device-independent) |
| `full_forward_vs_csv` (CPU model forward vs CUDA-made CSV) | max 5e-5 (expected device gap) |
| `stage1/2.gt_roundtrip` (normalize→denormalize identity) | max 2e-6 |
| `edge_factor.global` (independent `mean_edge_length_per_vertex().mean()` vs `builder.normalization_factor`) | exact (rel 0.0) |
| `stage1.current_norm == global` (`normalize_per_patch: false`) | exact (0.0) |
| config propagation (`attributes`/`mask_constant`/`nn_mean`/`max_neighbors=62`/`ring`/`input_type=mesh`/`model.input_dim=4`) | all match |
| eval transform | `[CanonicalRotate, SparseContextDropout]` → inference `[CanonicalRotate]` (dropout stripped; **not** `transform=None`) |

**Conclusion:** the mesh track correctly reuses the two-stage normalization; the
Stage-1 scale is the per-vertex mean incident-edge length (global mean, since
`normalize_per_patch: false`), consistent patch-gen↔inference. Mesh outliers are
model/GT/geometry effects, **not** normalization artifacts.

## 3. Outlier findings — cat0 (representative; cat* aggregate in §5)

cat0 is **clean**: 0 `leak`, 0 `over`, 0 `unreachable`. Error is dominated by
coarse-level discretization, with a small under-prediction bias growing on coarse levels.

| level (verts) | N | MAE | RMSE | maxAE | off_L0 | ring1 | bias (signed) | L0-surf max% | L0-vert med% |
|---|---|---|---|---|---|---|---|---|---|
| L3 (55k) | 55364 | 0.0062 | 0.0110 | 0.30 | 3 | 15 | −0.0007 | 0.061 | 0.019 |
| L4 (27k) | 27890 | 0.0060 | 0.0160 | 1.99 | 0 | 0 | −0.0007 | 0.000 | 0.0045 |
| L5 (13k) | 13844 | 0.0158 | 0.0261 | 0.35 | 0 | 0 | −0.0021 | 0.034 | 0.019 |
| L6 (3k) | 3461 | 0.0482 | 0.0777 | 0.90 | 0 | 0 | −0.0067 | 0.000 | 0.018 |

- **Off-L0 (request #3):** max closest-L0-**surface** distance 0.06% of bbox diag; `off_L0` = a handful at L3 only. Verified independently — bary residual == a fresh CGAL closest-point (both ~1e-6 absolute). The level meshes are **on** the L0 surface but are **not an index-subset** of L0 (median ~0.018% to the nearest L0 *vertex*; only ~60–190 of thousands coincide).
- **Ring-1 gradient:** median `|Δgeo|/chord` ≈ 0.98; 15 tail-vertices flagged at L3 (per-shape data-driven, not a fixed bound) — candidate GT/topology smells, not model error.
- **Bias:** slight under-prediction, growing L3 −0.0007 → L6 −0.0067 (coarser → more under-prediction).

## 4. Three detector bugs found & fixed (during testing)

1. **(Most important) Missed the mesh error tail.** The first detector reused the Gaussian-track `leak`/`over` gate `gt > p90` (far from source) + `rel_err > 0.5`. The mesh tail is dominated by **over-predictions at MID-range `gt`** (gt below p90), so they slipped through → the report wrongly said `0% outlier SE` while CSVs had maxAE up to 42. **Fix:** key on the **abs-error tail** (`abs_err > max(floor, 3×RMSE)`) — the points that actually drive RMSE — then sub-classify by sign (`over`/`leak`/`high_err`). Now cat7/L3 correctly flags 8 points = 100% of SE (RMSE 0.197→0.013).
2. **False "ring-1 ratio ≤ 1" bound.** Initial detector flagged `|Δgeo|/edge > 1.05` as a triangle-inequality violation. **Wrong:** a mesh edge is a *chord*, so the on-surface geodesic between endpoints ≥ the chord ⇒ the ratio is naturally `O(1)+` (median-of-max was 3.12). **Fix:** flag the per-shape statistical tail (`> mult × median` AND `> floor`), reframed as a GT/topology smell, not a bound.
3. **Stale `surf_dist_to_L0.json` treated as truth.** The build-time json (median ~0.009%, max ~0.07%) disagreed with my bary residual (~0). The json is **pre-`_rebuild_onL0`** (stale); the bary residual is correct (== fresh CGAL closest-point). **Fix:** report bary surface distance as authoritative + an independent closest-L0-vertex cKDTree cross-check (surface ≤ vertex always; a violation ⇒ stale bary_map); show the json only for contrast.

## 5. cat* aggregate (10 shapes, 40 CSVs, ~1.0M points)

| metric | value |
|---|---|
| mean RMSE | **0.0663 → 0.0309** dropping the error tail (mean MAE 0.0198) |
| error tail | **136 points (0.014%) carry 38.6% of mean SE** (per-CSV up to 100%) |
| tail by sign | 6 over-prediction, 0 under-prediction, 130 high_err (large abs, moderate rel) |
| off_L0 | 3 (cat0/L3); enrichment 0.95× — **not** off-L0 |
| ring1_anomaly | 881 (the shortcut signal; see §5.1) |
| unreachable | 0; suspicious-missing 38 |
| per-level RMSE→no-tail | L3 0.048→0.011, L4 0.050→0.014, L5 0.062→0.026, L6 0.105→0.073 |

Worst CSVs: cat7/L3 0.197→0.013, cat7/L6 0.192→0.085, cat2/L4 0.190→~0.02, cat2/L5 0.162, cat8/L5 0.160. MAE everywhere ~0.006–0.06; the gap to RMSE is the tail.

### 5.1 Root cause of the error tail — LEVEL decimation shortcut edges

Investigated the worst tail points (`scripts/tosca/subdivide_mesh/_investigate_high_gradient.py`)
to test the three hypotheses (triangulation / GT geodesic / geodesic transfer).
Result is decisive and consistent across cat7/L3, cat2/L4, cat6/L6:

| hypothesis | test | verdict |
|---|---|---|
| **Geodesic transfer** | `gt_level[*,v]` vs bary-interp of L0 `dvert` | ❌ faithful (diff = 0.000) |
| **GT geodesic (VTP on L0)** | L0-mesh 1-ring smoothness at v's anchor | ❌ smooth (L0 z≈0, L0 |Δgeo|/chord≈1) |
| **Triangulation — slivers** | min interior angle of incident faces | ❌ healthy (8–47°, not <5°) |
| **Triangulation — LEVEL shortcut** | `|Δgt|/chord` ≫ 1 on a healthy edge | ✅ **confirmed** |

`|Δgt|` lower-bounds the true L0-surface distance between two level vertices, so
`|Δgt|/chord` = 20–47 over a chord of ~0.1–0.3 means those spatially-adjacent
level vertices are ≥14 units apart **on the surface**. The decimated level mesh has
an **edge bridging two sides of a thin feature** (ear/leg/tail) that the coarse
triangulation welded shut. The GT is correct and smooth on L0; the model
over-predicts because its level-mesh 1-ring includes that geodesically-distant
neighbor. **This is the mesh-track analogue of the Gaussian KNN-leak — caused by
decimation topology, not Euclidean KNN, and not by GT/transfer/slivers.** The
smaller (non-tail) errors are ordinary model error on real geodesic ridges
(ratio ≈ 1). Persisted as memory `project_mesh_outlier_root_cause`.

### 5.2 Full-87 aggregate (340 CSVs, 87 shapes, 10 animals, 9.0M points)

Full machine outputs: `.../outlier_analysis_mesh/<animal>/` (per-animal reports) +
`outlier_analysis_mesh/full87_aggregate.md` + `flagged_outliers_all87.csv` (22,680 rows).

- **Mean RMSE base 0.119 → 0.038 dropping the tail** (mean MAE 0.026). **2,395 tail points (0.027% of all) carry mean 41.6% of SE.** Per-CSV the tail often carries ~100% of SE (e.g. victoria25/L6 RMSE **2.221→0.083**, michael13/L3 **1.114→0.022**, gorilla8/L5 **0.777→0.038**). maxAE overall 107.6.
- off_L0 94 (rare), stale bary_map 0, unreachable 0, suspicious-missing 668 verts across 165 CSVs (0.007% — minor data-quality note).

**Per animal (sorted by tail severity):**

| animal | #csv | RMSE base→noTail | maxAE | tail | ring1 | tail%SE |
|---|---|---|---|---|---|---|
| **victoria** | 51 | 0.255 → 0.033 | 107.6 | 276 | 2106 | **65.1%** |
| **gorilla** | 16 | 0.158 → 0.042 | 85.0 | 145 | 601 | **63.8%** |
| david | 31 | 0.092 → 0.029 | 81.5 | 200 | 2301 | 50.2% |
| michael | 80 | 0.140 → 0.032 | 79.3 | 311 | 2131 | 42.2% |
| cat | 40 | 0.066 → 0.031 | 42.5 | 136 | 881 | 38.6% |
| horse | 47 | 0.082 → 0.058 | 29.4 | 776 | 397 | 34.3% |
| dog | 36 | 0.056 → 0.035 | 28.8 | 156 | 559 | 28.9% |
| shark | 3 | 0.106 → 0.082 | 2.6 | 104 | 5 | 25.1% |
| centaur | 24 | 0.060 → 0.051 | 3.8 | 284 | 713 | 24.5% |
| **wolf** | 12 | 0.038 → 0.038 | 0.7 | 7 | 0 | **1.7%** |

**This is the smoking gun for the shortcut root cause:** the most tail-affected animals — **victoria, gorilla, david, michael** (human/ape scans with thin fingers, limbs, robes) — have the most thin features for decimation to weld, and the most `ring1_anomaly` shortcut flags. The compact/smooth shapes (**wolf, centaur, shark**) are nearly clean (maxAE < 4). Error severity tracks thin-feature density, exactly as the shortcut hypothesis predicts.

**Per level:** tail%SE is high at every level (L3 51.8%, L4 36.6%, L5 39.1%, L6 38.6%); maxAE 107 even at the finest L3 — thin features need very fine meshes to resolve, so shortcuts persist across levels.

## 6. Recommended mesh detectors (GT-free)

- **Error tail (headline)**: `abs_err > max(0.5, 3× RMSE)` — the points driving RMSE; dominated by mid-gt over-predictions. Removing the tail recovers a clean RMSE (≈ MAE).
- **ring1_anomaly** = **the deployable shortcut detector**: `|Δgeo|/chord` > max(4× per-shape median, 2.0). §5.1 shows the error-tail points are exactly these — a level edge whose endpoints are geodesically far on L0. The tail points are multi-flagged as both `over`/`high_err` AND `ring1_anomaly`, so `ring1_anomaly` is the GT-free predictor of the shortcut-caused errors.
- **off_L0**: closest-L0-surface distance > max(per-shape p99.9, 0.05% bbox diag) — a handful; genuine geometry defect (rare here).
- **starvation**: `n_valid_nbrs ≤ 5` — minor, coarse-level boundary verts.

### Fix directions (the tail is a level-mesh problem, not GT/model)
1. **Decimation that preserves thin-feature topology** (don't weld opposite sides of thin parts) when building the level meshes.
2. **Shortcut-edge filter on the level 1-ring** before training/inference: drop edges with `|Δgeo|/chord` ≫ surface-plausible (mesh analogue of the Gaussian geo/euc outlier filter). This is the most surgical fix and reuses `ring1_anomaly`.
3. **Exclude shortcut vertices from eval metrics** (they are level-topology artifacts, not model capability) — RMSE then ≈ MAE.

## 7. Suspicious-data / open items

- `surf_dist_to_L0.json` is **stale** across the dataset; don't use it as current off-L0 truth (the analyzer flags `bary stale?` if surface > vertex; 0/340 flagged stale).
- Off-L0 measured via `bary_map` (== fresh closest-point, validated on cat0); only 94/9.0M verts flagged off_L0 — geometry is sound.
- **All 87 run complete** (340 CSVs). 3 jobs (dog/horse/wolf) initially failed on nodes gipdeep1/7 that don't mount `~/.claude`; re-run on good nodes — pin to gipdeep{13,9,10,6} for future skill-on-compute jobs (or stage the skill script under the project).
- **Suspicious-missing: 668 verts across 165 CSVs** (reachable but absent from the CSV, not sources) — 0.007%; worth a one-line check of why `evaluate_model_vs_gt.py` skipped them (likely non-source `gt<=0` or fallback-no-visited), but not blocking.
- **Next step (proposed):** the shortcut-edge filter (fix #2) — reuse `ring1_anomaly` to drop/repair level 1-ring shortcut edges before training/inference; expected to collapse RMSE toward MAE on victoria/gorilla/michael/david.

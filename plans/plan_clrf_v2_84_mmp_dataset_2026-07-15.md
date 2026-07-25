# Plan: `tosca_mm_clrf_v2_84_mmp` — mesh-vertex dataset on cascade_ladder_rf_v2 (2026-07-15)

v2 geometry + **exact MMP** geodesic-from-center PE + the **saved-vs-model cap split**
(dropout → geo-cap → normalize) + **9 levels** (1–7 plus the two coarsest excluded).

---

## Metadata

| field | value |
|-------|-------|
| author | Claude (agent session) |
| created | 2026-07-15 |
| status | **PHASES 1-3 DONE; PHASE 4 (dataset validation) RUNNING.** Gate: 87/87 validated → 84 PASS / 3 FAIL ⇒ **84 shapes** (−shark0 −horse5 −michael5; michael7 force-included). Generated 84/84 shapes, 0 errors, merged 9/9 animals: **ring2 7,559,924 / ring3 7,559,997 / ring4 7,560,000** examples (ring4 = 84×9×500×20 exactly ⇒ 100 % yield), **216 GB** incl. the resumable `_per_shape` staging. |
| workspace | `/home/rotem.shezaf/RaDe-GS` |
| runtime env | conda `geo_splat` |
| mesh root | `TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2` (87 shapes) |
| dataset | `tosca_mm_clrf_v2_84_mmp` |
| patches out | `TrainData/datasets/gaussian_patches/tosca_mm_clrf_v2_84_mmp/` |
| branch | `feat/geodesic-neighbors` |
| supersedes | `tosca_mm_clrf_81_tight` (v1 geometry, fmm PE, cull-at-generation) |
| related | [plan_cascade_ladder_rf_v2_2026-07-08.md](plan_cascade_ladder_rf_v2_2026-07-08.md), [report_pipeline_bias_fixes_2026-07-14.md](report_pipeline_bias_fixes_2026-07-14.md), [project_wolf_finer_l0](../.claude/…) |
| OUT OF SCOPE | model training, FM eval, `_denormalize_results` bug fix (user deferred) |

---

## TL;DR

Rebuild the mesh-vertex training dataset on the **v2** geometry, fixing a measured
generation-time bias: the current tight caps `{2:22, 3:60, 4:80}` **truncate 9.3% / 0.2%
/ 7.7% of patches at generation**, permanently discarding their farthest neighbours.
The new dataset **saves the absolute max** (`patch_max_neighbors`, zero culling) and
applies a **tight geo-cap at load time, after dropout** (`model_ring_size_mapping`), so
truncation is a reversible model-side choice rather than baked into the data.

---

## Measured evidence (the basis for the caps)

EXACT ring-size stats — **all vertices**, not sampled (`scripts/tosca/subdivide_mesh/
_ring_size_{exact,aggregate}_v2.py`; sparse k-hop reachability, verified identical to
`get_neighborhood_by_ring` per-vertex BFS).

**Scope actually used** (86 shapes = no shark0; 9 levels = 1–7 + v435200 + v870400) —
**149,416,400 vertices**:

| ring | MAX | p99.99 | p99.9 | p99 | p95 | p90 | p50 | mean |
|------|-----|--------|-------|-----|-----|-----|-----|------|
| 2 | **59** | 32 | 28 | 25 | 23 | 22 | 19 | 18.8 |
| 3 | **119** | 67 | 58 | 52 | 47 | 45 | 39 | 39.2 |
| 4 | **200** | 116 | 100 | 88 | 81 | 77 | 67 | 67.4 |

- Full 87-shape max (with shark0) = **60 / 137 / 228**; shark0/L2 is the global extreme,
  so **excluding shark drops ring-4 max 228 → 200** (next worst `cat4`/L2 = 200).
- **A 9-shape sample under-estimated the tail badly** (38/81/146) → all-vertex scan was
  necessary; a sampled cap would have re-introduced culling.
- **The two excluded levels do NOT raise the max** (per-level ring-4 max: ex435200=151,
  ex870400=145, vs **L2=200**, L1=189) — they are finer *and smoother*.
- Truncation at the chosen model caps: ring2@24 = 1.73%, ring3@48 = 3.07%, ring4@83 ≈ 2.8%
  (≥99.74% of neighbours kept).

Artifacts: `_ring_stats/ring_size_exact_all87.json`, `_ring_stats/ring_size_exact_noshark.json`,
`_ring_stats/ring_size_combined_noshark.json`, `_ring_stats/exact*/<shape>.json`.

---

## Decisions locked (10-question Q&A, 2026-07-15)

| # | Decision | Rationale |
|---|----------|-----------|
| Q1 | `patch_max_neighbors = {2:59, 3:119, 4:200}` | exact abs max for the 86-shape/9-level scope ⇒ **provably zero culling** |
| Q2 | `model_ring_size_mapping = {2:24, 3:48, 4:83}` (≈p95) | user: *"most of the excluded vertices would be non-visited (geo<=geo)"* — the farthest neighbours are unvisited during FM anyway |
| Q3 | `cap_drop_policy: farthest` | deterministic; keeps closest-by-geodesic ⇒ retains ring-1 + geo-min anchor; matches inference exactly |
| Q4 | rings `[2,3,4]`; levels = **1–7 + the two COARSEST excluded** (v435200, v870400) = 9 | more fine-level data; ex levels present in **87/87** shapes |
| Q5 | **86 shapes** (all v2 − shark0), **GATED on Phase-1 validation** | v2 remesh was built to rescue david3 + horse9/12/13/16; admit them only if they PASS |
| Q6 | naming `*_v2_86_mmp` | encodes what changed: v2 geometry + mmp PE |
| Q7 | model config: **geo_ring4 only** | the headline model; ring-4 @ cap 83 |
| Q8 | density unchanged `500/20/4` | same per-level density; dataset grows ~29% from the 2 extra levels |
| Q9 | `validate_l0_v2` (all levels) + deep 1M-triple on L0 | proven on wolf; per-shape PASS/FAIL gate for Q5 |
| Q10 | plan + report, docs, memory entry | `_denormalize_results` fix **NOT** selected (deferred) |
| — | `geodesic_method: mmp` (user-specified) | exact submesh MMP; bias-free geodesic-from-center; faster than FMM at fine levels |

---

## Key implementation constraints (verified in code)

- **Cap resolution** (`gaussian_dataset.py`): `patch_max_neighbors` overrides
  `ring_size_mapping` for the on-disk width; `model_ring_size_mapping` ≤ saved (validated,
  raises otherwise); `self.max_neighbors` = model cap = seq-len; geo-cap active only when
  they differ. Load order: `reshape(saved) → dropout → geo-cap → normalize → pad`.
- **Selector level-dir resolution** (`create_tosca_training_patches.py`): `<shape>/level_N`
  is globbed as `level_N_v*`, but the **`ex` INDEX VARIES PER SHAPE** (14 shapes have 2
  excluded levels, 39 have 3, 34 have 4) while the vertex COUNT is universal. ⇒ selectors
  MUST list the **fully-resolved dir name** (e.g. `cat0/level_ex3_v435200`), matched
  directly by `cand.is_dir()`. Generate by globbing per shape.
- `ring_size_mapping` is still required as the fallback ⇒ keep it equal to
  `patch_max_neighbors` for clarity.
- Method key is `euclidean` (`use_mahalanobis: false`), even with `use_geodesic_neighbors`.

---

## Phased execution

### Phase 1 — Validation gate (Task 1) ⛔ GATES the shape list
- Per shape (87, one srun each, parallel): `validate_l0_v2.py` (all levels) +
  `_validate_geo_mesh_l0.py` (deep 1M-triple + Euclidean-LB on the L0 VTP reference).
- Aggregate → per-shape PASS/FAIL. **Report to user**; drop any of
  david3/horse9/12/13/16 that FAIL; shark0 excluded by decision.
- Output: `plans/report_clrf_v2_validation_2026-07-15.md` + `_v2_validation/`.

### Phase 2 — Configs + scripts (Task 2)
- `DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/`
  - `_base_geo.yaml` (per-shape launcher), `combined_tosca_mm_clrf_v2_84_mmp.yaml`
  - `gaussian_sources/<animal>.txt` + `per_shape/<shape>.txt` (9 levels, resolved ex dirs)
- `models/configs/subdivide_mesh/v2_mmp/combined_tosca_mm_clrf_v2_84_mmp_ring4.yaml`
- `scripts/tosca/subdivide_mesh/mesh_multilevel_clrf_v2_mmp/`
  (`generate_patches_parallel.sh`, `train_geo_ring4{,_tmux}.sh`, `README.md`)

### Phase 3 — Dataset generation (Task 3) [CPU, parallel, resumable]
- One srun per shape across free `gipdeep` nodes (exclude gipdeep1/7 — not mounted),
  `--skip_existing`, then per-animal merge.

### Phase 4 — Dataset validation (Task 4)
- Verify: on-disk width == `patch_max_neighbors`; loader returns the model cap
  (`geo_cap_active`); no NaN/Inf; label sanity; per-animal example counts; a real
  `__getitem__` smoke + 1-epoch train smoke on the ring-4 config.

### Phase 5 — Docs + report (Q10)
- Update root/DataSets/scripts CLAUDE.md + new README; write
  `plans/report_clrf_v2_86_mmp_dataset_2026-07-15.md`; add a memory entry.

---

## Acceptance
- Phase 1: every admitted shape ALL PASS (geodesic Inf/symm/tri = 0, nesting exact).
- Generation: **0 culled neighbours** (saved width ≥ every ring size, by construction).
- Loader: returns `(83, E)` at ring-4 from 200-wide rows, `geo_cap_active=True`.
- Dataset: ~120 GB, 86 (or fewer, gated) shapes × 9 levels × rings {2,3,4}.

---

## Phase 1 result (2026-07-15) — the gate

**87/87 validated: 84 PASS, 3 FAIL.**
- **All 5 v1-dropped shapes PASS** (david3, horse9/12/13/16) — the v2 isotropic remesh
  rescued them exactly as intended ⇒ re-admitted.
- **centaur0/4/5 now PASS with source-symmetry EXACTLY 0** — 3 of the 6 shapes that failed
  the v1 Phase-0 audit (inherited VTP source-asymmetry); the fresh v2 VTP cleared it.
- **3 FAIL**, each = exactly ONE shortcut edge (`sc>20 = 1`) on ONE level, everything else
  clean (folds/nm/Inf/symm/tri/bary/nesting all 0); build manifests AGREE (genuine, not a
  validator artifact). All 3 are on `used=False` levels:
  | shape | failing level | in our 9-level selection? |
  |---|---|---|
  | michael7 | `level_ex2_v1740800` | **NO** ⇒ force-included (guarded) |
  | horse5 | `level_ex2_v435200` | YES ⇒ **dropped** (user decision) |
  | michael5 | `level_ex3_v870400` | YES ⇒ **dropped** (user decision) |

**Final set = 84 shapes** (87 − shark0 − horse5 − michael5). The caps are UNCHANGED and
still exact: the 84-shape/9-level scan gives max **59 / 119 / 200** (the extremes `cat4`
and `victoria4` remain in the set) ⇒ `patch_max_neighbors` stays cull-free.

## Phase 3 result — generation
84/84 shapes, **0 errors**; merged 9/9 animals. Examples: ring2 **7,559,924**, ring3
**7,559,997**, ring4 **7,560,000** (= 84×9×500×20 exactly ⇒ ring-4 100 % yield; ring2/3
lose 76/3 to degenerate neighbourhoods). **216 GB** incl. `_per_shape` (deletable).

## Bug found + fixed during the smoke test (2026-07-15)
`DataSets/utils/training_patches_helpers.py` propagated `patch_max_neighbors` into the
merged `config.yaml` but **NOT `model_ring_size_mapping` / `cap_drop_policy`** ⇒ the
generated config recorded `model_ring_size_mapping: null`, so anything reading it back
(the loader, and FM inference per report_pipeline_bias_fixes_2026-07-14) silently got
**model cap = saved cap (200) instead of the trained 83** — a train/inference mismatch of
exactly the kind this rebuild exists to remove. Fixed (additive; absent ⇒ unchanged).
Verified after the fix: generated config carries `mmp` + both caps; loader returns
saved 59/119/200 → model 24/48/83 with `geo_cap_active=True`; `DataSets/tests/
test_model_cap.py` + `test_geodesic_neighbors.py` = 12/12 pass.

## Open risks
- **MMP cost at the fine ex levels** (v870400 × 86 shapes): MMP is exact but the
  geodesic-from-center solve is the dominant per-level cost → monitor Phase 3 runtime;
  fall back to a per-level method split only if it proves prohibitive (would be a
  deviation ⇒ ask first).
- **`_denormalize_results` bug is live** (deferred by user): geodesic_center offset
  resolves to the y-column ⇒ eval/FM neighbour-xyz reconstruction is corrupted. Does NOT
  affect training data generation or the geo-cap (which uses its own correct offsets).

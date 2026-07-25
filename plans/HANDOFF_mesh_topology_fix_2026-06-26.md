# HANDOFF — Mesh-Track Topology Fix (shortcut edges) + level-quality work

**Date:** 2026-06-26 · **Read this to resume in a new session.**
Related: [plan_mesh_topology_fix_2026-06-25.md](plan_mesh_topology_fix_2026-06-25.md),
[report_mesh_topology_fix_2026-06-26.md](report_mesh_topology_fix_2026-06-26.md),
[report_decl0_compare_cat7.md](report_decl0_compare_cat7.md),
memory `project_mesh_outlier_root_cause`.

---

## 0. One-paragraph summary

The TOSCA **mesh-vertex track** geodesic error tail was caused by **level-decimation
SHORTCUT edges** (the old butterfly low-family welded thin features: ears/legs/fingers). The
fix: **rebuild every non-L0 level by decimating the clean L0 with openmesh subset-QEM**
(half-edge collapse, locked sources) → EXACT L0 vertex subset ⇒ on-L0 machine-exact,
geodesic exact (reuse stored L0 D0, **NO VTP**), sources byte-exact, **0 shortcut edges**.
This works and is the shipped approach. We then optimized level QUALITY: the **CASCADE**
variant (decimate each level from the previous finer one, not from L0) + **`--ratio_floor
20`** cleanup is the proven-optimal config (best slivers + Hausdorff, 0 holes). **The only
remaining step is one ~2 h cluster rebuild of all 86 shapes with that config** (decision
pending — see §6).

---

## 1. Problem & root cause (established earlier, see report_mesh_outlier_analysis_2026-06-25.md)

- Mesh-track model neighborhood = mesh 1-ring (`mesh_topology_ring1` from `faces`).
- On coarse levels the triangulation had **shortcut edges**: edge `(v,w)` with tiny chord
  but `|Δgeo|/chord ≫ 1` (endpoints geodesically far on the true L0 surface) → model
  over-predicts. Detector = `max_s |D0[s,u0]-D0[s,v0]| / chord > 20`.
- Cause: butterfly builder's `_make_low_base` → `decimate_quadric` (vtkQuadricDecimation,
  moves vertices) welded thin necks; carried up by butterfly subdivision.

## 2. The fix (IMPLEMENTED, works)

**`GenerateData/tosca_mesh/decimate_l0_lib.py`** — rebuild non-L0 levels by decimating the
existing L0. Reuses the stored L0 `dvert` (D0) → **no VTP, L0 never touched**.
- `method='subset'` (decimate_subset_qem: openmesh QEM half-edge collapse + ModNormalFlipping
  + locked sources) → exact L0 vertex subset (onL0=0, geodesic exact, sources pinned, a
  shortcut edge CANNOT be synthesised).
- Geodesic: `barycentric_transfer` of D0 via per-vertex CGAL closest-face bary_map
  (`L0Projector.project_bary`, tree built once/shape) + exact override at sources.
- Writes per level: `mesh.ply`, `normals.npz`, `source_map.npz`, `gt_geodesic.npz`,
  `bary_map.npz` + `manifest_decl0.json`. Targets ~{92k,48k,24k,12k,6k,3k}.

## 3. Everything tried, with verdicts

| approach | what | verdict |
|---|---|---|
| **subset** (decimate L0→each level) | exact L0 subset | ✅ **WORKS** — 0 shortcuts, on-L0 exact. The base method. |
| **quadric_proj** | off-vertex quadric + project to L0 | ❌ REJECTED — re-welds (29,780 shortcuts on cat7), folds, off-L0. |
| **Fix1 clean_butterfly** | clean the ORIGINAL butterfly meshes (delete-bad + fill, midpoint-project fallback) | ❌ REJECTED — butterfly verts aren't exact L0 ⇒ shortcut detection sheet-AMBIGUOUS (build sc=0 vs validator sc=1165) + worse Hausdorff + folds/holes. |
| **Fix2 curvature/anti-sliver** | ModRoundness/ModAspectRatio + curvature-lock; relaxation loop added | ❌ REJECTED — openmesh has NO per-vertex quadric weight; roundness guard STALLS or *worsens* the <10° fraction. Coarse slivers are INTRINSIC to 3.5M→3k. |
| **CASCADE** (decimate each level from the previous finer one) | gentler steps (92k→3k vs 3.5M→3k) | ✅ **WIN** — 2.4× fewer slivers + 1.5× **better** Hausdorff (cat7 L6 sliver 0.57→0.20%, worst-angle 0.5°→6.6°; michael0/victoria0 worst-angle ~0°→3–6°). ~30× faster coarse levels. Still exact L0 subset. |
| **cascade + cleanup floor=5** (default) | | ⚠️ MORE holes — cleanup `ratio>5` bar over-deletes moderate edges → 107 hole-level-fails (60/86 pass). |
| **cascade + `--ratio_floor 20`** | cleanup only removes genuine >20 shortcuts | ✅ **OPTIMAL** — centaur0: removes the 1 real shortcut, 0 holes, exact targets, slivers 0.1–1.1%. Best of everything. |
| **cascade `--no_cleanup`** | | clean on most (michael10 L6 0.03% slivers, 0 holes) BUT centaur0 keeps a real sc>20 (self-contact) → not universally safe. `ratio_floor 20` is better. |
| **extra L0→L1 sub-steps** (finger investigation) | sub-step the 3.5M→92k decimation | ❌ NOT WORTH IT — halves FINE-level distortion (michael0 L1 sliver 0.99→0.16%, finger-Haus 0.078→0.040%) but does NOT fix coarse-level (3k) finger distortion (0.44→0.48%, intrinsic) and is 5.5× slower. |
| **david3** | low-only L0=3.47M → 60% slivers at 3k | **DROPPED** (cascade can't rescue: still 59.5% at 3k). In `_dropped/`. |

## 4. Code delivered (all additive / flagged; default subset path unchanged)

- **`GenerateData/tosca_mesh/decimate_l0_lib.py`**: `rebuild_shape` (params: `method`,
  `cascade`, `cleanup`, `ratio_floor/ratio_mult`, `curvature/min_roundness/protect_curv_n`),
  `build_level_from_L0` (supports `src_*` cascade-parent + `min_roundness`/`protect_l0`),
  `clean_butterfly_shape` (Fix1), `delete_and_fill_with_L0` (+ guarded midpoint-project
  fallback `fill_fallback`/`projector`), `high_curvature_l0`.
- **`GenerateData/tosca_mesh/mesh_levels_lib.py`**: `decimate_subset_qem(min_roundness=,
  aspect_ratio=)` + a **relaxation loop** (relax the guard if it stalls above target).
- **`GenerateData/tosca_mesh/project_levels_onto_L0.py`**: `L0Projector.project_bary` (CGAL
  tree once/shape → fv,bw,dist).
- **scripts/tosca/subdivide_mesh/**: `rebuild_levels_decimate_l0.py` (per-shape driver,
  flags: `--method subset|quadric_proj|clean_butterfly`, `--cascade`, `--ratio_floor`,
  `--curvature`, `--skip_existing`), `rebuild_levels_decimate_l0_tmux.sh` (parallel launcher,
  `--extra`, `--nodes`), `validate_decimate_l0.py` + `validate_decl0_tmux.sh` (independent
  validator), `compare_decl0_report.py`, `aggregate_decl0_report.py`, and experiment scripts
  `_poc_decimate_l0.py`, `_poc_onl0_hausdorff.py`, `_exp_cascade_l1.py`,
  `_exp_qem_hausdorff.py`, `_exp_substeps_fingers.py`.

## 5. Data on disk (TrainData/TOSCA/)

| dir | shapes | what |
|---|---|---|
| `mesh_multilevel/` | 87 | ORIGINAL butterfly meshes (live; has shortcuts; **L0 lives here, never modified**) |
| `mesh_multilevel_subset/` | 86 (+david3 in `_dropped/`) | **direct subset, all built+validated (74/86 strict-pass)** |
| `mesh_multilevel_subset_cascade/` | 86 (+david3 dropped) | cascade + cleanup floor=5, built+validated (60/86 — more holes) |
| `mesh_multilevel_subset_cascade_rf20/` | 2 (cat7, michael10 partial) | **the OPTIMAL config, proven on a few shapes** — needs full rebuild |
| `mesh_multilevel_subset_cascade_nc/` | 4 | cascade --no_cleanup proofs (horse9/12, michael10, centaur0) |
| `mesh_multilevel_quadproj_poc/`, `_butterfly_cleaned/`, `_subset_curv/` | 1 each | rejected-approach proofs (keep for record) |

**Validator output:** `<dir>/<shape>/validate_decl0.json` per shape; `<dir>/<shape>/manifest_decl0.json`
per build. Aggregate report for subset: `plans/report_decl0_all87_subset.md`.

**Key invariants the validator checks (ALL pass for cascade+rf20):** onL0=0, sc>20=0,
src_exact=0, folds=0, nonmanifold=0, geodesic self0=0/Inf=0/bary_err=0. **Residual FAILS
are NOT defects:** (a) inherited **L0 VTP source-asymmetry** (centaur0 0.07, horse0 0.09,
horse7 0.12 — already in the L0 gt_geodesic; no builder can fix), (b) small thin-feature
holes (mostly removed by ratio_floor=20).

## 6. THE ONE OPEN DECISION — final dataset

**Recommended:** rebuild all 86 with the optimal config to a clean final dir, validate,
aggregate. ~2 h cluster time. Command (resumable, cat-first, repo-mounted nodes only):

```bash
conda activate geo_splat; cd /home/rotem.shezaf/RaDe-GS
bash scripts/tosca/subdivide_mesh/rebuild_levels_decimate_l0_tmux.sh \
  --in_root TrainData/TOSCA/mesh_multilevel \
  --out_root TrainData/TOSCA/mesh_multilevel_subset_cascade_rf20 \
  --nodes "gipdeep6 gipdeep9 gipdeep13" --max_parallel 9 \
  --session cascade_rf20 --extra "--method subset --cascade --ratio_floor 20"
# then drop david3, then validate:
mv TrainData/TOSCA/mesh_multilevel_subset_cascade_rf20/david3 \
   TrainData/TOSCA/mesh_multilevel_subset_cascade_rf20/_dropped/david3 2>/dev/null
bash scripts/tosca/subdivide_mesh/validate_decl0_tmux.sh \
  --root TrainData/TOSCA/mesh_multilevel_subset_cascade_rf20 \
  --l0_root TrainData/TOSCA/mesh_multilevel \
  --nodes "gipdeep6 gipdeep9 gipdeep13" --max_parallel 12 --session validate_rf20
```

Alternatives if not rebuilding: use `mesh_multilevel_subset/` (direct, fewer holes, more
slivers) or `mesh_multilevel_subset_cascade/` (cascade, fewer slivers, more holes) as-is.

## 7. Compute / gotchas

- **Repo is mounted ONLY on gipdeep6/9/13/12/10 — NOT gipdeep7/1** (jobs there fail
  `couldn't chdir`).
- Cluster is often loaded with the user's own `geo_*` (mesh-geodesic) jobs → validation/
  build can queue. High-RAM shapes (gorilla/michael2/victoria2) are slow.
- Validator builds a CGAL AABB tree over the 1.8–3.5M-face L0 → ~2–3 min/shape.
- `--skip_existing` keys on `manifest_decl0.json` "ok"; resumable.

## 8. Next phase (separate, NOT started)

The level scheme CHANGED (new counts ~{92k..3k} + david3 dropped). To actually use the
fixed dataset: **regenerate training patches** on the chosen dir + **retrain** the index-PE
mesh model (`DataSets/configs/tosca/subdivide_mesh/mesh_multilevel/…` → point `mesh_root`
at the chosen dir; drop david3 from the shape list) + re-eval. This will confirm the error
tail (RMSE≫MAE) is gone on the model.

## 9. Open knobs / not-done

- Per-shape coarsest target (e.g. ≥6–12k for finger/leg-heavy + high-L0 shapes) is the only
  lever that reduces the INTRINSIC coarse-level thin-feature distortion — not done.
- Default `ratio_floor` is still 5; cascade should arguably default to 20 (decision pending).
- Docs updated: `GenerateData/CLAUDE.md` + `scripts/CLAUDE.md` (decimate_l0 + cascade).
  `DataSets/CLAUDE.md` mesh_root path update deferred until the final dir is chosen.

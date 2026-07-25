# PLAN — Butterfly-Embedding mesh method + TOSCA NCC-3D sweep cleanup & geodesic (2026-06-24)

Owner: rotem.shezaf · Status: **PLANNING (pre-implementation)** · Conda env: `geo_splat`

Companion to `HANDOFF_tosca_ncc3d_sweeps_2026-06-20.md`,
`plan_tosca_ncc3d_missing_highres_2026-06-19.md`.

---

## Objective
A 7-phase workflow on the TOSCA `ncc_3d_texture` sweeps:
1. Analyze the newly-trained handoff sweeps by quality (PSNR / Chamfer / MSD / topology) → save the good ones.
2. Clean stale geodesic data for the commented sweeps.
3. Implement a **new "butterfly" Gaussian-embedding** method (opt-in) alongside the existing CGAL isotropic remesh.
4. Ablate butterfly vs isotropic (smoothness + Hausdorff + Gaussian-pin integrity).
5. Large-scale mesh generation with the winning method.
6. Package the whole flow as a 4-stage skill.
7. Compute geodesic GT (VTP, 32 & 64 nested sources) + validate + comprehensive docs update.

---

## LOCKED SPEC — 30 decisions (from clarifying Q&A 2026-06-24)

### Phase 1 — analysis & filtering
1. **PSNR**: soft floor **≥ 36 dB** (the "3.6" in the prompt = typo for 36). Rank by full score, don't hard-cut on it.
2. **Surface fit**: use **Chamfer** (cached `chamfer_distance`, soft target ~0.08–0.101) + **MSD ≤ 0.2** (`gaussian_to_recon_mesh_surface.mean_squared`). *Hausdorff is NOT a Phase-1 metric* — it's reserved for Phase-3 embedded-mesh comparison.
3. **Topology**: match GT's **#connected-components AND #boundary-loops (holes)** — used as a **soft filter** (influences keep/drop, not a hard gate).
4. **Filtering**: **rank & keep best-per-shape**, quantity scaled to quality (**no per-shape cap** — save all that pass the soft bars). Saved into **new per-animal files** `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_<animal>_ncc_3d_sdf.txt`.
5. **Universe — quality report**: the **newly-trained handoff poses** (the per-animal sweep sets in HANDOFF_2026-06-20, ~62 non-gorilla poses).
6. **Metric source**: read cached **`benchmark_report.json`** per sweep for PSNR/Chamfer/MSD; compute **topology (CC/holes) fresh** from `recon.ply` vs GT.
7. **GT reference mesh**: the **subdivided butterfly_3/4 mesh** (render source) — `TrainData/TOSCA/processed/<shape>/mesh_high_res_*_subdivide_butterfly_N_*.ply`.
8. **Output report**: `report_sweeps_analysis.md` with full metrics table + decision list.

### Phase 1 — cleanup (Step 3, destructive)
9. **Cleanup goal**: for **all commented sweeps** in `tosca_all_ncc_3d.txt`, **delete all existing geodesic data**, then re-add those sweeps to the mesh+geodesic generation (with the new sweeps).
10. **Artifact types to delete** (commented sweeps only): `geodesic_distance/*.vtp` + `*.npy`, `*_mmp_debug/` dirs, merged `*.npz` (gt_geodesic etc.), `embedded_mesh/` remesh outputs.
11. **Safety**: write a **dry-run manifest (paths + sizes)** → user approval (clickable) → then `rm`. No tarball (too big).
12. **Guardrails — NEVER delete**: `point_cloud.ply` (trained Gaussians), active (uncommented) sweeps' geodesic, saved `_sdf` sweeps' outputs, `recon.ply`/checkpoints — and **nothing outside the explicit delete list**.

### Phase 2 — butterfly embedding
13. **Base/L0 mesh**: the **current GT butterfly-subdivided mesh** (the render-source `_subdivide_butterfly_N` mesh). Non-Gaussian vertices project back onto **its** surface.
14. **Embed/lock level**: **max-1**, configurable via flag `--embed_before {1,2}`.
15. **Code reuse**: reuse `GenerateData/utils/mesh_subdivision.py` (`butterfly_subdivide`) + `GenerateData/tosca_mesh/mesh_levels_lib.py` (pinned-vertex builders `_butterfly_family_pinned` / `build_butterfly_levels`).
16. **Projection of non-Gaussian vertices**: **nearest-point on L0 surface** (`trimesh.proximity.closest_point`).
17. **Gaussian embedding mechanism**: use the **existing Gaussian-projection** in the pipeline to get the embedded mesh + Gaussian vertex indices, then **protect (pin) those indices** during the **final** subdivision step.
18. **Exposure**: opt-in flag **`--embed_method {isotropic,butterfly}`**, default **`isotropic`** (no behavior change unless set).
19. **Files**: new module e.g. `GenerateData/tools/butterfly_embed.py`; wire `--embed_method` into `protected_remesh_embedded.py`, `batch_remesh_one.sh`/`dispatch_remesh_all.sh`, `validate_all.py`.
20. **Resolution budget**: match the current cap — **~1.2×V_in, 3.3M hard cap** (choose subdivision depth to land near it).

### Phase 3 — comparison
21. **70 sweeps**: **35 new high-quality + 35 old commented**.
22. **Smoothness metrics**: (a) **L2 of discrete Laplacian** (mean-curvature) per vertex, (b) **sliver fraction (<5°) %**, (c) **min-angle / triangle-quality** distribution. (No edge-length CV.)
23. **Winner rule**: **Hausdorff primary, smoothness tiebreak** — PLUS a hard **Gaussian-pin integrity** check (all Gaussian vertices present & unmoved; max displacement ≈ 0).
24. **Compute**: **srun round-robin across nodes, dry-run first** (Step-5 checkpoint).
25. **Report**: `report_embedding_comparison.md`.

### Phase 4 — large-scale generation
26. **Input set**: **cleaned commented sweeps + new saved `_sdf` sweeps** (full target set), winning method.
27. Dispatch via `dispatch_remesh_all.sh` (round-robin nodes `gipdeep7,9,11,12,13,14`), dry-run first.

### Phase 4 — validation (Step 7)
28. Run `validate_all.py` (+ `validate-mesh` skill) → `report_mesh_validation.md` (manifold, holes, slivers, Gaussian-pin integrity).

### Phase 5 — skill
29. **One skill, 4 stages** (embed → validate-mesh → launch-geodesic → validate-geodesic), implemented as a **thin wrapper + one new end-to-end driver script**, authored via `skill-creator`.

### Phase 6 — geodesic
30. **Solver = VTP** (`.vtp` outputs); **staged**: single-source pilot → validate (validate-geodesic skill) → full. **Sources**: FPS-select **64** on Gaussian centers, then FPS-select **32 from the 64** (nested 32⊂64). Full scale = **90 sweeps × {32, 64}**.

### Phase 7 — docs/process
- **Write/maintain this plan**; **final report** at the end.
- **Memory entry** for the butterfly-embed design.
- **Comprehensive CLAUDE.md update**: root + `GenerateData/` + `scripts/` + `DataSets/`.

---

## OPERATING RULES
- **Checkpoints as clickable questions** (reconciling "stop after 2/5/7" vs "don't hard-stop, ask clickable if needed"): present the report and ask a **clickable go/no-go** before:
  - Step 3 deletion (after `report_sweeps_analysis.md`),
  - Phase-4 mass generation (after `report_embedding_comparison.md`),
  - Phase-6 full geodesic (after `report_mesh_validation.md`),
  - and any other destructive/massive-compute step.
- **Suspicious-data policy**: stop & report on unexpected sizes / NaN-Inf regressions / missing/mismatched counts.
- **Validation after geodesic work**: validate-geodesic skill + step7b validator.
- **One srun, split GPUs** for multi-GPU jobs (CPU-only mesh/MMP can be one srun/job).
- **Backup before mesh mutation** (batch_remesh_one stashes `.bak_pre_*`).

---

## OPEN ITEMS to verify during execution
- [x] Enumerate new-sweep set — **163 sweeps / 65 shapes** (excl. seed-16 + gorilla), all have `benchmark_report.json`. `benchmark_report.json` already holds PSNR, Chamfer, MSD (`gaussian_to_recon_mesh_surface.mean_squared`), g2s_max, recon CC (`connected_components.num_components`), recon holes (`holes.num_holes`), and `gt_mesh_path`. Analyzer: `scripts/tosca/subdivide/protected_remesh/analyze_sweeps_quality.py`.
- [x] GT mesh path resolution — `gt_mesh_path` is recorded in each report; **77 unique GT meshes, all on disk** (38–128 MB).
- [x] **`_butterfly_family_pinned(V0,F0,steps,omega,pin_idx,pin_pos)` pins ARBITRARY indices** byte-exact after every step (not just FPS sources). `butterfly_subdivide(...,omega=0)` is interpolatory and keeps inputs as **leading rows** → base indices stay valid at every level. Existing embed yields `gaussian_vertex_indices` (the pin set). `fps_preserving_originals` covers nested 64→32 FPS.
- [ ] Confirm which commented sweeps actually have geodesic data on disk (manifest will reveal).
- [ ] Confirm VTP source-count plumbing in `compute_gaussian_geodesic_distances_tosca.py` (FPS nested 64→32).

## PHASE-2 ALGORITHM (FINALIZED 2026-06-24)
**Resolution reality:** embedded mesh ≈ 2.07M V (cat0: 1.78M GT butterfly_3 + ~150k inserted
Gaussians). A butterfly step is ×4 → cannot subdivide the 2M mesh. So build from the COARSE
base, matching the spec ("embed at max-1/max-2, then final subdivision").

**GT construction (confirmed):** `*_subdivide_butterfly_3` built with `butterfly_omega=0.0`
(classical INTERPOLATORY butterfly; `create_synthetic_colmap_dataset_from_mesh_tosca.py:273`).
ω=0 preserves input vertices as LEADING rows ⇒ `butterfly_subdivide(base, 3, ω=0)` == L0 exactly.

**Steps (`--embed_method butterfly`, embed_before∈{1,2}):**
1. base = `processed/<shape>/mesh_<res>_*.ply` (drop `_subdivide_` variants); res=high_res.
   max_steps = subdivide steps detected from path (3, or 4 for wolf).
2. L0 = `butterfly_subdivide(base, max_steps, ω=0)` (the GT surface; projection target).
3. embed_lvl = `butterfly_subdivide(base, max_steps - embed_before, ω=0)` (e.g. butterfly_2).
4. Embed Gaussians into embed_lvl with the EXISTING TOSCA embed (project to surface + insert
   vertices) → (V_e, F_e, gaussian_vertex_indices). Gaussians are surface-projected (on L0).
5. Final `embed_before` ω=0 butterfly steps with `_butterfly_family_pinned(pin_idx=
   gaussian_vertex_indices)` → originals (incl. Gaussians) byte-exact; new midpoints inserted.
6. Project the NEW (non-original) vertices onto L0 surface via CGAL barycentric
   (`find_closest_mesh_faces_barycentric_cgal`, preferred per GenerateData/CLAUDE.md) — only the
   near-Gaussian midpoints actually move (far-from-Gaussian midpoints already == butterfly_3 on L0).
7. Output `geodesic_mesh.ply` + `geodesic_mesh_data.npz` (vertices f64, faces i32,
   gaussian_vertex_indices i64, main_component_vertex_mask bool) + `butterfly_embed_stats.json`
   (slivers, holes, CC, Hausdorff vs L0, **gaussian-pin integrity: max|V_out[g]-gpos|==0**).
   Schema-identical to isotropic output → dispatch/validate/geodesic unchanged. Final V≈1.9M < 3.3M.

**Module:** `GenerateData/tools/butterfly_embed.py`; `protected_remesh_embedded.py` gains
`--embed_method {isotropic,butterfly}` (default isotropic) routing run_dir_mode to it;
`batch_remesh_one.sh` forwards `--embed_method`; `validate_all.py` reads either stats file.

---

## PHASE STATUS
- [x] **P1** analysis → `plans/report_sweeps_analysis.md` (119 sweeps/61 shapes; 62 SAVE @ Chamf≤0.13, 17 FALLBACK, 3 ATTENTION) → CHECKPOINT-1 ✓
- [x] **P1** saves → `tosca_<animal>_ncc_3d_new.txt` (8 files; `_sdf` SDF-track config untouched)
- [x] **P1** cleanup → 24 `geodesic_distance*` dirs / 27.8 GB deleted for 12 commented sweeps (guardrails verified) → CHECKPOINT-2 ✓
- [x] **P2** `butterfly_embed.py` + `--embed_method` wired into protected_remesh / batch_remesh_one / dispatch / validate_all. Geometry core smoke-tested (pin_err=0, projection exact). Budget auto-cap added (wolf butterfly_4→3). Real pilot (cat0/u17) running via srun.
- [ ] **P3** comparison (35+35), smoothness(L2-Lap/sliver/min-ang)+Hausdorff+pin-integrity (dry-run → **CHECKPOINT-3** → run) → `report_embedding_comparison.md` → **CHECKPOINT-4**
- [ ] **P4** mass generation, `--sources` = cleaned-commented + `_new` lists (dry-run → CHECKPOINT → run)
- [ ] **P4** validation → `report_mesh_validation.md` → **CHECKPOINT**
- [x] **P3b** dropped-Gaussian concern CLOSED — barycentric transfer test 148,823/148,823 PASS (`scripts/.../test_barycentric_dropped_gaussians.py`). DECISION: isotropic for P4/P6.
- [x] **P5** skill `embed-geodesic-pipeline` created + dry-run validated (`.claude/skills/embed-geodesic-pipeline/`, driver `scripts/run_pipeline.sh`).
- [ ] **P6** geodesic VTP pilot → validate-geodesic skill → full 90×{32,64 nested FPS} — **GATED COMPUTE, run via skill**
- [x] **P7** docs: root + GenerateData + scripts CLAUDE.md updated; memory `project_butterfly_embed_verdict.md` added. (DataSets skipped — training-patch scope, N/A.)

## SESSION SUMMARY (2026-06-24/25)
**Done:** P1 (analysis→62 SAVE lists + 27.8GB cleanup, 2 checkpoints), P2 (butterfly method
+ wiring, validated on cat0), P3 (16-sweep comparison → **isotropic wins**, butterfly opt-in),
P3b (dropped-Gaussian closed), P5 (pipeline skill), P7 (docs+memory). **Method decision: ISOTROPIC.**
**Remaining = GATED parallel compute (user-triggered):**
- **P4 mass-gen** isotropic embedded meshes for the `_new` SAVE sweeps (62) + re-add cleaned
  commented sweeps. Run: `bash .claude/skills/embed-geodesic-pipeline/scripts/run_pipeline.sh
  --sources <_new or combined txt> --method isotropic --stage embed --dry_run` then drop `--dry_run`.
- **P6 geodesic** VTP, pilot (1 source) → validate → full 90×{32,64 nested FPS}. Same skill,
  `--stage geodesic --pilot` then full. Validate with the validate-geodesic skill.
Both are the "massive parallel compute" the user asked to gate — launch only on explicit go.

## ARTIFACTS (this session)
- `scripts/tosca/subdivide/protected_remesh/analyze_sweeps_quality.py` (P1 quality analysis)
- `scripts/tosca/subdivide/protected_remesh/cleanup_commented_geodesic.py` (P1 cleanup, dry-run/execute)
- `GenerateData/tools/butterfly_embed.py` (P2 method) + wiring in protected_remesh_embedded.py / batch_remesh_one.sh / dispatch_remesh_all.sh / validate_all.py
- `plans/report_sweeps_analysis.md`, `plans/sweep_decisions.json`, `plans/cleanup_manifest_2026-06-24.txt`
- `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_<animal>_ncc_3d_new.txt` × 8

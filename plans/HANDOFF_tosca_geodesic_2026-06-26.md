# HANDOFF — TOSCA Gaussian-track embed + geodesic (2026-06-26)

Pick-up doc for a new session. Companion to `plan_butterfly_embed_tosca_2026-06-24.md`.
Conda env: `geo_splat`. Python: `/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python3`.

## TL;DR — what's running RIGHT NOW
Two **32-source geodesic GT** runs, submitted as **independent `sbatch` jobs** (74 total =
71 VTP + 3 FMM). **sbatch jobs survive session/tmux/teardown** — earlier `srun &`/tmux runs
kept getting killed at session boundaries; sbatch fixed that (`dispatch_geodesic.sh` now
defaults to sbatch). job-name `geo_<shape>_<sweep>`; per-job log in `_geodesic_logs/`.
| run | sweeps | solver | sources txt |
|-----|--------|--------|-------------|
| VTP | 71 non-gorilla | **vtp** | `DataSets/configs/tosca/subdivide/gaussian_sources/tosca_p4_nongorilla.txt` |
| FMM | 3 gorilla | **fmm** | `…/tosca_p4_gorilla.txt` |

- Check: `squeue -u $USER | grep geo_` (done when 0). Each per-sweep job ≈ 32 min (32 sources).
- **RESUMABLE** (skips sources already in `gt_partial/`). Re-submit the same command to continue / fill stragglers.

## How to resume / re-launch the 32-source runs (sbatch — survives everything)
```bash
PR=scripts/tosca/subdivide/protected_remesh; SRC=DataSets/configs/tosca/subdivide/gaussian_sources
# 71 non-gorilla (VTP):   (sbatch is the DEFAULT now; --exclude already drops gipdeep7/11/1)
bash $PR/dispatch_geodesic.sh --sources $SRC/tosca_p4_nongorilla.txt --current_sources 32 --num_sources 64 --mem 100G --time 08:00:00
# 3 gorilla (FMM):
bash $PR/dispatch_geodesic.sh --sources $SRC/tosca_p4_gorilla.txt --current_sources 32 --num_sources 64 --method fmm --mem 160G --time 08:00:00
```
`dispatch_geodesic.sh` defaults to **sbatch** with `--exclude=gipdeep7,gipdeep11,gipdeep1`
(broken /home / flaky); SLURM schedules on any other node and re-submission is idempotent
(resumable). `--srun` reverts to the old (teardown-fragile) mode. Monitor: `_geo_sbatch_monitor.log`.

## WHAT'S DONE (Phases 1-5,7 complete; P6 in progress)
- **P1** quality analysis (`plans/report_sweeps_analysis.md`): 119 new sweeps → **62 SAVE** (Chamf≤0.13) in `tosca_<animal>_ncc_3d_new.txt`; cleaned 27.8 GB of commented-sweep geodesic.
- **P2** butterfly embedding (`GenerateData/tools/butterfly_embed.py`, `--embed_method butterfly`) — built, **NOT adopted**.
- **P3** isotropic-vs-butterfly comparison (`plans/report_embedding_comparison.md`) → **VERDICT: isotropic** (butterfly has more slivers). Default stays isotropic.
- **P4** **74 embedded meshes** built (isotropic protected remesh) + **orphan-append** (see below). Validated: gaussian-index 74/74 (max pos err 0.00), orphans 0.0044%, slivers 0.066% mean (0 >1.5%).
- **P5** skill `embed-geodesic-pipeline` (`.claude/skills/…`).
- **P6 (IN PROGRESS)** geodesic GT: 1-source pilot **71/74 OK, 481/481 orphans finite**; gorilla solved via FMM; **32-source runs now in flight** (see TL;DR).
- **P7** docs (root/GenerateData/scripts CLAUDE.md) + memory updated for the butterfly/isotropic verdict.

## ORPHAN-APPEND (the user's key requirement) — how it works
Isotropic CGAL remesh drops ~0.04% of Gaussians as dup-coord phantoms. Instead of losing them:
- `protected_remesh_embedded.py --orphan_dropped` (default-ON for isotropic via `batch_remesh_one.sh`) **appends each dropped Gaussian as an ISOLATED orphan vertex** (at its embedded position), so `gaussian_vertex_indices` stays COMPLETE and orphans are findable via the saved `orphan_gaussian_mask` in `geodesic_mesh_data.npz`.
- At geodesic time the orphans get a **barycentric-fallback** distance (project onto nearest real face), NOT inf. Normal Gaussians keep their EXACT at-vertex value.
- Validate meshes: `python $PR/validate_gaussian_indices.py --sources <txt>` (checks complete indices, byte-exact positions, orphans isolated/findable).

## CODE STATE — geodesic solver wrapper (the thing you asked about)
`GenerateData/utils/compute_gaussian_geodesic_distances_helper.py :: _compute_batch_source_geodesic`:
- **ISOLATED-VERTEX STRIP ONLY** before the solver (transient, on the in-memory submesh — does NOT modify the saved mesh). Required because orphan-append adds isolated vertices that pygeodesic rejects ("not numbered sequentially").
- **NO face-drop, NO sliver collapse.** I briefly added an aggressive sliver/degenerate-face DROP for gorilla; it leaked into clean shapes → **fully REVERTED**. The 71 non-gorilla shapes solve on their EXACT P4 meshes (pilot-identical).
- **Gorilla → FMM** (`--geodesic_method fmm`): VTP/MMP (pygeodesic half-edge) crash on gorilla's NON-MANIFOLD topology ("list link error"); FMM tolerates it (gorilla5/u8: 100% in-main finite, teeth correctly inf).

Other geodesic code changes (all in `helper.py` + `compute_gaussian_geodesic_distances_tosca.py`):
- `transfer_geodesic_to_gaussians(embedded=…)` + `_compute_batch_pipeline`/`_compute_batch_pipeline_wrapper`/`compute_and_save_geodesic_pipeline` thread `orphan_gaussian_mask` → exact embedded transfer + barycentric fallback for orphans only (main-component-inf excludes orphans; gorilla teeth still inf).
- main() loads `orphan_gaussian_mask` from the cached embedded mesh and computes barycentric coords for orphans.

## WHAT'S NEEDED NEXT (remaining work)
1. **Wait for the two 32-source runs** (tmux geo32 + geo_gor) to finish (~hours). Then **validate all 74**: every Gaussian finite (gorilla teeth = inf expected), orphans finite, source≈0, sensible ranges. Re-run any sweep with `gt_partial` < 32.
2. **Launch the 64-source run** (nested FPS 32⊂64): same dispatch commands but `--current_sources 64` (resumable — adds sources 32-63 on top of the 32 already done). Non-gorilla VTP + gorilla FMM.
3. **Merge + final validate** per sweep (`compute_gaussian_geodesic_distances_tosca.py --merge_only` if needed) → `gt_geodesic.npz`; run the `validate-geodesic` skill / `step7b_validate`.
4. **Final docs**: update CLAUDE.md with the geodesic orphan-append + FMM-for-gorilla decisions; add a memory entry; write the P6 final report.

## KEY FILES (this effort)
- Geodesic: `GenerateData/compute_gaussian_geodesic_distances_tosca.py`, `utils/compute_gaussian_geodesic_distances_helper.py`
- Remesh/orphan: `GenerateData/tools/protected_remesh_embedded.py` (`--orphan_dropped`, `--embed_method`), `tools/butterfly_embed.py`
- Scripts: `scripts/tosca/subdivide/protected_remesh/{dispatch_geodesic.sh, dispatch_remesh_all.sh, batch_remesh_one.sh, validate_all.py, analyze_sweeps_quality.py, cleanup_commented_geodesic.py, validate_gaussian_indices.py, compare_*.{sh,py}, test_barycentric_dropped_gaussians.py}`
- Sweep lists: `DataSets/configs/tosca/subdivide/gaussian_sources/{tosca_<animal>_ncc_3d_new.txt, tosca_p4_targets_2026-06-24.txt, tosca_p4_nongorilla.txt, tosca_p4_gorilla.txt}`
- Reports/plan: `plans/{plan_butterfly_embed_tosca_2026-06-24.md, report_sweeps_analysis.md, report_embedding_comparison.md, cleanup_manifest_2026-06-24.txt}`

## OPEN DECISIONS / NOTES
- 64-source: confirm before launching (it ~doubles the geodesic compute). Nested in the same FPS-64 pool (seed 42), so 32-set ⊂ 64-set.
- `tosca_p4_targets` = 62 SAVE `_new` + 12 cleaned-commented = 74. (centaur/horse new poses were FALLBACK-only → underrepresented; their 1 commented sweep each is included.)
- The `_new` lists keep FALLBACK sweeps commented (`# FALLBACK …`) — uncomment to include more.
- Butterfly method is opt-in/not adopted (kept for reference).

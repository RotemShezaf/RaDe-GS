# Handoff — Haber experiments round (state of 2026-12-14)

**Read this first in a new session.** It replaces reading the whole live log. Full record:
[plan_haber_h_embedding_correction_2026-12-01.md](plan_haber_h_embedding_correction_2026-12-01.md)
(sections "Log" and "Log — 2026-12-07"). Nothing is running on the cluster right now.

---

## 1. What this round is

Sphere experiments on three questions raised by Eldad Haber (UBC):

1. Does the order of accuracy hold on meshes finer than the trained ones (h_min/2 … h_min/16)?
2. Does an embedding of the mesh size h help?
3. Is it better to learn a correction to Fast Marching, u = u_FMM + h·u_C, than the full solution?

Base: the `sphere_iso_log` track (16 log levels V = 14 … 6,800, h_min = 0.0465, spheres 0–79
train, 80–99 evaluation only), 2-layer ring-4 transformer, allocations V⁴ and uniform.

## 2. Results (held-out spheres, MAE, one seed)

| V⁴ allocation | h_min | h_min/2 | h_min/4 | h_min/8 | h_min/16 | order, 24 res. | order, h_min and finer |
|---|---|---|---|---|---|---|---|
| E0 full solution (existing model) | 1.41e-5 | 1.13e-5 | 8.98e-6 | 1.06e-5 | 1.22e-5 | 3.54 ± 0.08 | 0.05 ± 0.08 |
| E1 + h-embedding | 1.54e-5 | 4.54e-5 | 2.19e-4 | not run | – | 3.73 ± 0.12 | −1.92 ± 0.20 |
| E1L + linear-h embedding | 1.34e-5 | 3.66e-5 | 5.89e-5 | not run | – | 3.68 ± 0.10 | −1.07 ± 0.22 |
| E1ft h-embedding, 30-epoch fine-tune | 1.39e-5 | 9.22e-5 | 1.95e-4 | 2.83e-4 | – | 3.61 ± 0.09 | −1.41 ± 0.36 |
| E2 correction u_FMM + h·u_C | 1.73e-4 | 1.88e-4 | 2.73e-4 | not run | – | 2.36 ± 0.08 | −0.33 ± 0.12 |
| E3 correction + h-embedding | 2.38e-4 | 1.80e-3 | 8.91e-4 | 3.20e-4 | – | 2.17 ± 0.20 | −0.03 ± 0.74 |

Uniform allocation (h_min / /2 / /4 / /8): E0 7.53e-5 / 5.72e-5 / 5.44e-5 / 5.17e-5;
E1 5.70e-5 / 6.40e-5 / 1.29e-4 / 2.13e-4; E2 7.79e-3 / 4.27e-3 / 3.81e-3 / 1.65e-3
(start-up failure, see below); E3 2.37e-4 / 1.37e-3 / 1.01e-3 / 3.22e-4.

**Findings.**

- **No arm keeps its order below the trained range.** E0-V⁴ is flat near 1e-5 from h_min/2 to
  h_min/16 (V = 1,740,800, 5 spheres).
- **Why (one-step test).** With exact inputs to every update, the single-update error of
  E0-V⁴ is 5.22e-6 at h_min, 2.98e-6 at h_min/2, 1.59e-6 at h_min/4: order 0.86 ± 0.03 below the
  range against 3.59 ± 0.09 inside it. Divided by h it stops improving (≈1.1–1.4e-4). The
  ratio propagated / single-update grows 2.7 → 3.8 → 5.6. An update error ∝ h over ~1/h steps
  gives a constant: the plateau.
- **Not inference round-off.** Same weights in float64 arithmetic agree with float32 to <1 %.
- **Float64 weights (short test).** 10-epoch fine-tunes from the E0 weights, lr 1e-5: best
  validation MAE 3.1e-5 (float32 control, 10 epochs) vs 3.2e-5 (float64, died at epoch 7 of 10);
  E0 itself 3.0e-5. The float32 control propagated = E0 (1.53e-5 at h_min). The float64
  checkpoint is NOT propagated yet.
- **h-embedding:** equal inside the range, worse below it. Freezing h at h_min below the
  range is not a fix (worse for the from-scratch arm, better for the fine-tune preview).
- **Correction:** 12× worse than the full solution at h_min (V⁴), order 2.36. Its
  single-update error is 2.21e-5 at h_min (4× E0's) and its accumulation ratio 7.8.
- **FMM baseline** is first order up to a log: error ≈ 0.093·h·ln(1/h) − 0.036·h (h < 0.3).
- **Uniform E2 start-up failure:** constant positive offset per sphere, created in the first
  updates next to the source (`--seed_mode none`). With `--seed_mode all_visited` the same
  model gives 2.61e-4 at h_min (E0-uniform under that protocol: 6.22e-5). Not an eval bug.
- **Coarse levels:** at V = 14, 21, 32 the held-out spheres are congruent to training spheres
  (20/20, 19/20, 18/20), so those levels do not test generalisation.

## 3. Report

- Page (private artifact): https://claude.ai/artifact/8eS9drMdhuFfemSJ3ycHR9
  (slug `3de9fd18-e849-4078-b3d2-255dc04e98b0`, version `1797264687-a392` on 2026-12-14).
- Local copy: [report.html](../report_presentation/haber_report_2026-12-14/report.html),
  data [results.json](../report_presentation/haber_report_2026-12-14/results.json).
- Rebuild: `python scripts/sphere_mesh/iso_log/haber/build_haber_report.py [--collect] [--dump]`
  (`--collect` re-reads every evaluation tree, ≈10 min because of the 1.74M-vertex CSV files;
  every number in the page is computed from `results.json`; text lives in
  `haber/haber_report_template.html`). Republish with the artifact tool: same slug +
  `base_version` = the live version.
- Chart colours: validated 4-slot categorical set of the `dataviz` skill (light + dark), one
  colour per arm, markers + line style repeat the identity. No screenshot was possible on the
  cluster (no headless browser); the script was run against a stand-in DOM only.
- **I assumed "the new skill" = the `dataviz` skill + artifact page.** If the user meant
  `geodesic-paper-report` (paper tables in `paper/generated/`), that was NOT run: decision 20
  below keeps the paper output unchanged for now.

## 4. Where things are

| What | Path |
|---|---|
| Scripts + README | [scripts/sphere_mesh/iso_log/haber/](../scripts/sphere_mesh/iso_log/haber/) |
| Model configs (all arms, ft32/ft64, wide) | `models/configs/sphere/mesh_multilevel_iso_log_haber/` |
| Checkpoints | `checkpoints/sphere/mesh_multilevel_iso_log_haber/<name>/best_model.pth` |
| Evaluation results | `geodesic_propagation/eval_propagation_debug/sphere/mesh_multilevel_iso_log{,_haber}/<name>/Sphere/<mesh_root>/sphere8x/level_*[suffix]/` |
| Fleet / chain logs | `geodesic_propagation/eval_propagation_debug/_logs_icml_hosts/{chain_haber_*,diag_*,haber_*}.log` |
| Datasets | `TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_{k4,uniform}_hfmm/all/` (35 GB each; part list in `_parts_manifest.json`) |
| Meshes outside the ladder | `TrainData/Sphere/mesh_multilevel_iso` levels 5 / 3 / 1 (h_min/2, /4, /8), `mesh_multilevel_iso_fine` (h_min/16, spheres 80–84), `mesh_multilevel_iso_log_mid` (8 in-between), `mesh_multilevel_iso_log_wide` (NEW: V = 27,200 / 19,233 / 13,600 / 9,617, 100 spheres, 100/100 PASS) |

Result-directory suffixes: `_f64arith` (float64 arithmetic), `_nofloor`, `_hfix` (frozen h),
`_onestep` (one-step test), `_seeded` (first ring seeded).

Commits on `feat/deep-accurate-solver` (not pushed): `a15dd85`, `b800981`, `fd81391`, plus the
report commit of 2026-12-14. `calculate_sdf.py`, `calculate_centers_sdf.py` and
`submodules/simple-knn` are modified but belong to other work — leave them out.

## 5. What to do next, in order

All three GPU hosts were lost on 8–9 December (NFS "Stale file handle", then the allocations
ended). Every fleet is resumable (`--skip_existing` keys on the result file).

1. **Open GPU hosts** (account limit: 4 GPUs; the user allowed 3 for this round on 2026-12-07 —
   confirm again): `tmux new-session -d -s haber3_host_<node> "srun --nodelist=<node> --gres=gpu:1 --cpus-per-task=56 --time=5-00:00:00 --job-name=haber3_host_<node> --pty bash -l"`,
   then inside: `cd ~/RaDe-GS && source ~/miniconda3/etc/profile.d/conda.sh && conda activate geo_splat`.
   Check free nodes with `TERM=dumb snode`. An A40 node is much faster for float64.
2. **Finish the open evaluations** (inside a host; S = `scripts/sphere_mesh/iso_log/haber/train_and_eval_chain_haber.sh`):
   `nohup bash $S --name sphere_iso_log_mm_80_k4_hfmm_<arm>_ring4 --skip_train --eval_parallel 8 > <log> 2>&1 &`
   for `<arm>` = `hemb`, `hlin`, `corr`; the same with `--name sphere_iso_log_mm_80_k4_ft32_ring4`
   and `…_k4_ft64_ring4` (propagates the float64 checkpoint — the missing half of the test).
   Frozen h at h_min/8: `bash scripts/sphere_mesh/iso_log/haber/run_diagnostics.sh --mode hfix8 --name <h-embedding arm> --haber`.
3. **Wider-ladder V⁴ training** (user decisions 1 and 5; the checks it waited for are done):
   - test disk headroom first (≈37 GB needed; see memory `reference-home-disk-quota`);
   - `bash scripts/sphere_mesh/iso_log/generate_patches_perlevel_iso_log.sh --variant k4_wide_hfmm --rings "4" --no_combine --node_slots "<node>:<slots> …"` (320 CPU jobs; compute nodes only);
   - write `<dataset>/_parts_manifest.json` (shape / level / rows / bytes of every part, sorted
     glob order), then `python scripts/sphere_mesh/iso_log/haber/combine_consume_parts.py --parts <dataset>/_parts --out <dataset>/all --ring 4`
     (dataset = `TrainData/datasets/gaussian_patches/sphere_iso_log_mm_80_k4_wide_hfmm`);
   - validate (`scripts/sphere_mesh/patches/validate_dataset.py`, `scripts/sphere_mesh/iso/check_proportionality.py`);
     expected 8,000,000 rows: 75.3 % / 18.8 % / 4.7 % / 1.2 % on V = 27,200 / 19,233 / 13,600 / 9,617;
   - train + evaluate: `nohup bash $S --name sphere_iso_log_mm_80_k4_wideall_hfmm_base_ring4 > <log> 2>&1 &`
     (old 8M + new 8M rows, the E0 recipe; an epoch is twice as long, ≈50 h alone on one GPU);
   - also evaluate on the new levels of the held-out spheres:
     `bash scripts/sphere_mesh/iso_log/haber/eval_fine.sh --name sphere_iso_log_mm_80_k4_wideall_hfmm_base_ring4 --mesh_root TrainData/Sphere/mesh_multilevel_iso_log_wide --levels 1-4 --shapes 80-99 --cfg_dir models/configs/sphere/mesh_multilevel_iso_log_haber --ckpt_dir checkpoints/sphere/mesh_multilevel_iso_log_haber`
     (add `mesh_multilevel_iso_log_wide` to `SETS` in `haber/collect_results.py`);
   - question it answers: does the flat level start below V = 27,200 now, and is it lower?
   - saved ring-4 cap stays 72 although the new levels reach 74 (rare; cut to the 72 closest).
4. **Rebuild the report** (`build_haber_report.py --collect`), republish, tell the user what moved.
5. **Note for Eldad** (short LaTeX note, 2–3 pages, four main arms; builder draft
   `haber/build_haber_note.py`, target `paper/haber_experiments/`; push to the paper repository
   ONLY after the user approves). Corrected first point of the reply, not sent yet:
   "Our FMM is first order up to a log factor (error ≈ 0.09·h·ln(1/h) on these meshes), so the
   correction u_C grows like ln(1/h); in our range it stays below about 0.5."
6. **Paper tables:** footnote on V = 14 / 21 / 32 and exclusion from order fits of learned
   methods (`geodesic-paper-report` registry). Nothing else changes in `paper/generated/`.
7. **Huberman comparison track** — after the first note.
8. **End of round:** final report of the plan, update the CLAUDE.md files (root, DataSets,
   models, geodesic_propagation, scripts) with the new opt-in options.

## 6. User decisions in force (2026-12-07, 20 questions)

- **3.54 is the formal order**; the behaviour below the range is a side note. The user's
  reading: the model reached a numerical limit. (Evidence so far: a limit of the fit, about
  1e-4·h per update, not of floating-point arithmetic.)
- Note: after the checks, short, four main arms (E0, E1, E2, E3); linear-h and the fine-tune
  preview in an appendix table; one seed stated, no repeats now.
- h_min/16 for E0-V⁴ only (done). Finish all open evaluations.
- Coarse levels V = 14 / 21 / 32: keep in the paper tables with a footnote, exclude from order
  fits of learned methods. Paper `generated/` otherwise unchanged (decision 20).
- Wider ladder = current 8M V⁴ rows + 8M new rows ∝ V⁴ among the new levels.
- Disk: the user deletes datasets themselves; delete only my own part files.
- Commit on the current branch, no push. CLAUDE.md files with the final report.
- Always ask with clickable options (AskUserQuestion).

## 7. Things that bit

- Hosts die: 5-day limit, preemption, and on 2026-12-08 an NFS "Stale file handle". No
  watchdog covers the Haber hosts. Check `squeue` first in every session.
- Home disk quota (no quota tool): exceeded on 2026-12-01, every writing job died.
- Fleet argument: pass `--extra="--flag"` with `=`; a value that begins with `--` is parsed as an option.
- Node clocks differ by up to ~1.5 h from the login node; compare log times within one node.
- `collect_results.py`: "order inside the trained range (24 resolutions)" includes V = 14…39;
  the report gives the V ≥ 48 fit beside it (E0-V⁴: 3.70 ± 0.07).
- One-step mode pops one vertex at a time (≈15 vertices/s): hours at V ≥ 27,200.
- Unexamined: E3-V⁴ gives 4.0e-3 at the in-between resolution V = 5,533.

# Plan: Haber experiments (order of accuracy, h-embedding, FMM correction) + Huberman-comparison follow-ups — 2026-12-01

Status: **IN PROGRESS** (approved by the user 2026-12-01).
Context: [plan_must_run_2026-11-25.md](plan_must_run_2026-11-25.md) (previous round),
[handoff_sphere_next_round_2026-11-24.md](handoff_sphere_next_round_2026-11-24.md),
[EXPERIMENTS.md](../scripts/sphere_mesh/iso_log/EXPERIMENTS.md).

## Request

User, 2026-11-30: check the TOSCA experiments, ask 50 questions about how to continue,
then write a plan. Attached: a mail from Eldad Haber (UBC) and his paper
*Score-Based Stabilization for Time-Dependent Problems* (arXiv:2607.25119).

Eldad's mail, in short — on spheres, where the solution is analytic:

- **Question 1, order of accuracy.** (1) Train on a range of h in [h_min, h_max].
  (2) Test with h inside the range and measure the order. (3) Test at
  h_min/2, /4, /8, /16: does the slope remain or flatten? (4) Add an h-embedding to the
  network, the way a time embedding is added to a U-Net: does it improve the accuracy,
  the order?
- **Question 2, correction instead of the full solution.** Learn u_C in
  u = u_FMM + h·u_C with the same network (first order is guaranteed while u_C is
  bounded), then repeat steps 2–4.
- Put the results in the Overleaf.

## Where things stand (checked 2026-11-30)

**TOSCA log ladder (`tosca_log_v2_k4`)** — both models trained and evaluated on the 18
held-out shapes × 16 levels (288/288 each); MAE in mesh units (distances up to ≈169):

| | level 1 (V=217,600) | level 8 | level 16 (V=850) | order, all levels | order, trained levels 1–7 |
|---|---|---|---|---|---|
| ours (2 layers, ring 4) | 8.67e-3 | 1.56e-1 | 2.17 | 2.05 ± 0.05 | 2.19 ± 0.07 |
| Huberman ring 3 | 2.10e-2 | 2.30e-1 | 2.49 | 1.80 ± 0.04 | 1.71 ± 0.10 |

- Ours is lower at all 16 levels (2.4× at the finest).
- **Huberman without floors diverges on 9 of 288 meshes**: 35–226 vertices per mesh reach
  ≈1e31, medians are normal (cat10 L1; cat8 L2, L3, L8; david12 L4; dog10 L6; horse17 L4;
  victoria24 L9, L11). The mean is meaningless for this row.
- Not done: classical baselines on the eval meshes, `tosca_log` entry in
  `paper_registry.yaml`.
- The sphere no-positional-encoding run is now evaluated (320/320). One GPU allocation is
  still held (job 125287, gipdeep9), idle since 2026-11-29.

**Facts that shape Eldad's experiments**

- With V⁴, 81% of the examples come from the finest level: the main model is hardly
  "trained on a range of h". The uniform model is.
- Meshes at h_min/2, /4, /8 exist for spheres 80–99 (doubling ladder: V = 27,200 /
  108,800 / 435,200). h_min/16 (V = 1,740,800) does not exist.
- Order 3.5 from 1.41e-5 predicts 1.2e-6 / 1.1e-7 / 1.0e-8 / 9e-10 at h_min/2 … /16. The
  float32 error model of the precision check (`α h^p + β h^-s`, common ε = 6.7e-7)
  predicts that the error stops falling just below h_min and may rise.
- **Our FMM is not first order on these meshes**: measured order 0.37 over all levels,
  0.60 on the four finest (MAE 1.15e-2 at V=6800, 800× ours). Then (u − u_FMM)/h grows as
  h shrinks.
- On a unit sphere h equals curvature × h, which the bent patch already shows.

## Decisions (50 questions, AskUserQuestion, 2026-11-30 / 12-01)

| # | Decision |
|---|---|
| 1 | Scope: Eldad's experiments on spheres + the open TOSCA items. |
| 2 | TOSCA classical baselines (VTP / FMM / heat, 18 × 16) run on CPU now. |
| 3 | Huberman no-floors on TOSCA: report the **median and the number of diverged meshes**. |
| 4 | Eldad expects first results in **about 1 week**. |
| 5 | Steps 1–3 start with the EXISTING checkpoints (evaluation only). |
| 6 | Training range = the existing 16-level log ladder (V = 6800 → 14, h = 0.047 → 0.98). |
| 7 | Allocations: **V⁴ and uniform**. |
| 8 | h = local mean edge length at the target vertex. |
| 9 | Build the h_min/16 level (V = 1,740,800) for **5 spheres**. |
| 10 | Fine levels: 20 spheres up to V = 108,800; 5 spheres at 435,200 and 1,740,800. |
| 11 | Fine levels are run twice with the same weights: float32 and **float64 arithmetic**. |
| 12 | In-range test: the 16 trained levels + about 8 in-between resolutions never trained on. |
| 13 | Report local slopes + two fitted orders (in range / extrapolation), ± standard error. |
| 14 | Headline MAE, L∞ alongside. |
| 15 | Check why FMM is below first order first, then follow Eldad's formula. |
| 16 | u_FMM = the **global** FMM solution on the whole mesh. |
| 17 | Correction inputs: u of the neighbours + u_FMM of the neighbours and of the target. |
| 18 | Factor h, as in the mail. |
| 19 | u_C unbounded; measure max \|u_C\| per resolution. |
| 20 | Loss on u, as today. |
| 21 | New sibling patch datasets (same seeds, extra columns). |
| 22 | Correction models are evaluated with floors and without. |
| 23 | A second-order base (exact polyhedral + h²·u_C) is a follow-up, not now. |
| 24 | All 6 new runs: {h-embedding, correction, correction + h-embedding} × {V⁴, uniform}. |
| 25 | h enters as in a U-Net time embedding: features of log h → small MLP → **added to every token** (council verdict: long wavelengths only, raw channel, zero-initialised last layer). |
| 26 | Embedded quantity: log h. |
| 27 | Main arm sinusoidal; one linear check arm on V⁴. |
| 28 | Keep the scale normalisation; h is the only new information. |
| 29 | Fine-tune from the trained checkpoint for a preview, then train from scratch (reported). |
| 30 | The check arm is linear in **h** (not log h). |
| 31 | **Two separate experiment tracks**: one for Eldad's requirements, one for the comparison with Huberman. |
| 32 | Huberman stays on the current experiments for now. After the non-Huberman sphere work, in this order: (1) seed spread in the paper tables, (2) Huberman + h-embedding, (3) TOSCA log-ladder comparison. Huberman on the finer meshes was not selected. |
| 33 | Network: 2 layers, 572k parameters. |
| 34 | Ring 4 only. |
| 35 | 1 seed per arm; 3 seeds for arms that differ from the baseline by more than the seed spread. |
| 36 | Full recipe, 150 epochs. |
| 37 | Keep job 125287 as the first host. |
| 38 | Up to 4 GPUs. |
| 39 | **Wait for approval** after this plan is written. |
| 40 | Results go into a standalone note in the Overleaf project; the article is untouched. |
| 41 | Eldad can open the Overleaf project. |
| 42 | Commit + push of the note after each milestone, **once the user approves**. |
| 43 | A short reply to Eldad is drafted for the user to send. |
| 44 | The reply raises: FMM order below 1; global vs local FMM; float32 floor; h = curvature × h on unit spheres. |
| 45 | Figures: log-log error curve (trained range shaded, extrapolation marked) + local-order plot. |
| 46 | Role in the ICML paper: decide after the results. |
| 47 | On TOSCA only the winning arm is repeated, after the spheres. |
| 48 | TOSCA continuation: reference-accuracy budget first (CPU). |
| 49 | SMAL / SMPL: out of this round (blocked on licensed files). |
| 50 | At the end: final report + registry rows; ask before touching CLAUDE.md files. |

Decisions taken by me while writing (to confirm at approval):

| # | Decision | Why |
|---|---|---|
| P1 | The TOSCA baselines are COMPUTED now on CPU (decision 2); the tables and registry entry follow in the order of decision 32 | the two answers differ in timing; CPU work does not compete with the GPUs |
| P2 | One sibling dataset per allocation carries BOTH new things: the local h and the FMM columns | h per example is not stored in today's patch rows; one regeneration serves the h-embedding and the correction arms |
| P3 | FMM column of a neighbour = u_FMM(neighbour) − u_FMM(target), scaled like the distances | gives the network the target's FMM value without a new token |
| P4 | New arms are evaluated at h_min/16 only if they still converge at h_min/8 | h_min/16 costs about 4× the 435,200 level per run |
| P5 | Huberman + correction is NOT scheduled (decision 32 lists only the h-embedding) | ask when track H step 2 starts |

## Track E — Eldad's requirements (spheres, ours)

### Arms

All: 2-layer transformer, ring 4, float64 data / float32 network, 150 epochs, seed 42.

| Arm | Formulation | h-embedding | V⁴ | uniform |
|---|---|---|---|---|
| E0 | full solution | none | exists | exists |
| E1 | full solution | sinusoidal log h | new (+ fine-tune preview) | new (+ fine-tune preview) |
| E1L | full solution | linear in h | new | — |
| E2 | u = u_FMM + h·u_C | none | new | new |
| E3 | u = u_FMM + h·u_C | sinusoidal log h | new | new |

Seven new trainings, two fine-tune previews.

### Evaluation sets (analytic ground truth, one source per mesh, seed 42)

| Set | Meshes | Spheres | Source |
|---|---|---|---|
| in range, trained | 16 log levels, V = 6800 → 14 | 80–99 | exists |
| in range, unseen | V ≈ 5533, 2425, 1063, 466, 204, 90, 39, 17 (midpoints of level pairs) | 80–99 | new, same generator and gates |
| h_min/2, h_min/4 | V = 27,200, 108,800 | 80–99 | doubling ladder levels 5, 3 |
| h_min/8 | V = 435,200 | 80–84 | doubling ladder level 1 |
| h_min/16 | V = 1,740,800 | 80–84 | new |

Per model: MAE and L∞ per level (mean ± std over spheres), local slope between
consecutive h, fitted order ± standard error in range and on the extrapolation points.
Fine levels in float32 and in float64 arithmetic. Controls for the h-embedding arms: h
frozen at h_min at test time; E0 on the same meshes.

### Steps

| # | Step | Needs | Gate |
|---|---|---|---|
| E-0 | Timing probe: E0-V⁴ on one sphere at V = 108,800 and 435,200; fix the fine-level budget | held GPU | measured hours per run written into the Log |
| E-1 | Inference dtype override (same weights, float64 arithmetic) in `geodesic_propagation/utils/model_handler.py` + `run_eval_propagation.py` flag | code | float32 path byte-identical; float64 run reproduces level-1 MAE to the float32 rounding |
| E-2 | E0 (V⁴ and uniform) on h_min/2, /4 (20 spheres) and /8 (5 spheres), both arithmetics → **first answer to Eldad's steps 1–3** | E-0, E-1 | compare with the predictions recorded above |
| E-3 | FMM order check (CPU): error measure, obtuse-angle handling, mesh irregularity; compare with a second FMM implementation | CPU | a stated reason, or "confirmed below first order" |
| E-4 | Geometry: 8 in-between resolutions (20 spheres) and V = 1,740,800 (5 spheres) with `GenerateData/sphere_mesh/create_sphere_levels.py --base_mode iso_force_rand`, float64 distances | CPU | validation with the hard gates (edge CV < 10%, min angle ≥ 25°) |
| E-5 | Patch generation: opt-in extra columns (local h; FMM columns) in the mesh-track patch builder; global FMM per (sphere, level, source) | code + CPU | absent keys ⇒ byte-identical patches (test) |
| E-6 | Datasets `sphere_iso_log_mm_80_{k4,uniform}_hfmm` (ring 4, 8M each, same seeds) | E-5 | shared columns equal the existing datasets row by row; counts equal the allocation; 0 non-finite |
| E-7 | Model: `model.h_embedding: none \| sinusoidal_log \| linear` in `models/GaussianPatchTransformer.py`; `model.formulation: full \| fmm_correction` (output read as u_C, u rebuilt as u_FMM + h·u_C before the loss); loader + `geodesic_propagation/input_builder.py` + `fast_marching.py` mirror both | code | absent keys ⇒ unchanged (tests); zero-initialised embedding reproduces E0 predictions exactly; train/inference parity test on one patch |
| E-8 | Fine-tune previews of E1 from the E0 checkpoints (V⁴, uniform), evaluate | E-6, E-7 | — |
| E-9 | Seven from-scratch trainings, each chained to its evaluation (16 levels + in-between + h_min/2, /4, /8; correction arms with and without floors) | E-6, E-7, 3 GPU hosts + watchdog | registry rows in `EXPERIMENTS.md` |
| E-10 | E-2 extended to h_min/16 for E0, and for the arms that pass P4 | E-4 | — |
| E-11 | Note for Eldad: `paper/haber_experiments/` (own .tex, figures, tables, compiled with tectonic as a check); numbers shown to the user, pushed after approval | results | user approval before each push |
| E-12 | Seeds 43 / 44 for arms that differ from E0 by more than the seed spread (1.41–1.62e-5 at level 1) | E-9 | — |

New scripts go under `scripts/sphere_mesh/iso_log/haber/`; configs under
`DataSets/configs/sphere/mesh_multilevel_iso_log_{k4,uniform}_hfmm/` and
`models/configs/sphere/mesh_multilevel_iso_log_haber/`.

### h-embedding, as decided

- Input: local mean edge length at the target vertex, as log h.
- Features: sin / cos of log h with wavelengths longer than the extended range
  (trained span of log h ≈ 3.0; h_min/16 lies 2.8 beyond it) plus the raw value.
- Small MLP (Linear – SiLU – Linear), last layer zero-initialised; one vector per patch,
  added to every token before the encoder.
- Check arm E1L: the raw h through the same MLP, no sinusoidal features.

### Schedule (one week from approval, 4 GPUs)

| Day | Work |
|---|---|
| 1 | E-0, E-1, E-3, E-4 start; reply to Eldad sent by the user |
| 1–2 | E-2 running on the held GPU; E-5, E-7 code + tests; E-6 datasets |
| 2–3 | E-8 previews; E-9 trainings start (3 hosts, 2–3 trainings per GPU) |
| 4–5 | E-9 evaluations; E-2 results into the note; first milestone shown to the user |
| 6–7 | E-10, remaining evaluations, note updated; E-12 decided |

## Track H — comparison with Huberman (after track E's sphere work, in this order)

| # | Step | Needs |
|---|---|---|
| H-1 | Seed spread in the paper tables: ours (seeds 42 / 43 / 44) and Huberman ring-3 V⁴ (42 / 43 / 44) as error bars; switch `hub_uni_r3*` to the `_noes` run | registry + paper skill, no compute |
| H-2 | Huberman + h-embedding (ring 3, V⁴; same embedding as E1 added to the point features of `models/deep_accurate_solver.py`), ≈46 h per training | code + 1 GPU |
| H-3 | TOSCA log-ladder comparison: baselines from the CPU run (decision 2) → `tosca_log` dataset in `report_presentation/paper_registry.yaml`; Huberman no-floors row = median + diverged count (small change in the paper skill) | CPU baselines done |
| H-4 | TOSCA reference-accuracy budget (what order the L0 reference can certify per level), CPU | — |
| H-5 | The winning arm of track E repeated on TOSCA | track E result |

## Risks

- **Fine-level cost is not measured.** The only estimate is "about 1 day on 4 GPUs for 20
  spheres at 435,200". Two models × two arithmetics at 1,740,800 may not fit the week;
  E-0 decides, and P4 limits the new arms.
- **The 1,740,800-vertex mesh** may not pass the isotropy gates or may take long to relax;
  fallback: report up to h_min/8 and say so.
- **float32**: in float32 only h_min/2 is informative about order; the float64-arithmetic
  runs carry step 3. The weights themselves were trained in float32.
- **FMM below first order**: the correction's guarantee does not hold with the present
  FMM unless E-3 finds a fixable cause.
- **V⁴ arms see almost one h**; an effect of the h-embedding is expected, if at all, in
  the uniform arms.
- **Unit spheres cannot separate h from curvature × h**; a gain may not transfer to TOSCA.
- Preemption: trainings run under the watchdog; a preempted chain restarts from scratch.

## Out of this round

SMAL / SMPL (blocked on licensed files); second-order base for the correction;
Huberman on the finer meshes; Huberman + correction; spheres of several radii (raised
with Eldad).

## Log

- 2026-11-30 — TOSCA log-ladder state checked; summary above.
- 2026-12-01 — 50 questions answered; council on the h-embedding (verdict: added to every
  token); plan written; waiting for approval.
- 2026-12-01 — plan APPROVED by the user. Execution started. Entries below are in
  the order they happened, all during the night of 2026-12-01 (by 03:25).
- H-3 (CPU part): TOSCA classical baselines launched (VTP / FMM / heat, 18 shapes ×
  16 levels, tmux `tosca_log_bl_{vtp,fmm,heat}` on gipdeep11–13). Source check: the baseline
  source row (row 52 → vertex 108 on cat8 level 16) equals the model evaluation's source.
- **E-1 done.** `ModelHandler(arith_dtype=)` + `run_eval_propagation.py --arith_dtype
  float64` (output dir suffix `_f64arith`; needs a `dtype: float64` dataset config) +
  `eval_checkpoint_fleet.py --arith_dtype`. Weights are upcast AFTER loading, so the float32
  values are kept exactly. 3 new tests, 7/7 pass (`geodesic_propagation/tests/test_dtype_inference.py`).
- **E-0 done (timing probe, sphere80, E0-V⁴).** ≈32 vertices/s per job, CPU-bound,
  same for both arithmetics; ≈350 MiB GPU and 1.7 GB RAM per job at V = 108,800. Per run:
  V = 27,200 ≈ 14 min, 108,800 ≈ 57 min, 435,200 ≈ 3.9 h, 1,740,800 ≈ 16 h (extrapolated).
  The whole E-2 grid is ≈170 job-hours, far below the plan's estimate.
- **First number for Eldad's step 3 (ONE sphere):** V = 27,200 (h_min/2), E0-V⁴:
  MAE 1.238e-5 in float32 and 1.237e-5 in float64 arithmetic, against 1.41e-5 at h_min
  (20-sphere mean). The slope flattens directly below the trained range and the inference
  arithmetic is not the cause. To be confirmed on all spheres (E-2 running).
- **E-3 done (FMM order).** `scripts/sphere_mesh/iso_log/haber/fmm_order_check.py`
  (doubling ladder, spheres 80–99, V = 217,600 → 14; output `fmm_order_check.json`). The FMM
  error is positive everywhere (over-estimate) and follows **0.093·h·ln(1/h) − 0.036·h**
  with rms log-residual 0.011 for h < 0.3 (a pure power law: 0.093; pure a·h: 0.48). Local
  slopes match 1 − 1/ln(1/h) (0.77 measured vs 0.78 at the finest pair). So the FMM is first
  order up to a logarithm; the measured "order 0.4–0.6" is that logarithm, not a defect.
  Consequence for Question 2: (u − u_FMM)/h is NOT bounded but grows only like ln(1/h):
  mean |u_C| 0.25 at h = 0.047, 0.41 at h = 0.008, ≈0.50 predicted at h_min/16; max |u_C|
  0.37 → 0.52. The mechanism (point-source singularity) is the textbook explanation and was
  not tested separately.
- two more GPU hosts opened: tmux `haber_host_gipdeep12` (job 126706) and
  `haber_host_gipdeep13` (job 126707), 1 GPU + 56 CPUs each, 5 days. Not under the watchdog.
- **E-2 launched** (`scripts/sphere_mesh/iso_log/haber/eval_fine.sh`): E0-V⁴ on
  gipdeep9 and E0-uniform on gipdeep12 at h_min/2 and h_min/4 (20 spheres), both models at
  h_min/8 (spheres 80–84) on gipdeep13; every fleet in float32 and in float64 arithmetic.
- **E-4 (in-between meshes) done:** `TrainData/Sphere/mesh_multilevel_iso_log_mid`,
  spheres 80–99 × V = 5533, 2425, 1063, 466, 204, 90, 39, 17; 20/20 validate PASS (worst edge
  CV 0.085, worst min angle 36.6°); exact ring maxima 22 / 43 / 71 ≤ the saved caps
  22 / 44 / 72. Their evaluation (both E0 models, float32) launched on gipdeep12.
- E-4 (h_min/16): generation of V = 1,740,800 for spheres 80–84 running (tmux
  `haber_gen_fine`, gipdeep11, 16 CPUs each) → `TrainData/Sphere/mesh_multilevel_iso_fine`.
- H-3 (CPU part) done: TOSCA classical baselines finished, 18/18 shapes for VTP,
  FMM and heat (cached under each level's `geodesic_baselines/`). Tables wait for H-3.
- **E-5 / E-7 code done** (all strictly opt-in; absent keys ⇒ unchanged):
  - Patch builder (`DataSets/utils/training_patches_helpers.py`): three new 1-column
    attributes. `fmm` = global FMM distance from the source, kept in the SAME frame as the
    label (shifted by `min_input`, scaled in both stages). `h_local` = mean incident-edge
    length, absolute, never normalised (the h-embedding input). `h_rel` = the same size in
    label units (the factor h of u = u_FMM + h·u_C). **Replaces P3**: the neighbour column
    holds u_FMM in the label frame, not relative to the target.
  - FMM source: `DataSets/utils/fmm_utils.py` (repo FMM; per-level cache `fmm_dvert.npz`,
    one row per stored source, atomic write).
  - Loader Stage 2 (`DataSets/gaussian_dataset.py`): `fmm`, `h_rel` divided by `max_dist`
    (neighbours and the point's own value); inverse in `_denormalize_results`.
  - Model (`models/GaussianPatchTransformer.py`, `models/utils.py`):
    `model.h_embedding: none | sinusoidal_log | linear` (`MeshSizeEmbedding`: centred ln h
    + 8 sin/cos pairs with wavelengths 12…96 in ln h → Linear–SiLU–Linear, last layer
    zero-initialised, one vector added to every token) and
    `model.formulation: full | fmm_correction` (head without Softplus outputs u_C; the
    prediction F + c·u_C is built INSIDE the model from the point's `fmm` and `h_rel`
    values, so trainer, loss, FM propagation and denormalisation are untouched; the
    encoder sees xyz, the neighbour's FMM value, u − u_FMM of the neighbour, and u).
    The stored aux columns never reach the encoder otherwise.
  - Inference: `GaussianInputBuilder.set_fmm_distances`, one global FMM solve per source
    in `run_eval_propagation.py`; `ModelHandler` takes the attribute list from the dataset
    config for these models; `--h_override` (frozen embedded h, output suffix `_hfix`).
  - Trainer: `training.init_from` (weights only, for the fine-tune previews).
  - Tests: `models/tests/test_haber_model.py` (7: default options are bit-identical to the
    baseline model; zero-init embedding is the identity; correction formula; float64),
    `geodesic_propagation/tests/test_haber_inference.py` (4: inference patch == training
    patch; the EXACT correction pushed through the model formula and the propagator's
    denormalisation returns u to 1e-12). 146 related existing tests still pass.
- configs: `scripts/sphere_mesh/iso_log/haber/make_hfmm_configs.py` →
  `DataSets/configs/sphere/mesh_multilevel_iso_log_{k4,uniform}_hfmm/`;
  `make_model_configs.py` → `models/configs/sphere/mesh_multilevel_iso_log_haber/` (arms
  hemb / hlin / corr / corr_hemb / hemb_ft, plus `base` = the old recipe on the new files,
  a control that is NOT scheduled).
- smoke part (sphere0, V = 166, uniform): on a compute node every shared column is
  **bit-identical** to the parent dataset's part, same row order. On the 8-CPU login node
  the generator uses 1 worker instead of 2 and draws other samples — generate on compute
  nodes only. New columns: h_rel == h_local / mesh mean edge exactly; mean u_C −0.073.
- **E-6 launched**: `haber/generate_hfmm_datasets.sh` (tmux `haber_gen_patches`,
  52 CPU slots; V⁴ first, then uniform). V⁴: 480/480 parts in ≈6 min, 0 errors,
  7,998,400 rows × 585 columns (37.4 GB) = the parent's row count.
- partial E-2 numbers (float32; in-between n = 5–7 of 20, fine n = 1):
  - E0-V⁴: the 8 unseen in-between resolutions lie on the trained curve; fitted order
    3.54 ± 0.08 over 24 resolutions. The slope already drops at the finest trained levels
    (local slope 0.99 between V = 5533 and 6800) and is 0.18 from h_min to h_min/2.
  - E0-uniform: fitted order 0.94 ± 0.15. At the coarsest UNSEEN resolutions the error is
    far above its trained neighbours (V = 17: 1.5e-2 against 4.6e-4 at V = 14 and 21;
    V = 39: 1.5e-3 against 4.7e-4 / 3.2e-4). Hypothesis, not yet tested: at such small V the
    relaxed point configuration is nearly unique, so "held-out" spheres repeat training
    meshes and the uniform model memorised them.
- Observation (not acted on): padding rows are random duplicates of real neighbours and
  enter the patch centre used for the Stage-2 scale (`normalize_from_center`), so the same
  vertex gets a slightly different `max_dist` on each call (0.2% in the unit test).
- **Finding — the three coarsest levels are not held out.** Congruence test (sorted
  pairwise dot products of the vertices, held-out sphere against every training sphere):
  at V = 14 / 21 / 32 the held-out spheres 80–99 are the same point configuration as a
  training sphere up to rotation (20/20, 19/20, 18/20 within 1e-3); from V = 48 up none is
  (0/20 at V = 48, 73, 166, 379). This confirms the hypothesis above for the uniform
  model (4.6e-4 at V = 14 and 21, 1.5e-2 at the unseen V = 17) and means that levels
  14–16 of the EXISTING paper tables do not measure generalisation for any learned
  method. Not changed in the paper output; to raise with the user.
- **E-4 (h_min/16) done:** `TrainData/Sphere/mesh_multilevel_iso_fine`, spheres 80–84 at
  V = 1,740,800: built at the first attempt (≈50 min each, 16 CPUs), min angle 34.3–35.4°,
  5/5 validate PASS.
- **E-6, V⁴ dataset:** `sphere_iso_log_mm_80_k4_hfmm` merged, 7,998,400 rows × 585.
  Compared part by part with the parent dataset: 365 parts identical in order, 112
  identical with the two generator chunks stored in the other order, 3 parts
  (sphere12 / 16 / 40, level 5) differ in 60 rows each — ONLY in which real neighbour was
  duplicated into the random padding slots (target, r1_min, visited neighbours and the
  set of real neighbours identical). 0 non-finite values. Correction label over the
  dataset: mean u_C −0.25 at h ≈ 0.046, max |u_C| 0.52. Gate passed in substance; the
  validator (`haber/validate_hfmm_dataset.py`) now counts padding-only rows separately.
- **Smoke tests before launch:** four 2-epoch trainings on a 14,720-row subset (base,
  corr_hemb, hemb_ft, hlin) and four inference runs (correction with floors; without
  floors in float64 arithmetic; h-embedding; frozen h) all ran end to end. The fine-tune
  arm starts from the E0 weights (51 tensors loaded) and gives 1.82e-3 on sphere80 at
  V = 379 after 2 epochs (E0: 1.74e-3 mean over 20 spheres).
- **INCIDENT 03:56–04:10 — disk quota on /home exceeded** (`OSError: [Errno 122] Disk
  quota exceeded`; there is no `quota` tool on the nodes, the limit is unknown). The new
  datasets added ≈150 GB at the peak (part files + merged files of both variants). Effects:
  the uniform merge failed; ALL ten evaluation fleets and their jobs died; the first launch
  of the five V⁴ chains died at start (`nohup` exit 125). Nothing was corrupted: 336
  evaluation results written until then load correctly, 60 unfinished ones rerun.
  Recovery: removed the failed merge output (30 GB) and the already-merged V⁴ part files
  (36 GB; list kept in `<dataset>/_parts_manifest.json`); new
  `haber/combine_consume_parts.py` merges the uniform dataset while deleting each part
  (no extra disk); fleets and chains relaunched. Permanent addition of this round ≈ 85 GB
  (two 37 GB datasets + 10 GB of 1.74M-vertex meshes); estimated headroom left ≈ 65 GB.
  **To tell the user.**
- 04:07–04:10 — **E-8 / E-9 (V⁴) launched** via `haber/train_and_eval_chain_haber.sh`:
  `hemb`, `corr`, `corr_hemb` on `haber_host_gipdeep11` (new host, job 128476, 60 CPUs);
  `hlin`, `hemb_ft` on `icml_host_r21` (gipdeep9). 18 data-loader workers each. Logs
  `…/_logs_icml_hosts/chain_haber_<name>.log`. Four GPUs are held (the account limit).
- 04:12 — E-2 fleets relaunched: E0-V⁴ h_min/2, /4 on gipdeep12; E0-uniform h_min/2, /4 on
  gipdeep13; both models at h_min/8 and the last in-between meshes on gipdeep9.
- 04:26 — **E-6 gate passed for both datasets** (`_validate_hfmm.json` in each dataset dir):
  uniform 1280/1280 parts identical to the parent (631 in order, 649 with the two chunks
  swapped), 7,988,240 rows, 0 mismatches; V⁴ 477 parts identical + 3 with padding-only
  differences (180 rows), 0 mismatches. 0 non-finite values in both. Correction label by
  resolution (uniform dataset): mean |u_C| falls from 0.25 at h ≈ 0.045 to 0.05 at h ≈ 0.5–1
  and u_C changes sign there; max |u_C| 0.50 (V⁴ dataset: 0.52).
- 04:28–04:30 — **E-8 / E-9 (uniform) launched**: `hemb`, `corr` on `haber_host_gipdeep12`;
  `corr_hemb`, `hemb_ft` on `haber_host_gipdeep13`. Nine chains now run on four GPUs.
- 04:47 — **Pace is slower than planned.** One GPU carries about one training at
  ≈10 min/epoch; three on one GPU (gipdeep11, GPU at 98%) take ≈20 min/epoch each. With
  nine trainings and the evaluation fleets on four GPUs the 150-epoch runs need ≈40–50 h
  (expected end ≈ 2026-12-03), the 30-epoch previews ≈8–10 h. The account limit of four
  GPUs is the bottleneck.
- Not started yet: E-10 (E0 at V = 1,740,800; meshes ready) — waits for free CPU / RAM on a
  host (each job ≈16 h, ≈27 GB RAM); E-11 (note; builder `haber/build_haber_note.py`
  written, figures use a validated colour set + distinct markers).
- The `base` arm (old recipe on the new files) is NOT launched: the data are bit-identical
  to the parent and the model with default options is bit-identical to the baseline model
  (unit test), so E0 remains the reference.

### Log — 2026-12-07 (session resumed after six days)

**State found.** All nine trainings finished on 2–3 December (150 epochs; previews 30).
Uniform chains complete. The four V⁴ chains (hemb, corr, corr_hemb, hlin) stopped inside
their fine-level fleets on 3 December: host on gipdeep9 hit its time limit (16:53), the
others were lost with their allocations. E0 fleets complete (in-between, h_min/2, /4 with
20 spheres, h_min/8 with 5, float32 + float64 arithmetic). E-10 (h_min/16) had not started.
The must-run chain `k4_none_ring4` finished on 4 December; its host `icml_host_r23`
(gipdeep7, job 129583) is idle and still holds one GPU — not touched.

**First results (MAE, held-out spheres, float32; `haber/collect_results.py`).**

| V⁴ allocation | h_min | h_min/2 | h_min/4 | h_min/8 | order in range (24 res.) | order, h_min and finer |
|---|---|---|---|---|---|---|
| E0 full solution | 1.41e-5 | 1.13e-5 | 8.98e-6 | 1.06e-5 | 3.54 ± 0.08 | 0.16 ± 0.10 |
| E1 + h-embedding | 1.54e-5 | 4.54e-5 | 2.19e-4 | open | 3.73 ± 0.12 | −1.92 ± 0.20 |
| E1L + linear h | 1.35e-5 | 3.66e-5 | 5.89e-5 | open | 3.68 ± 0.10 | −1.07 ± 0.22 |
| E1 fine-tune preview | 1.39e-5 | 9.2e-5 | 1.95e-4 | 2.83e-4 | 3.61 ± 0.09 | −1.41 ± 0.36 |
| E2 correction | 1.73e-4 | 1.88e-4 | 2.73e-4 | open | 2.36 ± 0.08 | −0.33 ± 0.12 |
| E3 correction + h-emb. | 2.38e-4 | 1.80e-3 | 8.91e-4 | open | 2.17 ± 0.20 | −0.95 ± 1.14 |

Uniform allocation: E0 7.53e-5 / 5.72e-5 / 5.44e-5 / 5.17e-5 (order 0.93 ± 0.15 in range);
E1 5.70e-5 / 6.40e-5 / 1.29e-4 / 2.13e-4; E3 2.37e-4 / 1.37e-3 / 1.01e-3 / 3.22e-4;
E2 7.79e-3 (see below). Float64 arithmetic with the same weights agrees with float32 to
about 1 % wherever both exist. Frozen h (h = h_min below the range) helps the h-embedding
arms but does not reach E0 (V⁴ fine-tune preview: 4.9e-5 / 5.2e-5 at h_min/2, /4).
E3-V⁴ has a spike at the in-between resolution V = 5,533 (4.0e-3) — not yet examined.

**Suspect arm diagnosed — uniform E2 (correction).** Per sphere the error is a constant
positive offset (bias = MAE, no correlation with distance), 2e-4 … 1.9e-2 depending on the
sphere. It is created in the first updates next to the source: with `--seed_mode none` the
first-ring vertices enter with their Euclidean value and are then re-predicted from one or
two known neighbours; this checkpoint overestimates there (+3 % on the nearest neighbour)
and the wavefront carries the offset. Test: `--seed_mode all_visited` (first ring fixed at
its Euclidean value) on spheres 80, 81, 84, 85, 86 at V = 6,800 gives 2.2–2.8e-4 on all
five (unseeded: 2.7e-4, 1.8e-2, 1.6e-2, 1.7e-2, 1.9e-2). So: a start-up failure of this
model, not an evaluation bug; the same code is clean for V⁴-E2 and uniform-E3 on the same
spheres. Seeded-protocol fleets launched for uniform E2 and uniform E0 (control), suffix
`_seeded`.

**User decisions (20 questions, 2026-12-07).**
1. Plateau below the range: run the one-step test and a float64-weights fine-tune; AFTER
   these checks train the V⁴ model on a wider range of h. The user's reading: "the model
   simply reached a numerical limit".
2. h-embedding: report + frozen-h evaluations on every h-embedding arm.
3. Correction: diagnose first (one-step test, u_C error per resolution).
4. Uniform correction arm: diagnose before reporting (done, above).
5. Wider ladder = the current 8M-row V⁴ dataset + 8M new rows on new log levels between
   V = 6,800 and 27,200, ∝ V⁴ among themselves.
6. Finish all open evaluations. 7. h_min/16: E0-V⁴ only. 8. Three GPUs for this round.
9. Note: first version after the checks, short (2–3 pages), four main arms per allocation
   (E0, E1, E2, E3; linear-h and the fine-tune preview in an appendix table).
10. Coarse levels V = 14 / 21 / 32: keep in the tables with a footnote, exclude from the
    order fits of learned methods.
11. One seed is stated; no repeats now. 12. The reply to Eldad was NOT sent yet (give the
    corrected FMM sentence). 13. **3.54 is the formal order; the behaviour below the range
    is a side note.** 14. Huberman track after the first note.
15. Disk: the user deleted datasets themselves (patch folder 1,472 → 1,253 GB, 37 → 24
    folders); I delete nothing except my own part files. 16. Commit on the current branch,
    no push (done: a15dd85). 17. CLAUDE.md files with the final report. 18. Paper output
    unchanged for now (only the coarse-level footnote).

**Launched 2026-12-07** (three new 1-GPU hosts, 5 days: tmux `haber2_host_gipdeep1` job
130618 [RTX 2080 Ti, 56 CPUs], `haber2_host_gipdeep9` job 130619 [A40, 56 CPUs],
`haber2_host_gipdeep6` job 130620 [GTX 1080 Ti, 24 CPUs]; not under a watchdog):
- gipdeep9: the V⁴ chains hemb, corr, hlin resumed with `--skip_train`
  (`chain_haber_<name>.resume.log`); gipdeep6: corr_hemb.
- gipdeep1: E-10, E0-V⁴ at V = 1,740,800, spheres 80–84, float32 + float64 arithmetic.
- New diagnostic `run_eval_propagation.py --oracle_inputs` (ONE-STEP test: points accepted
  in exact order, every update sees the exact distances of its visited neighbours; the
  saved values are the single-update predictions; suffix `_onestep`) and `--out_suffix`.
  Launcher `haber/run_diagnostics.sh --mode onestep|seeded|hfix8`. Running: one-step for
  E0-V⁴ and E2-V⁴ (gipdeep1), seeded for uniform E2 + uniform E0 (gipdeep6).
  First value: E0-V⁴, sphere80, V = 6,800: one-step MAE 5.4e-6 against 1.5e-5 propagated.
- Float64-weights test: `sphere_iso_log_mm_80_k4_ft64_ring4` (full float64 network) and
  its control `…_ft32_ring4` (identical, float32), both 10 epochs from the E0 weights at
  lr 1e-5 on E0's own dataset, then the full evaluation chain (gipdeep9).
- **Wider ladder, geometry done (2026-12-07):** `TrainData/Sphere/mesh_multilevel_iso_log_wide`,
  100 spheres × V = 27,200 / 19,233 / 13,600 / 9,617 (ratio √2), iso_force_rand, dvert
  float64; build 100/100 without retries, validation 100/100 PASS (min angle ≥ 34.8°).
  EXACT ring maxima on the new levels: 7 / 23 / 44 / **74** (rings 1–4). The saved ring-4
  cap stays **72** (model sequence length and geo-PE factor depend on it; inference of E0
  on the fine meshes already uses it), so the rare ring-4 neighbourhoods with 73–74
  vertices are cut to their 72 closest at generation — a deviation from the "saved cap =
  absolute maximum, 0 culling" convention of the parent datasets, accepted and recorded.
- **Wider ladder, configs written** (`haber/make_wide_configs.py`):
  `DataSets/configs/sphere/mesh_multilevel_iso_log_k4_wide_hfmm/` — new rows only:
  8,000,000 rows ∝ V⁴ among the four levels (75.3 % / 18.8 % / 4.7 % / 1.2 %; 320 jobs);
  `combined_…_k4_wideall_hfmm.yaml` = training config with two data sources (the current
  k4_hfmm rows + the new rows, 16M); model config
  `…_k4_wideall_hfmm_base_ring4.yaml` = the E0 recipe (`base` arm: no h-embedding, full
  solution). The new rows carry the fmm / h columns so that h-embedding or correction arms
  could be trained on the wide ladder later without regeneration. Patch generation and
  training wait for the checks (user decision 1); dry run of the launcher OK.
- **Float64-weights test started (2026-12-07 16:27, gipdeep9, A40 shared with evaluations):**
  both runs loaded the E0 weights (51 tensors). Speed: `ft32` 8.5 it/s ≈ 25 min/epoch
  (10 epochs ≈ 4 h); `ft64` 1.08 s/it ≈ 3.7 h/epoch (10 epochs ≈ 37 h; 9× slower). A
  checkpoint is saved every epoch, so an intermediate `ft64` epoch can be evaluated
  against the same `ft32` epoch before the run ends.

### Log — 2026-12-14 (session resumed after a week; nothing was running)

**State found.** All three `haber2_host_*` allocations were lost on 8–9 December (seeded
fleets ended with "Stale file handle" on 8 December; the allocations then ended). Finished
before that: both one-step fleets, h_min/16 for E0-V⁴ (5/5, float32 + float64 arithmetic),
the seeded fleets on the trained levels and h_min/2, /4, the E3-V⁴ chain, the `ft32`
training (10 epochs). Interrupted: chains of E1 / E1L / E2 (V⁴) inside their fine sets
(h_min/8 missing), `ft32` evaluation (15 / 11 of 20 spheres at h_min/2, /4), `ft64` training
at epoch 8 of 10 (best checkpoint = epoch 1, never propagated).

**New results.**
- E0-V⁴ at h_min/16 (V = 1,740,800, 5 spheres): 1.215e-5 float32, 1.214e-5 float64
  arithmetic. Series h_min … h_min/16: 1.41e-5, 1.13e-5, 8.98e-6, 1.06e-5, 1.22e-5; order
  0.05 ± 0.08.
- One-step test, E0-V⁴: order 3.59 ± 0.09 inside the range, 0.86 ± 0.03 below it (5.22e-6,
  2.98e-6, 1.59e-6 at h_min, /2, /4; the last on 5 spheres). Single-update error / h:
  1.12e-4, 1.28e-4, 1.37e-4. Ratio propagated / single update: 2.7, 3.8, 5.6.
- One-step test, E2-V⁴: 2.21e-5 at h_min, order 3.00 ± 0.12 inside the range, 0.47 ± 0.12
  below; ratio propagated / single update 7.8 at h_min.
- Seeded protocol (uniform): E2 2.61e-4 / 1.87e-4 / 1.89e-4 at h_min, /2, /4; E0 6.22e-5 /
  5.02e-5 / 4.93e-5 (standard protocol: 7.53e-5 / 5.72e-5 / 5.44e-5).
- Frozen h is not a fix: E1-V⁴ 2.00e-4 at h_min/2 (unfrozen 4.54e-5), E1L-V⁴ 2.04e-4; only
  the fine-tune preview improves (4.86e-5 vs 9.22e-5).
- Float64-weights test: best validation MAE 3.1e-5 (`ft32`, 10 epochs), 3.2e-5 (`ft64`,
  7 epochs), E0 3.0e-5. `ft32` propagated: 1.53e-5 at h_min, 1.21e-5 at h_min/2 (n = 15).
- Order fits: the collector's "24 resolutions" includes V = 14 … 39. Without V < 48
  (19 resolutions): E0-V⁴ 3.70 ± 0.07, E2-V⁴ 2.69 ± 0.07, E0-uniform 0.69 ± 0.03.

**Report (user request 2026-12-14).** `haber/build_haber_report.py` + template →
`report_presentation/haber_report_2026-12-14/report.html` (+ `results.json`), published as
a private artifact: https://claude.ai/artifact/8eS9drMdhuFfemSJ3ycHR9. Charts follow the
`dataviz` skill (validated palette, hover, table views). The user said "the new skill";
I took that as dataviz + artifact page, not `geodesic-paper-report`.

**Handoff for the next session:** `plans/handoff_haber_round_2026-12-14.md`.

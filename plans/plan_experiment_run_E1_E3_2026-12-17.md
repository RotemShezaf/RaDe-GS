# Plan: `geodesic-experiment-run` skill + experiments E1–E3 of the ICML experiment plan — 2026-12-17

Status: **DONE** 2026-12-21 (approved by the user 2026-12-17: "Approve all"). Final report: [report_experiment_run_E1_E3_2026-12-17.md](report_experiment_run_E1_E3_2026-12-17.md).
Source: [experiment_plan.tex](../report_presentation/experiments_report_2026-11-24/experiment_plan.tex)
(hand-written, 15 December; not edited by this plan — decision 19).
Context: [handoff_haber_round_2026-12-14.md](handoff_haber_round_2026-12-14.md),
[plan_haber_h_embedding_correction_2026-12-01.md](plan_haber_h_embedding_correction_2026-12-01.md),
[EXPERIMENTS.md](../scripts/sphere_mesh/iso_log/EXPERIMENTS.md).

## Request

User, 2026-12-17: run steps E1–E3 of `experiment_plan.tex`; before that, use the same file
to create an experiment-run skill like the experiment-report one; ask 20 questions before
starting; follow the plan policy and the questions policy.

## Where things stand (checked on the server, 2026-12-17)

`experiment_plan.tex` was written without the server. The Haber round (1–14 December)
already ran an earlier form of E1–E3, so each experiment is "reuse + gaps", not a new start.

| | Exists | Missing (this plan) |
|---|---|---|
| **E1** | Our V⁴ model at h_min/2, /4, /8, /16 on full spheres (20 / 20 / 5 / 5 spheres): 1.13e-5, 8.98e-6, 1.06e-5, 1.22e-5 (h_min: 1.41e-5); order below the range 0.05 ± 0.08. Same weights in float64 arithmetic: equal to <1 %. One-step test: 0.86 ± 0.03 below the range. | In-between doubling levels V = 13,600 / 54,400 / 217,600; caps at h_min/16 and h_min/32; MAE without the 2-ring of the source; 3-level window fits. |
| **E2** | `model.h_embedding` (sinusoidal log h, h = local mean edge at the target). Trained with exact V⁴ and with uniform: equal inside the range, worse below it. | (a) V⁴ with a 1 % floor; (b) the same with the h-embedding; (c) uniform sampling with loss weight h⁻⁴. |
| **E3** | `model.formulation: fmm_correction`, u_C unbounded: 1.73e-4 at h_min (12× the full solution), order 2.36. | (a) u_C bounded; (b) additive factorization. |

**Notes of the .tex answered by the server**

| Note | What the server says |
|---|---|
| A2 | The log-ladder V⁴ model WAS evaluated on the doubling ladder at V = 27,200 / 108,800 / 435,200 and on a new 1,740,800 level. Not on 13,600 / 54,400 / 217,600. |
| A3 | A full sphere at h_min/16 exists (`mesh_multilevel_iso_fine`, spheres 80–84). Measured evaluation time, 5 spheres side by side on one A40: V = 435,200 → 18 h; V = 1,740,800 → 43 h; V = 27,200 + 108,800 (40 meshes) → 8 h. |
| A5 | The h input exists as an opt-in (`h_embedding`), added on 1 December; the models of the 24 November report do not use it. Arms (a) and (b) of E2 do not swap. |
| A9 | The float64-arithmetic check is done (equal to <1 %). |
| A11 | GPU types: A40 (gipdeep9, 11), L40S (12–14), A6000 (8, 10), 3090 (7), 2080ti (1), 1080ti (6). Account limit 4 GPUs. Free on 17 December: gipdeep9 ×3, gipdeep7 ×7, gipdeep6 ×4, gipdeep1 ×2. |
| B0 | The h→0 test below the range was run for our V⁴ and uniform models (not for the baseline). |
| B2 | The plateau is confirmed down to h_min/16; it is not round-off of the update. |

## Decisions (20 questions, AskUserQuestion, 2026-12-17)

| # | Decision |
|---|---|
| 1 | Plan file + **wait for approval** before building or launching. |
| 2 | The skill is modelled on `geodesic-paper-report` (one registry, stages, `--dry_run`, a status step, tests, rules with reasons). |
| 3 | Skill scope: full lifecycle — status → prepare → launch → monitor / resume → collect. |
| 4 | Installed in `~/.claude/skills/`. |
| 5 | New registry covering E1–E6: E1–E3 defined now, E4–E6 as stubs. |
| 6 | The skill may start GPU jobs: approval of this plan covers the launches listed here, within the GPU cap; anything else is asked first. |
| 7 | E1 reuses the existing evaluations; only gaps use GPUs; new metrics are computed from the stored per-vertex files. |
| 8 | E1 gaps to run: **in-between doubling levels** and **spherical caps**. NOT now: Huberman baseline on fine levels, planar-patch test. (User: "I will let you know if I think of something".) |
| 9 | Caps: **both** — h_min/16 (checked against the existing full sphere) and h_min/32. |
| 10 | Spheres on the in-between levels: 20 at V = 13,600 and 54,400, 5 at 217,600. |
| 11 | New models of E2 / E3 are evaluated down to h_min/8; h_min/16 and the caps only for a model whose error still falls at h_min/8. |
| 12 | h for the embedding: the **existing** definition on spheres; the definition of the .tex (patch mean edge / shape diameter) on TOSCA, if there is time. |
| 13 | E2: all three trainings (a), (b), (c). |
| 14 | E2 (a), (b) data: **mix of the existing datasets** through a fixed, seeded row list; no generation. |
| 15 | E2 (c): weights with dataset mean 1; the weighted loss is accumulated in float64. |
| 16 | E3 (a): smooth bound u_C = C·tanh(raw / C), C = 1.5 × the largest \|u_C\| of the training data. |
| 17 | E3 (b): u₁ in, u₁ out; the Euclidean term is added back after the network. |
| 18 | Up to **4 GPUs**. |
| 19 | `experiment_plan.tex` is not edited; the verified facts are the table above. |
| 20 | Results: `results.json` + the E1 figure + a short LaTeX note (PDF). Nothing pushed or sent. |

Decisions taken by me while writing (to confirm at approval):

| # | Decision | Why |
|---|---|---|
| P1 | Skill name `geodesic-experiment-run`; registry `scripts/sphere_mesh/iso_log/experiment_plan.yaml` | same naming as the two report skills; the registry sits beside `EXPERIMENTS.md` |
| P2 | The skill wraps the existing launchers (`eval_checkpoint_fleet.py`, `haber/eval_fine.sh`, the train-and-eval chains, `haber/collect_results.py`); it does not re-implement them | one tested path for training and evaluation |
| P3 | New run names: `…_k4f1_hfmm_base_ring4` (E2a), `…_k4f1_hfmm_hemb_ring4` (E2b), `…_uniform_hfmm_w4_ring4` (E2c), `…_k4_hfmm_corrb_ring4` (E3a), `…_k4_hfmm_addfac_ring4` (E3b); configs / checkpoints / results under `…/mesh_multilevel_iso_log_plan/` | "E1–E3" of the Haber round were arm names; a new folder keeps the two rounds apart |
| P4 | Floor mix = exactly 8,000,000 rows: levels 4–16 get 80,000 rows each (1 %; 1,000 per training sphere) drawn from the uniform dataset; levels 1–3 keep the V⁴ proportions and are drawn from the V⁴ dataset (6,960,000 rows, 87.6 % of what it holds) | at V⁴ only levels 1–3 are above 1 % (80.8 / 15.5 / 3.0 %) |
| P5 | E2 (c) weight = V² of the level (= h⁻⁴), one value per level, from a side-car weight file built from the part manifest; best checkpoint chosen by the weighted validation loss | exactly the loss that the V² allocation samples; the V² model chooses its checkpoint on V²-allocated validation data |
| P6 | The Euclidean distance to the source (E3b) is a side-car column file (about 5 GB) built with the generation seeds and checked row by row against the stored labels on one part before the full build | no second 35 GB dataset |
| P7 | In-between levels and caps run in float32 only | float64 arithmetic agreed to <1 % at every neighbouring level |
| P8 | Three cap sets, 5 each: (i) a cap CUT from the existing 1.74M spheres (same vertices: tests the truncation alone); (ii) a GENERATED cap at h_min/16 (tests the generator); (iii) a generated cap at h_min/32 | separates "the cap changes the answer" from "the new mesher changes the answer" |
| P9 | Hosts: gipdeep9 (A40) first, then gipdeep7 (3090), as free at launch; shared 1-GPU hosts as in the earlier rounds | A40 is the measured reference for 14 h per training |
| P10 | Open items of the Haber handoff (h_min/8 for its h-embedding and correction arms, float64 checkpoint propagation, wider-ladder training) are listed in the registry as `inherited: not scheduled` | not part of E1–E3; you decide later |
| P11 | E3 (c) (u_poly + h²·u_C) is not run now | the .tex says "if time is left" |
| P12 | Commit only when asked; never push | standing decision |

## Part 1 — the skill `geodesic-experiment-run`

```
~/.claude/skills/geodesic-experiment-run/
  SKILL.md                     when to use, stages, rules with their reasons
  scripts/exp_run.py           CLI: --stage status|prepare|launch|monitor|collect  --only E1,E2a  --dry_run  --registry PATH
  scripts/exp_registry.py      load + validate the registry
  scripts/exp_status.py        what exists / is running / is pending, per experiment item
  scripts/exp_hosts.py         free nodes, open or reuse GPU hosts, GPU cap
  scripts/exp_collect.py       metrics, window orders, results.json, E1 figure
  tests/test_experiment_run.py
```

Registry (`experiment_plan.yaml`), one entry per experiment item:
`id`, `question` (from the .tex), `kind` (eval | train | mesh | data), `model` / `config`,
`mesh_root`, `levels`, `shapes`, `depends_on`, `expected_results` (count), `approved`
(true only for items covered by an approved plan), `gpu_hours` (estimate), and global
`max_gpus: 4`, `trained_range`, `h_min`.

| Stage | What it does |
|---|---|
| `status` | Reads `squeue`, tmux hosts, checkpoints and result trees; prints one line per item: done n/N, running, pending, blocked by. Writes nothing. |
| `prepare` | Generates configs, row lists, side-car files, meshes (CPU, on compute nodes); disk headroom test before any large write; validations. |
| `launch` | Opens or reuses hosts within `max_gpus`; starts chains with `nohup` inside the hosts; only items with `approved: true`. `--dry_run` prints the commands. |
| `monitor` | Detects lost hosts and dead chains, restarts with `--skip_existing` / `--resume`; reports progress and any suspicious number. |
| `collect` | MAE, L∞, MAE without the 2-ring, 3-level window orders, in-range and below-range fits (± standard error) → `results.json`, figure, note. |

Rules written into the skill (each with its reason): check `squeue` first; never exceed
`max_gpus`; never launch an item that is not approved; never edit a script that a running
fleet uses; patch generation on compute nodes only; `--extra="--flag"` with `=`; stop and
report on suspicious data (Suspicious Data Policy); a cell needs every expected sphere.

Acceptance: `status` on the registry reproduces the table "Where things stand"; `launch
--dry_run` prints the E1 commands below; unit tests pass.

## Part 2 — experiments

### E1 — h → 0 below the trained range (evaluation only)

Model: `sphere_iso_log_mm_80_k4_geo_ring4` (ours, V⁴, trained range h ∈ [0.0465, 0.13]).

| Step | What | Cost |
|---|---|---|
| E1-1 | Evaluate on `mesh_multilevel_iso` levels 6, 4 (V = 13,600 / 54,400; spheres 80–99) and level 2 (217,600; spheres 80–84) | about 12 GPU-hours |
| E1-2 | Cap generator `GenerateData/sphere_mesh/create_sphere_cap.py` (+ tests): force relaxation inside a cap of geodesic radius 0.505 (1/16 of the area) and 0.2507 (1/64), about 108,800 vertices each; the sphere quality gates (edge CV < 10 %, min angle ≥ 25°) on the interior; analytic distances in float64; source = vertex nearest to the cap centre. Cut caps from `mesh_multilevel_iso_fine`. Data: `TrainData/Sphere/mesh_caps_iso/` | CPU |
| E1-3 | Evaluate the three cap sets (5 each). Read-out on vertices at least 4 rings from the border. Check: the cut cap must equal the full sphere on those vertices up to round-off; the generated h_min/16 cap must agree with the full sphere within the sphere-to-sphere spread | about 10 GPU-hours |
| E1-4 | Collect: MAE, L∞, MAE without the 2-ring of the source; orders on windows of three levels inside the range and the same fit below it; for the cap points, the full-sphere errors restricted to the same distance from the source | CPU |
| E1-5 | Figure (log-log error against h, trained range shaded, cap points marked) + note | CPU |

The ladder below h_min then has 8 points: 0.0329, 0.0233, 0.0164, 0.0116, 0.0082, 0.0058,
0.0029 (full sphere and caps), 0.00145 (cap).

### E2 — h-embedding and weighted loss (3 trainings)

All: 2-layer ring-4 transformer, 572k parameters, 150 epochs, seed 42, the recipe of the
reference model.

| Arm | Data | New code (opt-in; absent key ⇒ unchanged) |
|---|---|---|
| (a) V⁴ + 1 % floor, no h | row lists over the V⁴ and uniform datasets (P4) | dataset key `row_subset` (a row-index file per data source) |
| (b) the same + h-embedding | same rows | none (`h_embedding: sinusoidal_log` exists) |
| (c) uniform + weight h⁻⁴ | the uniform dataset | `training.loss_weight_file`; weighted loss in float64; weighted validation loss |

Checks before launch: row counts per level equal P4 exactly; the same rows in (a) and (b);
weight file has mean 1 and one value per level; a training with all weights 1 reproduces
the unweighted loss to round-off.

Read-out: (b) against (a) in accuracy, in order, on the coarse levels (V ≤ 48) and on the
E1 ladder; (c) against the existing V² model (the equivalence of note B1); the existing
uniform, V¹, V², V⁴ models are the other arm.

### E3 — correction instead of the full solution (2 trainings)

| Arm | Data | New code (opt-in) |
|---|---|---|
| (a) u = u_FMM + h·C·tanh(raw / C) | the V⁴ dataset with FMM columns (exists) | `model.uc_bound: C`; C = 1.5 × 0.522 = 0.78 (largest \|u_C\| of the 7,998,400 training rows, from `_validate_hfmm.json`) |
| (b) u = ‖x − x₀‖ + u₁, u₁ in and out | the V⁴ dataset + side-car column (P6) | `formulation: additive_factorization` in the model, the dataset loader and the fast-marching inference (the Euclidean term is computed from the vertex and source positions) |

Both are evaluated with the floors and without them, as the earlier correction arm.
Success is judged on the error inside the range and on the slope on the E1 ladder.

Expectation, stated before the runs: inside the trained range \|u_C\| stays below about
0.5, so the bound of (a) is rarely active there and (a) should be close to the unbounded
arm (1.73e-4 at h_min); any gain should appear below the range.

### Evaluation of the five new models

Trained 16 levels + 8 in-between resolutions + doubling levels V = 13,600 … 435,200
(decision 11). Float32; float64 arithmetic on V = 27,200 and 108,800 only.

## Compute and schedule

| Item | GPU-hours (estimate) |
|---|---|
| E1 gaps (in-between levels, caps) | 22 |
| 5 trainings × 14 h | 70 |
| Evaluation of 5 new models to h_min/8 | about 110 |
| **Total** | **about 200** (the .tex budgets 170 for E1–E3) |

From approval, with 4 GPUs:

- **Day 0:** skill + registry + `status`; E1-1 starts (needs no new code); cap generator;
  code + tests for E2 / E3.
- **Day 1:** launch E2 (a), (b), (c) and E3 (a); E3 (b) when its side-car file is verified;
  cap evaluations.
- **Days 2–3:** trainings end; evaluation chains; **E1 figure + note by 21 December**.
- **Days 4–5:** h_min/8 for the new models; collect; final report of this plan.

## Risks

- **Hosts die** (5-day limit, preemption, the NFS failure of 8 December). The `monitor`
  stage restarts; every fleet is resumable.
- **Disk quota.** No new dataset is generated; new files: side-car column (about 5 GB),
  row lists and weights (< 1 GB), cap meshes (< 2 GB). Headroom is tested first.
- **Floor rows come from the uniform dataset**, so (a) / (b) share examples with the
  uniform model; stated in the note.
- **Weighted loss with uniform sampling is noisy**: a batch of 512 holds about 32 examples
  of the finest level, which carry about half of the loss. If (c) does not reproduce the
  V² model, that is the result of note B1, not a failure of the run.
- **Cap border.** If the cut cap does not reproduce the full sphere away from the border,
  the cap points are not used and this is reported before the h_min/32 run.
- **Shared GPUs slow the trainings** when evaluations run beside them (seen in the
  earlier rounds); the 21 December date covers E1 only.

## Out of this round

Huberman baseline below the range; planar-patch test; E3 (c); the patch-mean-edge
definition of h (TOSCA, if time); E4–E6; the open items of the Haber handoff (P10).

## At the end

Final report `plans/report_experiment_run_E1_E3_2026-12-17.md`; rows in `EXPERIMENTS.md`;
ask whether the CLAUDE.md files and READMEs should be updated.

## Log

- 2026-12-17: server state checked, 20 questions answered, plan written.
- 2026-12-17: **approved in full** (skill, E1 evaluations, the five trainings of E2 and E3 with their evaluations).
- 2026-12-17, evening — **skill built**: `~/.claude/skills/geodesic-experiment-run/` (SKILL.md,
  `scripts/exp_{run,registry,status,hosts,collect,figures}.py`, 11 unit tests pass); registry
  `scripts/sphere_mesh/iso_log/experiment_plan.yaml` (E1–E3 defined, E1x conditional and not
  approved, E4–E6 stubs, figures, not-scheduled list). `status` reproduces the table above
  (reused E1 ladder: 580/580 results). The skill-creator benchmark loop (runs with and without
  the skill) was not run: the design was agreed in the 20 questions and the first real use is
  this plan.
- 2026-12-17 21:47 — **E1-1 launched through the skill**: hosts `plan_host_A` (job 135205) and
  `plan_host_B` (job 135206), both gipdeep9 (A40), 34 CPUs each. `E1.mid` = V = 13,600 and
  54,400 × spheres 80–99; `E1.mid217` = V = 217,600 × spheres 80–84. 2 of 4 GPUs held.
- 2026-12-17 — two background workers: (A) cap meshes (E1-2), (B) code and data preparation
  for E2 / E3. Neither starts GPU jobs or commits.
- 2026-12-17 — **collect stage checked against the Haber round**: MAE 1.407e-5 / 1.134e-5 /
  8.98e-6 / 1.056e-5 / 1.215e-5 at h_min … h_min/16 and order below the range 0.05 ± 0.08 are
  reproduced exactly. In-range fits: 3.50 ± 0.16 on the six levels that received V⁴ examples
  (windows of three: 3.56, 3.84, 3.94, 2.74); 3.52 ± 0.08 on all 24 resolutions (the Haber
  collector printed 3.54 ± 0.08 — difference not traced yet).
- 2026-12-17 — **Finding (existing results, read out by distance from the source; one seed).**
  Below the trained range the reference model is short by a fixed amount per unit of
  distance. Slope of (prediction − truth) against distance, fitted on d ∈ [0.5, 2.9]:
  −3.9e-6, −7.7e-6, −8.7e-6, −9.1e-6, −9.2e-6 per unit at h_min, /2, /4, /8, /16 — it stops
  changing. A bias of 9.2e-6 per unit, averaged over a sphere (mean distance π/2), gives
  1.4e-5: the plateau. Near the source the error still falls: restricted to distance ≤ 0.486
  the MAE is 1.69e-5, 1.43e-5, 6.97e-6, 3.19e-6, 1.85e-6 (order 0.86 ± 0.09). This is the
  mechanism proposed in note B2 of the .tex (a systematic part adds up to d·ε₀, independent of
  h), measured: ε₀ ≈ 9e-6. Consequence for the caps: a cap sees only short distances, so its
  point continues the restricted curve, not the all-vertex curve; the figure draws it that way
  (`fig_e1_below_range`), and `fig_e1_error_profile` shows the straight lines.
- 2026-12-17 — the 3.54 / 3.52 difference is traced and removed: the Haber collector averaged
  over the non-source vertices (the eval CSV has no row for the source), the new one had
  included the source with error 0 (visible only at V = 14). The new collector now follows
  the earlier rule; it prints 3.54 ± 0.08 on the 24 resolutions. Fits and figures use complete
  rows only; `collect` also writes `numbers.tex`, `tab_e1_ladder.tex`, `tab_e1_bias.tex`.
- 2026-12-17 22:30 — **cap meshes built (worker A)**: `TrainData/Sphere/mesh_caps_iso_{cut16,gen16,gen32}`,
  5 caps each, validation 5/5 per set (generator `GenerateData/sphere_mesh/create_sphere_cap.py`,
  14 tests; rebuild `scripts/sphere_mesh/iso_log/plan/build_caps.sh`, about 6 min of CPU jobs).
  About 108,800 vertices per cap; h = 0.00291 (cut and generated, 1/16 of the area) and
  0.00146 (1/64); interior edge CV 0.074, interior min angle ≥ 35.8°; read-out radius 0.486
  and 0.241, every read-out vertex at least 5 rings from the border (checked by BFS; the
  inequality 4·h_max < 6·h_mean fails on 9 of 10 generated caps because border edges are
  longer, so the BFS is the guarantee).
- **Open-mesh check (V = 6800, one sphere, CPU):** the evaluation accepts an open mesh. With
  the padding rows fixed per patch, cap and full sphere agree to 6e-8 on every vertex 4 or
  more rings from the border: the border has no effect inside the read-out region.
- **Surprise: the evaluation is not deterministic.** `DataSets/utils/training_patches_helpers.py:1618`
  pads each patch with randomly chosen duplicate rows (global numpy generator); the padding
  changes the per-patch scale. Three runs of the same sphere and source give MAE 1.51e-5,
  1.64e-5, 1.46e-5 at V = 6800, and differ from each other by about 1e-5 per vertex. This is
  as large as the model error at h_min. Consequences: (1) a cut cap is compared with its
  sphere in the mean over the read-out region, not vertex by vertex; (2) every stored number
  carries this spread (about ±10 % on one 6800-vertex sphere; the 20-sphere mean averages
  it); (3) NOT tested: whether the padding contributes to the bias per unit distance. The
  pipeline is unchanged — making the padding deterministic would change every stored number
  and is the user's decision.
- 2026-12-17 22:31 — `E1.caps` launched on a third host: `plan_host_C` (job 135269, gipdeep7,
  RTX 3090; gipdeep9 had no CPUs left). Registry: `E1.caps` host A → C. 3 of 4 GPUs held.
- 2026-12-17 22:35 — **E2 / E3 code and data ready (worker B)**; checked before launch: 42 new
  tests pass (`DataSets/tests/test_row_subset_sidecar.py` 17, `models/tests/test_plan_e2_e3.py`
  19, `geodesic_propagation/tests/test_additive_factorization_inference.py` 6); the old known
  failures of the three folders are unchanged; a synthetic workload gives bit-identical outputs
  with the new keys absent. New opt-in keys: `row_subset` and `sidecar_columns` (dataset
  config, per data source), attribute `src_euclid`, `training.loss_weight_file` +
  `loss_weight_selection`, `model.uc_bound`, `model.formulation: additive_factorization`.
  Scripts + README: `scripts/sphere_mesh/iso_log/plan/`.
  - **Floor mix (E2a/b)**: exactly 8,000,000 rows — level 1: 5,663,040 (70.79 %), level 2:
    1,088,000 (13.60 %), level 3: 208,960 (2.61 %) from the V⁴ dataset; levels 4–16: 80,000
    each (1.00 %) from the uniform dataset. Manifest row ranges verified on the data (1,280
    parts, difference 0). Same rows for (a) and (b).
  - **Weights (E2c)**: 7,988,240 weights, mean 1, one value per level, max/min 2.36e5; level 1
    weighs 8.99 and carries 56 % of the loss.
  - **Bound (E3a)**: C = 0.7834 (u_C is dimensionless; no frame conversion).
  - **Euclidean term (E3b)**: stored relative to the target, e(neighbour) − e(target). Not
    derivable at load time, so a side-car file was built (4.67 GB after a headroom test):
    7,998,400 of 7,998,400 rows identified from mesh and ground truth (labels reproduced with
    residual 0; chord against 2·sin(d/2) < 1.1e-14); a regeneration through the patch generator
    reproduces the stored columns and the side-car bit for bit (220 rows). At inference the
    term is computed from vertex and source positions; more than one source is refused.
  - **Deviations from this plan:** (1) P5 — E2c selects its checkpoint by the WEIGHTED
    validation MAE, not the weighted loss: the trainer selects by MAE for every model, so this
    is what the V² model's own selection measures (`loss_weight_selection: weighted_loss`
    switches it). (2) No full fast-marching run with an oracle network; the factorization is
    tested per point through the real input builder and denormalization (to 1e-12).
    (3) `get_data_sources` dropped unknown per-source keys; fixed, otherwise the row lists
    would have been ignored silently.
  - Memory: a training holds about 75 GB (88 GB for E3b). Both nodes have enough (about 450 GB
    and 490 GB available).
- 2026-12-17 22:38–22:43 — **all five trainings launched through the skill**, each with its
  evaluation chained behind it. Hosts: A (gipdeep9) E2a, then E2c queued behind it; B
  (gipdeep9) E2b; C (gipdeep7) E3a, beside the cap evaluation; D (gipdeep7, job 135272, new)
  E3b. 4 of 4 GPUs held. Registry change: five trainings on four GPUs — E2c is queued behind
  E2a instead of two trainings sharing one host (trainings are CPU-bound).
- **Training speed, measured:** E3a and E3b run at about 15 iterations/s = 14 min per epoch
  (12,498 iterations), so 150 epochs take about 35 hours unless early stopping ends them
  (patience 30). The 14 hours of the .tex do not hold for these datasets on shared hosts.
  Expected: trainings end around 19 December midday, E2c a day and a half later; evaluations
  to h_min/8 follow each training (about a day each). The E1 figure date is not affected.
- 2026-12-18 00:04 — E2a and E2b reached epoch 1 (the data load from NFS took about 80
  minutes). An earlier watcher line "HOST GONE" was a false alarm of my own check (it looked
  for the word RUNNING where `squeue` prints R); all four hosts were running throughout.
- 2026-12-18 — **E1 in-between levels complete** (E1.mid 40/40, E1.mid217 5/5, 0 failed) and
  the five **cut caps** done (E1.caps 5/15; the ten generated caps still run on host C).
  - MAE over all vertices, h = 0.0465 → 0.0029: 1.41e-5, 1.33e-5, 1.13e-5, 9.30e-6, 8.98e-6,
    9.82e-6, 1.06e-5, 1.21e-5. Order below the range 0.07 ± 0.07 (8 resolutions); inside the
    range 3.50 ± 0.16.
  - **Cut cap against its full sphere** (h_min/16, d ≤ 0.486): 1.84e-6 against 1.85e-6.
    An open mesh stands in for the sphere.
  - **The signed error below the range is a line c + a·d** in the distance d from the
    source. Slope a: −3.88e-6 at h_min, settling at −9.20e-6 per unit (−9.19e-6 in float64
    arithmetic). Offset c > 0, falling with order 0.84 ± 0.04. At the finest level the mean
    of |c + a·d| over the sphere is 1.21e-5 = the measured MAE (ratio 0.99); at h_min it is
    only 17 % of the MAE (the rest is the part that still converges). Limit as c → 0:
    |a|·π/2 = 1.45e-5, which is why the all-vertex MAE rises slightly from h = 0.0116 on.
  - Collector changes: caps of one set are one row; caps left out of the ladder table (in the
    bias table instead); new row fields `bias_offset`, `mae_of_bias_line`; new order
    `below_range_bias_offset`; more macros in `numbers.tex`. Skill tests: 11 pass.
  - **Note for Eldad drafted**: `report_presentation/experiments_E1_E3_2026-12/note.tex` →
    `note.pdf` (3 pages, tectonic). One paragraph (generated caps) is to be updated when
    E1.caps finishes. Not sent, not pushed.
- 2026-12-18 02:40 — **E1 complete** (E1.caps 15/15, 0 failed). Generated caps, five each:
  h_min/16 gives 1.90e-6 on d ≤ 0.486 (full spheres 1.85e-6, cut caps 1.84e-6) and 1.56e-6
  on d ≤ 0.241 (1.61e-6); **h_min/32 gives 9.34e-7 on d ≤ 0.241**. Orders of the restricted
  error from h_min down: 0.88 ± 0.05 (d ≤ 0.486, 9 resolutions) and 0.94 ± 0.05 (d ≤ 0.241,
  10 resolutions, to h_min/32). Note updated and recompiled (`note.pdf`, 3 pages).
  Trainings at 02:39: E2a epoch 12, E2b epoch 10, E3a epoch 14, E3b epoch 14 (13–17 minutes
  per epoch; all four hosts running).
- 2026-12-18 — user decision on the random filling at evaluation: **leave as is** (no code
  change; stated in the note and the report).
- 2026-12-18 15:59 — **hosts A and B (gipdeep9) were PREEMPTED** (`sacct`: PREEMPTED, both at
  15:59:09). E2a stopped in epoch 73 (best checkpoint 14:04), E2b in epoch 60 (best 14:24);
  E2c and the three E2 evaluations were still waiting. E3a and E3b (gipdeep7) were not touched.
- 2026-12-18 18:10–18:30 — user instructions: (1) update the supervisor report with the
  complete E1, marked "updated 18.12"; (2) run what remains with 1 GPU on gipdeep12, 2 on
  gipdeep10, 1 on gipdeep7, 24 hours, relaunched from the checkpoints.
  - **Report**: `report_presentation/experiments_report_2026-11-24/report.tex` — new
    Subsection 6.4 "Below the trained range: the complete ladder" (pages 21–23 of
    `report.pdf`, 43 pages), notes `\updb` ("Update, 18 December.") in the opening note,
    Summary item 12, point 2 and the limits of Section 6.3, the date line; every changed place
    has a source comment `% [updated 18.12]`. The build script copies the E1 material from
    `report_presentation/experiments_E1_E3_2026-12/` into `gen/`. The other macro files of the
    report are byte-identical after the rebuild. **Not published** to the paper repository
    (no commit, no push).
  - **Skill**: registry section `hosts:` (per-host node, CPUs, time limit, `queue`), so a
    host is opened on the node the user names and nowhere else.
  - **Hosts now**: A = gipdeep12, job 135408, 1 GPU, 64 CPUs, **24 h**: E2a and E2b resumed
    from their best checkpoints, E2c started from scratch beside them (one GPU for three
    trainings: a training is bound by one CPU thread; measured 0–76 % GPU use and 1.3 GB of
    GPU memory on host C), the three E2 evaluations chained behind. B = gipdeep10, job
    135409, 24 h: **PENDING** — gipdeep10 had no free GPU (6 of 8 held by the owners'
    partition). C and D = gipdeep7 (E3a, E3b), unchanged.
  - **Deviation from the instruction, deliberate**: gipdeep7 still has two of my GPUs and
    gipdeep10 none. Stopping E3b now would cost its work since 16:29 with no GPU on gipdeep10
    to move it to. To be settled with the user.
  - The idle host I had opened on gipdeep13 at 18:07 (job 135407), before the user named the
    nodes, was released at 18:14; nothing ran in it.
- 2026-12-18 19:00 — user answers: for gipdeep10 "**try gipdeep13**"; the 24 hours were
  "**just an estimation**" (no deadline, no required time limit).
  - The pending request on gipdeep10 (job 135409) was withdrawn. **Host B = gipdeep13**, job
    135410, 1 GPU, 48 CPUs, 5-day limit.
  - **E3b moved from gipdeep7 to gipdeep13**: host D (job 135272) released at 19:04, E3b
    resumed from its best checkpoint (epoch 64, saved 16:29; it was in epoch 74, so ten
    epochs are repeated). A copy of that checkpoint is kept beside it
    (`best_model.before_move_1218.pth`). gipdeep7 now carries one of my GPUs (host C, E3a).
  - **E2c moved from host A to host B** at 19:15, in its first epoch (nothing saved yet), so
    that it is not cut by the 24-hour limit of host A, which cannot be lengthened
    (`scontrol`: permission denied). Mistake of mine during the move: my stop command matched
    its own text and ended early, so for about six minutes (19:10–19:17) the old E2c process on
    gipdeep12 and the new one on gipdeep13 both ran and both wrote lines to the same
    `train.log`. No checkpoint existed and none was written in that window; the old process
    and its evaluation launcher are stopped (checked: 0 left on gipdeep12).
  - **Layout now (3 of 4 GPUs)**: A gipdeep12 (24 h, to 19 December 18:29): E2a, E2b.
    B gipdeep13: E3b, E2c. C gipdeep7: E3a. Evaluations chained behind each training.
  - **Speed on the new nodes**: 25–31 iterations/s, about 8–10 minutes per epoch (gipdeep9 and
    gipdeep7 gave 13–17 minutes; E3a on gipdeep7 rose to 25 it/s once host D was gone).
    Resume notes in the training logs: E2a from epoch 64, E2b from epoch 53; the cosine
    schedule is rebuilt over the remaining epochs from the learning rate of the checkpoint
    (1.02e-4 and 1.18e-4) — a difference from an uninterrupted run, to be stated with the
    results.

- **2026-12-18 21:52 — second preemption.** Hosts A (gipdeep12, job 135408) and B (gipdeep13,
  job 135410) were PREEMPTED together (sacct) after 3 h 22 min and 2 h 50 min: the owners'
  partition `tamar` took every GPU of gipdeep9/11/12/13; gipdeep10 was full as well. Stopped:
  E2a (epoch 82), E2b (71), E3b (80), E2c (17). Host C (gipdeep7, E3a) was not touched.
  Only gipdeep7 had free GPUs, and the user allowed one GPU there, so:
    - 21:57 E2c resumed INSIDE host C beside E3a (measured before: one training uses ~17 of the
      host's 34 CPUs and 1.3 GB of GPU memory). Resumed from epoch 14.
    - Requests for A (gipdeep12) and B (gipdeep13) left pending (`queue: true`; A without the
      24-hour limit now). A got a GPU at 22:05: E2a resumed from epoch 78, E2b from epoch 70.
    - 22:17 E3b resumed on host A as its third training (from epoch 74; host A has 56 CPUs);
      B's pending request (estimated start 03:53) withdrawn. 2 of 4 GPUs held.
  Speeds after the move: gipdeep12 ~32 it/s for each of the three; gipdeep7 ~15–17 it/s for
  each of the two (E3a was at 17–25 alone) — about 17–19 min per epoch there with validation.
- **Skill.** `squeue_jobs` now raises when squeue fails (a failed squeue read as "no jobs" would
  mark every run lost and let a relaunch replace the tmux session of a live host). Registry
  `hosts:` has C pinned to gipdeep7. 11 tests pass.
- **Auto-relaunch watcher** (session task, script in the scratchpad, log
  `geodesic_propagation/eval_propagation_debug/_plan_run/auto_relaunch.log`): every 5 minutes,
  on a stable squeue picture, runs `monitor --relaunch --only E2,E3` when a lost item's host is
  running or gone (not while its request is pending). It did the 22:08 and 22:17 restarts.
  It ends when a training finishes or an item fails.

- **2026-12-18 22:44 and 22:54 — host A preempted twice more** (gipdeep12; after 39 and after
  3 minutes), restarted by the watcher at 22:51 and 23:01. Finding: a training saved a
  checkpoint only when validation improved, so E2a restarted three times from epoch 78 and
  E3b three times from epoch 74 — under repeated preemption a run can stand still.
  **Fix (opt-in, absent ⇒ unchanged):** trainer flag `--save_last` (`models/args.py`,
  `models/trainer.py`, `models/train_gaussian_patch_transformer.py`): `last_model.pth` after
  every epoch, written atomically (side file + rename, also for `best_model.pth`); `--resume`
  with the flag starts from the newer of last/best (`Trainer.resume_checkpoint_path`; an
  unreadable or older last falls back to best). Tests `models/tests/test_save_last.py` (5).
  `models/tests/test_trainer.py` has 2 failures that are older than this change
  (`EarlyStopping.restore_weights` no longer exists). The skill launches every training with
  `--save_last`.
- **2026-12-18 23:05 — user:** GPUs are free on gipdeep13/12/11/9; "use the free gpu with
  highest number (for example 11>9) and always make sure you allocated enough gpu"; "pull
  changes from git on the report, then push the new report".
    - Registry: `node_preference` in descending node number; hosts A/B/D unpinned (follow the
      preference, also after a preemption), C pinned to gipdeep7; per-slot `cpus` honoured for
      unpinned hosts (`pick_node(want=)`).
    - 23:17 layout, 4 of 4 GPUs: **A** gipdeep12 (job 135438, 64 CPUs) E2a + E2b; **B** gipdeep13
      (135439, 28 CPUs) E2c; **C** gipdeep7 (135269) E3a alone; **D** gipdeep12 (135440, 28 CPUs)
      E3b. E2c left gipdeep7 6 minutes after a checkpoint; E2a 3 minutes after one; E2b and
      E3b lost about 15 minutes each. Resumed from epochs 79 (E2a), 70 (E2b), 17 (E2c),
      74 (E3b). E3a was not touched (not moved: it is the one run that was never interrupted).
    - Report: paper repository pulled (10 commits: experiment plan with the new E7 and
      Appendix H, `report_17.12.pdf`, figures, `main.tex` figure name). The local copy of
      `experiment_plan.tex` was replaced by the pulled one (it was identical to the previously
      published version, so nothing local was lost). `geodesic-paper-report` publish now
      replaces only the listed entries of an extra folder and keeps the other files
      (`replace_entries`, new test; 35 tests pass); `experiment_plan.tex` is no longer in the
      registry's `files:` — it is edited in the paper repository. Commit `336e56a` on `main`,
      PUSHED: `report.tex`, `report.pdf` (43 pages, compiled from a clean export as a check),
      6 new files in `gen/`.
    - The updated plan adds **E7** (random mesh size, 7 trainings, weeks 2–3) — not part of
      this run (E1–E3).

- **2026-12-19 00:14 — hosts A, B, D preempted** (gipdeep12/13), restarted by the watcher at
  00:21 on gipdeep13 (resume from `last_model.pth`: E2a 84, E2b 75, E2c 22, E3b 79).
  Trainings finished: **E3b 05:15** (early stopping at epoch 104; best = epoch 74, the
  checkpoint of 18 December 20:53; val MAE 7.7e-5), **E2a 11:17** (150 epochs, val MAE 1.10e-4),
  **E3a 14:52** (150 epochs, never interrupted, val MAE 1.20e-4).
- **2026-12-19 13:06 — hosts A, B, D preempted again**; the session (and with it the watcher)
  had ended, so nothing restarted them for 3 h. Found at 16:10 (user asked for status):
  E2b at epoch 147/150, E2c at 97/150, E2a.eval 503/610, E3b.eval 1020/1130.
  16:16 relaunched on gipdeep13 (4 free GPUs): A = E2b + E2a.eval (+ E2b.eval waiting),
  B = E2c, D = E3b.eval; 4 of 4 GPUs. Resume from last: E2b epoch 146, E2c epoch 96.
- **Stale build lock (found 16:20).** E3a.eval (started 14:54 on gipdeep7) had 8 jobs idle for
  85 minutes. Cause: `knn_cuda` compiles its extension on import behind a lock FILE in the
  shared conda environment (`site-packages/knn_cuda/csrc/_ext/knn/lock`); a process killed by
  the 13:06 preemption left it (created 13:08), and every later evaluation waited on it
  (traceback via SIGINT: `torch/utils/file_baton.py wait`). Lock removed; E3a.eval restarted
  (32 results after 3 minutes). The skill's launchers and the watcher now delete a lock older
  than 10 minutes (the build takes seconds).
- **Preliminary numbers (collect at 16:26, evaluations incomplete — not for quoting):**
  E2a (V^4 + 1 % floor): MAE 4.60e-5 at h_min against 1.41e-5 for the reference; order over
  the 16 levels 0.98 ± 0.04. **E3b looks wrong:** MAE 7.6e-2 at h_min (5,400 × the reference),
  growing to 0.35 at h_min/4, signed error rising about 7–9 % of the distance — while its
  validation MAE in training is the best of all models (7.7e-5). Suspicious Data Policy:
  not used until explained. Next: one-step test (true neighbour values in, one prediction)
  to separate an inference mismatch of the Euclidean term from error accumulation.
- **E3b diagnosis, 2026-12-19 16:40 (sphere 80 unless stated).**
  One-step test (`--oracle_inputs`: every update sees the exact values of its visited
  neighbours): MAE **1.44e-5** at h_min (V = 6800) and 3.68e-5 at V = 1973 — the network is
  accurate, as its validation error says. The error arises in the propagation.
  Propagated error by distance d from the source at h_min (with floors): 5e-5 at d≈0.15,
  5e-4 at 0.3, 4.5e-3 at 0.6, 4e-2 at 1.2, 0.12 beyond 1.6 — the size of the correction
  u_1 = d − 2 sin(d/2) itself. Fit err = c·u_1 over the 20 test spheres: V = 865: c = −0.73
  (−0.76 … −0.67), R² 0.995 (the propagated solution keeps only 27 % of the correction);
  V = 2981: c = −0.17 (−0.32 … +0.06), R² 0.81; V = 6800: c = +0.25 (+0.18 … +0.35),
  R² 0.32; without floors at V = 6800: c = −0.14 (−0.54 … +0.20).
  Not an input-conversion bug in the per-point path (same path as the one-step run).
  **Hypothesis (mine, not tested):** the update extrapolates the neighbours' correction, so
  the propagation is only neutrally stable in u_1 and keeps the relative error it starts with
  near the source, where u_1 ≈ h³/24 ≈ 4e-6 is below the network's error and the ring-1 seeds
  (Euclidean) carry u_1 = 0 exactly. Test that would decide it: propagate with exact values
  inside a small radius around the source and the network outside.
- **2026-12-19 16:56 — E2b training finished** (150 epochs, val MAE 7.7e-5); its evaluation
  started by itself.
- **E3b exact-start test, 17:10 (sphere 80).** New opt-in diagnostic `--oracle_radius R`
  (`geodesic_propagation/fast_marching.py`, `run_eval_propagation.py`; output suffix
  `_exact<R>`): a normal propagation in which points with exact distance ≤ R enter the state
  with their exact value. MAE over the sphere:
  | start | V = 6800 (h_min) | V = 865 |
  |---|---|---|
  | normal | 7.3e-2 | (c = −0.73·u_1) |
  | exact to 0.2 | 4.3e-2 | — |
  | exact to 0.5 | 2.3e-2 | 1.4e-2 |
  | exact to 1.0 | 1.5e-2 | 3.6e-3 |
  At h_min with the exact start to 1.0 the mean signed error is 3.3e-4 at d≈1.1, 2.8e-3 at
  1.4, 1.3e-2 at 1.75, 3.4e-2 at 2.25: it grows about 8-fold over the first 0.25 of distance
  (about 5 mesh steps) and then saturates at the size of the correction.
  **Reading:** the hypothesis "the error comes only from the start" is REJECTED at h_min —
  the propagation amplifies an error in the neighbours' correction from step to step. At
  V = 865 (fewer steps) the start is the larger part. E3b is therefore a negative result as
  trained: accurate single update (1.44e-5), unstable propagation. Why the update amplifies
  (it was never trained on inexact neighbour values; the full-solution models are not either
  and are stable) is not established.
- **2026-12-20 01:50** — E2c training finished at 01:46 (150 epochs, best validation MAE 4.6e-5; weighted loss, so this number is not comparable with the other models' validation MAE). All five trainings are done. Evaluations: E2a 588/610, E2b 557/610, E2c 29/610 (started 01:46), E3a 1059/1130, E3b 1120/1130. Hosts A, B, D on gipdeep13 (up 9.5 h, no preemption since 16:16 on 19 Dec), C on gipdeep7. Watcher restarted.
- **2026-12-21 00:30** — **Disk quota stop.** All five evaluations ended with `Disk quota exceeded` at 04:39 on 20 Dec (state files were left empty; status showed them as partial). Cause: the home quota was filled that night by the FAUST_r / SMAL_r data build (other work, started about 02:50 on 20 Dec). Hosts A, B, D on gipdeep13 were preempted at 12:21 on 20 Dec; host C (gipdeep7) stayed up idle. The watcher was not running (it dies with the session). Checked: the 52 results written after 03:30 on 20 Dec are intact (NPZ loads, CSV complete), no empty files. At 00:02 on 21 Dec only 1.5 GB could be written; the 164 remaining cells need about 3.5 GB. **User decision (21 Dec): delete my run logs.** Done: the five training console logs reduced from 1.5 GB to 0.7 MB (progress-bar updates removed, text lines kept; `train.log` in each checkpoint folder untouched) and the evaluation log folders of the 46 finished sets deleted (0.9 GB); results, plots and checkpoints kept. A 4.4 GB write test passed afterwards. Relaunched at 00:25 with `launch --only E2,E3`: A (job 136258), B (136259), D (136260) on gipdeep13, C (135269) on gipdeep7; 4 of 4 GPUs. Pending at relaunch: E2a 10, E2b 25, E2c 82, E3a 42, E3b 5 cells, mostly the 108,800 / 217,600 / 435,200-vertex sets. Risk: the quota can fill again if the FAUST/SMAL build is restarted.
- **2026-12-21 00:40** — E3a evaluation would not start on gipdeep7 (CPU load 571 on 80 cores from other users' jobs; 8 minutes without a first result, `srun --overlap` into the job hung). Released host C on gipdeep7 (job 135269), unpinned slot C in the registry (`C: {cpus: 28}`, follows the node preference like A/B/D) and relaunched E3a.eval on gipdeep12 (job 136261). Layout now: A, B, D on gipdeep13, C on gipdeep12; 4 of 4 GPUs. The watcher was stopped during the re-layout and restarted afterwards.
- **2026-12-21 00:50** — After the relaunch, 33 jobs failed again with `Disk quota exceeded` in two short bursts: 00:32 (E2a 217,600 ×5, E2b 108,800 float64 ×12, E2c 54,400 ×12) and 00:41 (E3b 435,200 ×4). Both bursts came a few minutes after my own large write tests (4.7 GB at 00:24, 3.1 GB at 00:39), and the 4.7 GB test had succeeded where the arithmetic allowed only about 3.9 GB, so the quota accounting appears to lag by minutes — my tests most likely caused the bursts (not proven). **No more large write tests.** Estimated real headroom about 3.9 GB against about 3.1 GB of results still to write. To keep the logs from eating the margin, the watcher now shrinks the progress-bar logs of finished evaluation jobs every 5 minutes (`slim_logs.py` in the scratchpad; within the user's "delete my run logs" decision). The 33 failed cells stay pending; they are picked up by the next `launch --only E2,E3` once each item's current pass ends (the watcher wakes the session when an item ends FAILED).
- **2026-12-21 04:57** — E3b.eval pass ended FAILED at 04:54 (the 4 cells of the 435,200-vertex set lost in the 00:41 quota burst; 1126/1130 done). Relaunched on host D. No quota error in any job log since 00:45. E2a 600/610, E2b 593/610, E2c 568/610, E3a 1120/1130.
- **2026-12-21 05:20** — E2a.eval pass ended at 05:15 (435,200-vertex set done, 605/610); state FAILED only because of the 5 cells of the 217,600-vertex set lost in the 00:32 quota burst. Relaunched on host A. No quota error since 00:45.
- **2026-12-21 07:28** — E2b.eval pass ended (217,600 and 435,200-vertex sets done, 598/610); FAILED only because of the 12 cells of the 108,800-vertex float64 set lost at 00:32. Relaunched on host A. E2a 605/610 (last 5 running), E2c 584/610, E3a 1125/1130, E3b 1126/1130. No quota error since 00:45.
- **2026-12-21 07:45** — **E2a evaluation complete (610/610).** E2b 598/610, E2c 585/610, E3a 1125/1130, E3b 1126/1130 running. No quota error since 00:45.
- **2026-12-21 09:36** — **E3b evaluation complete (1130/1130).** Host D (job 136260) had no work left and was released; 3 GPUs held. E2b 606/610, E2c 588/610, E3a 1125/1130 running. No quota error since 00:45.
- **2026-12-21 09:55** — **E2b evaluation complete (610/610).** Host A was idle, so E2c's 12 lost cells (54,400 vertices) were started there by hand (same command as line 23 of `E2c.eval.launch.sh`, log `_plan_run/E2c.eval_d54400_hostA.log`) while host B runs E2c's 435,200-vertex set; E2c's own pass will still end FAILED and needs one quick relaunch to mark it done. E2c 593/610, E3a 1125/1130.
- **2026-12-21 18:05** — **All E2/E3 evaluations complete**: E2a 610/610 (07:41), E2b 610/610 (09:51), E2c 610/610 (435,200-vertex set done 13:50; the 12 lost cells finished on host A, 20/20 ok), E3a 1130/1130 (11:07), E3b 1130/1130 (09:31). No quota error after 00:45 on 21 Dec. E2c's state file still reads FAILED from the 00:32 burst although every cell is done. Hosts B and C were idle and released; no GPU held. Next: collect.
- **2026-12-21 18:40** — **Collected and closed.** `collect` over all models (no warnings for the E2/E3 models). Collector extended: `tab_e2_e3_models.tex` and comparison macros in `numbers.tex` (`models_table`, `compare_numbers`); figure legends set formulas as mathematics. Headline (MAE at h_min / h_min/8; order over the 24 levels with h ≥ h_min): reference 1.41e-5 / 1.06e-5, 3.54 ± 0.08; E2a 4.60e-5 / 6.57e-5, 1.21 ± 0.12; E2b 3.35e-5 / 7.08e-4, 1.23 ± 0.20; **E2c 2.06e-5 / 1.22e-5, 2.25 ± 0.04**; E3a 1.75e-4 / 3.08e-4, 2.49 ± 0.06; E3b 7.63e-2 / 4.22e-1. Slope a at h_min/8: reference −9.06e-6, E2c −9.42e-6; the others positive and larger. Note `note_e2_e3.tex/pdf` (3 pages) written; final report written; section 2.7 added to `EXPERIMENTS.md`; `README_caps.md` merged into `plan/README.md`. Not done: nothing pushed; E1x not run; no unit test for `--oracle_radius`; `_capcheck_tmp` not deleted.
- **2026-12-21 19:10** — **User decisions (AskUserQuestion):** (1) update the CLAUDE.md files, and standing rule: the supervisor report at `report_presentation/experiments_report_2026-11-24/` is updated with notes about what was updated; (2) add E2/E3 to the report and push, with a remark of what was updated on 21.12 next to the earlier update remarks. Done: `report.tex` — new Section 6.5 (`sec:upd-e23`), Summary item 14 and a note in item 13, notes in points 5 and 6 of Section 6.3, one item in Appendix D, a line in the list of sources, a "What changed on 21 December" remark after the 16 and 18 December remarks, macro `\updc`, source comments `% [updated 21.12]`; 46 pages. Collector writes `tab_e2_e3_models_named.tex` (descriptive row names, because "E2"/"E3" already name other models in Section 6.3); the report builder copies 7 more files into `gen/`. Paper repository: pulled 7 commits of the user (new `experiment_plan.tex` after the 20.12 meeting, `experiment_plan_old.tex`, paper draft), local plan copy synced, then commit **`e872f5e`** pushed to `main` (report.tex, report.pdf, gen/numbers_e1.tex, gen/tab_e23_models.tex, gen/fig_e23_*; compiled from a clean export: 46 pages; the user's files untouched). CLAUDE.md updated: root, `models/`, `geodesic_propagation/`, `scripts/`. Memory: `supervisor-report-dated-updates`, `gipdeep-home-quota`. The RaDe-GS submodule pointer of `paper/` changed and is not committed.


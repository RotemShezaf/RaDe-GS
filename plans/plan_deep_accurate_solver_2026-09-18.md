# Plan: Deep Accurate Solver — the paper's local solver as a selectable FM architecture — 2026-09-18

Status: **DONE (2026-09-18)** — all phases complete; see the final report. Cluster training/eval prepared, not launched (D5).
Branch: `feat/deep-accurate-solver` (cut from a `feat/sphere-iso` WIP snapshot commit, decision D2).
Paper: S. Huberman, A. Bracha, R. Kimmel, *Deep Accurate Solver for the Geodesic Problem*,
arXiv:2602.22275v1 (local copy [geodesic_propagation/2602.22275v1.pdf](../geodesic_propagation/2602.22275v1.pdf)).
Final report: [report_deep_accurate_solver_2026-09-18.md](report_deep_accurate_solver_2026-09-18.md) (written at the end).

## Goal

Code the paper's neural **local solver** (§4.1, Fig. 3) as a second model family,
`DeepAccurateSolver`, selectable with `model.architecture: deep_solver` next to the existing
`GaussianPatchTransformer`, and usable everywhere the transformer is — Trainer, `ModelHandler`,
`FastMarchingPropagator`, both eval CLIs and the sphere bash launchers — with tests (seed-repeated),
docs, eight training configs on the four `sphere_iso_log` datasets, new iso_log eval scripts, and a
paper-faithful `--no_floor` FM option. The user's framing (Q3/Q4): "code the architecture so I can use
their model as the local solver also, in addition to mine" — training/eval jobs are **prepared, not
launched** (D5).

## Paper → code mapping

| Paper | Code |
|---|---|
| §4.1 input {(x_i, y_i, z_i, u(p_i))} of the VISITED neighbours in canonical form | existing patches + two-stage normalization + `GaussianPatchCanonicalRotate`, unchanged (D17); the `geodesic_center` sort/cull column is dropped inside the solver (D9) ⇒ exactly 4 inputs on the mesh/sphere track |
| Fig. 3 shared-weight residual MLP: Linear(4,128)+act → Pres(128)×2 → Linear(128,256)+act → Pres(256)×2 → Linear(256,512) | `SharedPointEncoder(stage_widths=(128,256), blocks_per_stage=2, latent_dim=512)`; `PointResidualBlock` = Linear → act → Linear → +skip → act |
| Fig. 3 per-feature max pooling | masked max over valid neighbours (`solver_pool: max`); `avg` = Table 4 Model 2; zero valid ⇒ zeros (D15) |
| Fig. 3 regression MLP (512, 1024, 512, 256, 1), LeakyReLU 0.001 | `head_dims=(1024,512,256)`, `head_negative_slope=0.001`, raw linear output |
| Table 4 Model 1…5, LPK | `solver_preset` `model1` (default) … `model5`, `lpk` (no residual, ReLU, max, latent 1024); explicit `solver_*` flags override (D11, D46) |
| §4.2 Eq. 11 (MSE) | `loss_type: mse`; `get_loss`/`get_metrics` shared with the transformer |
| §6.2 double precision | `compute_dtype: float64` configs + `_f32c` boundary-cast siblings (D22) |
| Algorithm 1 (no floors on the local solver output) | `FastMarchingPropagator(use_floors=False)` ⇔ `run_eval_propagation.py --no_floor` (D26; output dir suffix `_nofloor`) |
| §7 latent sparsity (96/1024 non-zero), Fig. 16 attention map | `forward(..., return_embeddings=True)` → `pooled`, `latent_nonzero`, `argmax_share` (D16) |
| §5.3 KNN_{3,6} point-cloud support | already available (`use_recursive_knn`) — no change |
| §4.3 GT bootstrapping | out of scope (D4) |

Parameter count of the paper layout with a 4-dim input: **1,676,161** (asserted by the tests, D36).

## Decisions (user Q&A 2026-09-16/18, 50 questions)

| # | Decision |
|---|---|
| D1 | Plan file + final report (this file). |
| D2 | Commit the feat/sphere-iso WIP as-is, then branch `feat/deep-accurate-solver`. |
| D3/D4 | Scope = code the architecture as a usable local solver next to the transformer; §4.3 bootstrapping out of scope. |
| D5 | Prepare configs/scripts only — no cluster launches by Claude. |
| D6/D7 | Class `DeepAccurateSolver` in new `models/deep_accurate_solver.py`. |
| D8 | Selector key `model.architecture: transformer|deep_solver` (+ `--architecture`); absent ⇒ transformer, byte-identical. |
| D9 | Input = generic attributes + u with `geodesic_center` always dropped (4-dim on the mesh/sphere track). |
| D10/D12 | Exact paper widths/head as defaults, configurable (`solver_stage_widths`, `solver_blocks_per_stage`, `solver_latent_dim`, `solver_head_dims`, `solver_head_negative_slope`). |
| D11 | Table-4 knobs exposed: `solver_residual`, `solver_activation`, `solver_negative_slope`, `solver_pool`; head slope 0.001 fixed by default. |
| D13 | PyTorch default (Kaiming-uniform) init. |
| D14 | `point_features` accepted and ignored. |
| D15 | Zero valid neighbours ⇒ pooled zeros, no error. |
| D16 | `return_embeddings` diagnostics (pooled latent, non-zero count, arg-max share). |
| D17 | Repo normalization unchanged (max-radius Stage-2 + PCA rotation), not the paper's mean-L2 scaling. |
| D18 | Configs on ALL FOUR `sphere_iso_log_mm_80_{uniform,k1,k2,k4}` datasets. |
| D19 | Ring 4. |
| D20 | Model cap 60 (same patches as the transformer siblings). |
| D21 | Keep `GaussianPatchCanonicalRotate` + `SparseContextDropout` (p 0.5, `use_r1_min: true`). |
| D22 | Both precisions per variant: full f64 model + `_f32c` boundary-cast sibling ⇒ 8 configs. |
| D23/D43 | MLP-tuned recipe: AdamW lr 1e-3, batch 1024, 200 epochs, warmup 0, cosine → 1e-6, wd 1e-4, grad-clip 1.0, patience 30, MSE, seed 42. |
| D24/D42 | Names `combined_sphere_iso_log_mm_80_<variant>_deep_ring4.yaml` (f64) / `…_deep_ring4_f32c.yaml`; checkpoints `checkpoints/sphere/mesh_multilevel_iso_log/sphere_iso_log_mm_80_<variant>_deep_ring4[_f32c]`; wandb `sphere-iso-log-mm-80-<variant>-deep-ring4[-f32c]`. |
| D25 | `ModelHandler` infers solver STRUCTURE from the state dict (widths/latent/head/input width); non-structural flags + attributes from the training YAML / its dataset config, validated against the input width. |
| D26 | Floors kept by default; `--no_floor` / `use_floors=False` disables the Euclidean-to-source floor, the max-visited floor and the min_input clamp. |
| D27 | Sphere eval keeps `--seed_mode none`. |
| D28 | `--boost` compatibility not tested. |
| D29/D41 | iso_log train scripts gain `--model geo_ring4|deep_ring4|deep_ring4_f32c`; NEW `scripts/sphere_mesh/iso_log/eval/` pair (`--variant`, `--model`, `--no_floor`, `--eval_shapes` = sphere80..99). |
| D30/D31/D32 | Script tests = `--dry_run` + local smoke (1 epoch on `--max_examples` subset; FM eval on sphere80 level_16; `evaluate_model_vs_gt.py`). |
| D33–D38 | Two test files; seed-repeat ×3 (SOLVER_TEST_SEED 0/1/2) + full regression; param-count assertion; Trainer mini-fit; FM tests with a tiny solver. |
| D39/D40 | All module docs updated; diagram `models/DeepAccurateSolver_architecture.png`. |
| D44 | wandb on, project `gaussian-patch-transformer`. |
| D45 | Routing inside `create_gaussian_patch_transformer`. |
| D47 | Single final commit. |
| D48 | Project memory note. |
| D49 | Docstrings cite paper §/Fig./Table locations. |
| D50 | Report = design + tests/repeat matrix + smoke outputs + exact launch commands. |

## Phases

- [x] 0 Plan (this file)
- [x] 1 `models/deep_accurate_solver.py`; factory routing (`architecture`); `args.py` (`--architecture`, `--solver_*`); train-script wiring
- [x] 2 `ModelHandler` solver detection + structural inference; `FastMarchingPropagator(use_floors)`; `GaussianInputBuilder.denormalize_result(clamp_min_input)`; `create_propagator(use_floors)`; `run_eval_propagation.py --no_floor` (+ `_nofloor` output suffix)
- [x] 3 Tests: `models/tests/test_deep_accurate_solver.py`, `geodesic_propagation/tests/test_deep_solver_inference.py`; 3 seed repeats; full regression of the models / geodesic_propagation / DataSets suites
- [x] 4 Configs (8) + scripts (iso_log train `--model`; new iso_log/eval pair) + `--dry_run` + local smoke (train, FM eval, per-point eval)
- [x] 5 Diagram PNG (`generate_architecture_diagrams.py deep_solver`)
- [x] 6 Docs: models/CLAUDE.md, geodesic_propagation/CLAUDE.md, models/tests/README.md, scripts/sphere_mesh/iso_log/README.md, root CLAUDE.md
- [x] 7 Report + memory note + single commit

## Notes / risks

- Training YAMLs keep `attributes` in the DATASET config, not in `model:`; `ModelHandler` therefore
  resolves attributes from `dataset.dataset_config` when a training YAML is given and validates
  them against the checkpoint's input width. Without any YAML the width map is ambiguous
  (`xyz+geodesic_center` dropped and `xyz` both give 4) — a warning is printed and `["xyz"]` assumed.
- `residual` / activation / slope / pool leave no state-dict footprint (identical parameter layout);
  a checkpoint loaded with no YAML is assumed to be Model 1.
- The solver's output is the raw head value (paper); non-negativity at inference comes from the
  denormalization clamp + FM floors unless `--no_floor` is used.

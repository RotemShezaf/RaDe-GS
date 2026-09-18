# Report: Deep Accurate Solver — the paper's local solver as a selectable FM architecture — 2026-09-18

Plan: [plan_deep_accurate_solver_2026-09-18.md](plan_deep_accurate_solver_2026-09-18.md) (50 user decisions D1–D50).
Branch: `feat/deep-accurate-solver` (single commit on top of the `feat/sphere-iso` WIP snapshot `2ad3f6e`).
Paper: S. Huberman, A. Bracha, R. Kimmel, *Deep Accurate Solver for the Geodesic Problem*, arXiv:2602.22275v1
([geodesic_propagation/2602.22275v1.pdf](../geodesic_propagation/2602.22275v1.pdf)).
Status: **DONE — code, tests, docs, configs and scripts delivered; cluster training/eval PREPARED, NOT launched (D5).**

## 1. What was built

| Piece | Where |
|---|---|
| `DeepAccurateSolver` (+ `PointResidualBlock`, `SharedPointEncoder`, Table-4 presets, state-dict introspection) | [models/deep_accurate_solver.py](../models/deep_accurate_solver.py) |
| Architecture routing on `model.architecture` (absent ⇒ transformer, byte-identical) | [models/GaussianPatchTransformer.py](../models/GaussianPatchTransformer.py) `create_gaussian_patch_transformer` |
| CLI / YAML keys `architecture`, `solver_preset`, `solver_residual`, `solver_activation`, `solver_negative_slope`, `solver_pool`, `solver_stage_widths`, `solver_blocks_per_stage`, `solver_latent_dim`, `solver_head_dims`, `solver_head_negative_slope` | [models/args.py](../models/args.py), [models/train_gaussian_patch_transformer.py](../models/train_gaussian_patch_transformer.py) |
| `ModelHandler`: solver detection + structural inference + attribute validation from the training YAML's dataset config | [geodesic_propagation/utils/model_handler.py](../geodesic_propagation/utils/model_handler.py) |
| `FastMarchingPropagator(use_floors=)` / `create_propagator(use_floors=)`; `GaussianInputBuilder.denormalize_result(clamp_min_input=)`; `run_eval_propagation.py --no_floor` (+ `_nofloor` output suffix) | [fast_marching.py](../geodesic_propagation/fast_marching.py), [input_builder.py](../geodesic_propagation/input_builder.py), [run_eval_propagation.py](../geodesic_propagation/run_eval_propagation.py) |
| 8 training configs (4 iso_log variants × {full-f64, `_f32c`}) | `models/configs/sphere/mesh_multilevel_iso_log/combined_sphere_iso_log_mm_80_{uniform,k1,k2,k4}_deep_ring4[_f32c].yaml` |
| Launchers: `--model geo_ring4\|deep_ring4\|deep_ring4_f32c` on the iso_log train scripts; NEW iso_log eval pair (`--variant`, `--model`, `--eval_shapes`, `--no_floor`) | `scripts/sphere_mesh/iso_log/train/`, `scripts/sphere_mesh/iso_log/eval/` |
| Tests (56) | [models/tests/test_deep_accurate_solver.py](../models/tests/test_deep_accurate_solver.py) (40), [geodesic_propagation/tests/test_deep_solver_inference.py](../geodesic_propagation/tests/test_deep_solver_inference.py) (16) |
| Diagram | [models/DeepAccurateSolver_architecture.png](../models/DeepAccurateSolver_architecture.png) (`generate_architecture_diagrams.py deep_solver`) |
| Docs | models/CLAUDE.md, geodesic_propagation/CLAUDE.md, models/tests/README.md, scripts/CLAUDE.md, scripts/sphere_mesh/iso_log/README.md, root CLAUDE.md |

## 2. Architecture (paper → code)

```
rows [attributes…, u] (B,N,attr_dim+1) ─ drop geodesic_center ─► (B,N,4) = (x, y, z, u)          point_features IGNORED
Linear(4→128)+LReLU(0.2) → Pres(128)×2 → Linear(128→256)+LReLU(0.2) → Pres(256)×2 → Linear(256→512)   [shared over neighbours]
masked per-feature MAX pool over valid neighbours → (B,512)   [0 valid → zeros]
Linear(512→1024)+LReLU(0.001) → Linear(1024→512)+LReLU(0.001) → Linear(512→256)+LReLU(0.001) → Linear(256→1)   (raw output)
Pres = Linear → act → Linear → ⊕ skip → act
```
- **1,676,161 parameters** for the 4-dim input (asserted against an analytic formula in the tests).
- Table 4 presets: `model1` (default) residual+LReLU 0.2+max · `model2` avg · `model3` slope 0.001 · `model4` ReLU · `model5` no skip+ReLU · `lpk` no skip+ReLU+latent 1024. Head slope 0.001 in all variants (Table 4 caption).
- Loss: same `get_loss`/`get_metrics` as the transformer; `loss_type: mse` = Eq. 11.
- Normalization: repo pipeline unchanged (D17) — Stage-1 shift/scale, Stage-2 max-radius scaling, `GaussianPatchCanonicalRotate`. The paper scales to unit mean L2 norm; this is the one deliberate deviation (architecture is the only delta vs the transformer siblings).
- Diagnostics (`return_embeddings=True`): `pooled`, `latent_nonzero` (§7 sparsity), `argmax_share` (Fig. 16 attention map).
- Init PyTorch default (D13); point features ignored (D14); empty patch → zeros (D15).

## 3. Tests

| Suite | Result |
|---|---|
| `test_deep_accurate_solver.py` (40) + `test_deep_solver_inference.py` (16), `SOLVER_TEST_SEED=0` | 56 passed |
| same, `SOLVER_TEST_SEED=1` | 56 passed |
| same, `SOLVER_TEST_SEED=2` | 56 passed |
| Regression `models/tests` (minus the new file) | 230 passed, 2 failed — `test_trainer.py::TestEarlyStopping::{test_restore_best_weights,test_no_restore_when_disabled}` (`EarlyStopping.restore_weights` missing; `trainer.py` untouched, first one reproduced on baseline `2ad3f6e`) |
| Regression `geodesic_propagation/tests` (minus the new file) | 205 passed, 18 failed — the FAILED set is **identical** to baseline `2ad3f6e` (18 failed / 204 passed there; Euclidean-mock GT tests, `test_integration` priority-queue test, `test_boost_flags_default_off`, `test_batched_update_wavefront`) |
| Regression `DataSets/tests` | 308 passed, 2 skipped, 4 failed + 3 collection errors — identical on baseline (`DataSets/` not touched) |

Covered: Fig.-3 layout and slopes; exact parameter counts (default + LPK + generic); permutation
invariance; invalid-row invariance; zero-valid fallback; `geodesic_center` dropped / kept;
point features ignored; gradient flow; f32/f64; Table-4 presets + overrides + error paths;
residual/avg/ReLU change the output with identical weights; diagnostics; factory routing (transformer
path byte-identical, unknown architecture raises); loss/metric parity; Trainer mini-fit (loss ↓);
boundary-cast and full-f64 steps; state-dict introspection round-trip; `ModelHandler` with config-in-checkpoint,
state-dict-only (structure inferred), training-YAML (attributes + model cap + preset), attribute-width
mismatch raises, f64 load, boundary cast; FM chain/grid/multi-source with a tiny solver; FM result invariant
to neighbour-list order; `use_floors=False` never clamps (propagate, propagate_batch, refinement);
`denormalize_result(clamp_min_input)`; `create_propagator(use_floors)`.

## 4. Script tests (D30–D32; login node, CPU, no cluster jobs)

- `--dry_run`: `train_geo_ring4_tmux.sh --variant k1 --model deep_ring4_f32c` (session/save-dir/config resolved),
  default `--model geo_ring4` unchanged, bad `--model` rejected (exit 2); iso_log eval tmux + worker dry-runs
  (`--eval_shapes` → sphere80..99, `--no_floor` forwarded, `_nofloor` log dir, 40 jobs for levels 16+15).
- `--help`: `--architecture`, `--solver_*`, `--no_floor` present.
- **Training smoke** on a 2048-row extract of `sphere_iso_log_mm_80_k1` ring-4 (mirrored dir layout, scratch
  copies of the k1 dataset config + the two deep configs; the login node has 15 GB RAM so the 23 GB eager
  ring file cannot be loaded there): `_f32c` 2 epochs → val MAE 0.305 → 0.141; full-f64 1 epoch → val MAE
  0.395, checkpoint weights float64. Both print the paper layout (1,676,161 params, input dim 4, cap 60).
- **FM eval smoke** (`run_eval_propagation.py`, checkpoint resolved from the training YAML, ModelHandler
  inferred `attributes=['xyz','geodesic_center']`, `max_neighbors=60`, preset model1):
  sphere80 level_16 (14 verts) 14/14 visited, MAE 0.274 with floors / 0.341 with `--no_floor` (separate
  `level_16_v14_nofloor/` dir); level_13 (48 verts) 48/48, MAE 0.351, model_wins 531 / floor_wins 85;
  f64 checkpoint: "Checkpoint weights are float64 -> model runs in float64", 14/14, MAE 0.113.
- **Per-point eval smoke** (`evaluate_model_vs_gt.py`, level_13): 46 points, MAE 0.349, CSV + plots written.
- These MAEs come from a 1–2-epoch model on 2048 examples: they prove the plumbing, not accuracy.

## 5. How to launch (gipdeep13: 8 GPUs / 128 CPUs; configs use `num_workers: 30` ⇒ ≤4 concurrent)

```bash
conda activate geo_splat
# 1) Training — start with the boundary-cast configs (full-f64 is 10-30x slower on these GPUs):
for v in uniform k1 k2 k4; do
  bash scripts/sphere_mesh/iso_log/train/train_geo_ring4_tmux.sh --variant $v --model deep_ring4_f32c
done
# full-f64 siblings (paper §6.2), when GPU time allows:
bash scripts/sphere_mesh/iso_log/train/train_geo_ring4_tmux.sh --variant k1 --model deep_ring4
# 2) FM eval on the EVAL-ONLY spheres 80..99, all 16 levels (one srun split across 4 GPUs):
bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_tmux.sh --variant k1 --model deep_ring4_f32c --eval_shapes --node gipdeep13 --gpus 4
bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_tmux.sh --variant k1 --model deep_ring4_f32c --eval_shapes --no_floor --node gipdeep13 --gpus 4
# 3) Transformer baseline on the same spheres (same dataset, same FM):
bash scripts/sphere_mesh/iso_log/eval/run_eval_propagation_mesh_tmux.sh --variant k1 --model geo_ring4 --eval_shapes --node gipdeep13 --gpus 4
```
Outputs land in `geodesic_propagation/eval_output/<checkpoint-dir-name>/Sphere/mesh_multilevel_iso_log/sphere<i>/level_<N>_v<V>[_nofloor]/`
(`propagation_debug.{csv,npz,png}`); the error-vs-h slope of Fig. 5 / Fig. 15 comes from the per-level MAE
over levels 1..16 (h ≈ 0.046 … 1.0 on the unit sphere).

## 6. Caveats / follow-ups

- Recipe (D23, MLP-tuned: AdamW 1e-3, batch 1024, 200 epochs, no warmup) is untested at scale — the paper gives no optimizer details.
- `residual` / activation / slope / `pool` leave no state-dict footprint: a solver checkpoint loaded WITHOUT its training YAML is assumed Model 1 (and `["xyz"]` attributes, with a warning); always pass `--train_config`.
- Eager loading of a 8M × 366 f64 ring (≈23 GB, plus the in-RAM val copy) per training job — same as the transformer siblings that ran 4-concurrent on gipdeep13.
- Paper deviations kept on purpose: max-radius (not mean-L2) Stage-2 scaling, SparseContextDropout augmentation, floors ON by default (use `--no_floor` for Algorithm 1), `--seed_mode none`.
- Not done (out of scope per D3/D4/D28): §4.3 GT bootstrapping, TOSCA/polynomial tables, `--boost` with the solver.

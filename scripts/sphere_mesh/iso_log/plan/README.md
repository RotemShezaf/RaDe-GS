# `plan/` — experiments E1–E3 of the ICML experiment plan (sphere log ladder)

Scripts of [plans/plan_experiment_run_E1_E3_2026-12-17.md](../../../../plans/plan_experiment_run_E1_E3_2026-12-17.md).
Runs are launched and monitored by the `geodesic-experiment-run` skill (registry
[experiment_plan.yaml](../experiment_plan.yaml)); the scripts here prepare what the runs need.
Everything is opt-in: with the new config keys absent, the sphere pipeline is unchanged
(checked bit for bit against the committed code on 2026-12-17).

E2 and E3 come first; the cap meshes of E1 (`build_caps.sh`, `check_cap_inference.py`) are the
last section. Results and what they mean:
[plans/report_experiment_run_E1_E3_2026-12-17.md](../../../../plans/report_experiment_run_E1_E3_2026-12-17.md).

## The five trainings

All: the reference recipe `combined_sphere_iso_log_mm_80_k4_geo_ring4.yaml` (2 layers, ring 4,
572k parameters, float64 data / float32 network, 150 epochs, seed 42). Configs:
`models/configs/sphere/mesh_multilevel_iso_log_plan/combined_<name>.yaml`; checkpoints:
`checkpoints/sphere/mesh_multilevel_iso_log_plan/<name>/`.

| | Name | What changes |
|---|---|---|
| E2a | `sphere_iso_log_mm_80_k4f1_hfmm_base_ring4` | data = V⁴ with a 1 % floor per level |
| E2b | `sphere_iso_log_mm_80_k4f1_hfmm_hemb_ring4` | the rows of E2a + `h_embedding: sinusoidal_log` |
| E2c | `sphere_iso_log_mm_80_uniform_hfmm_w4_ring4` | uniform data + loss weight h⁻⁴ (`loss_weight_file`) |
| E3a | `sphere_iso_log_mm_80_k4_hfmm_corrb_ring4` | `formulation: fmm_correction` + `uc_bound: 0.783432…` |
| E3b | `sphere_iso_log_mm_80_k4_hfmm_addfac_ring4` | `formulation: additive_factorization` (+ side-car column) |

Train one (inside a GPU host):

```bash
python models/train_gaussian_patch_transformer.py \
    --train_config models/configs/sphere/mesh_multilevel_iso_log_plan/combined_<name>.yaml
```

Evaluate as any other sphere checkpoint (`eval/eval_checkpoint_fleet.py`, `haber/eval_fine.sh`
with `--cfg_dir models/configs/sphere/mesh_multilevel_iso_log_plan --ckpt_dir
checkpoints/sphere/mesh_multilevel_iso_log_plan`). E3a / E3b are also run with `--no_floor`.

## Scripts

| Script | Purpose |
|---|---|
| `make_floor_rowlists.py` | Row lists of the floor mix (E2a / E2b) + its dataset config. Verifies the row ranges of both part manifests on the data first. `--check` re-derives the lists from the seed. |
| `make_loss_weights.py` | One loss weight per row of the uniform dataset: V² of the row's level / dataset mean (E2c). |
| `build_src_euclid_sidecar.py` | Side-car column `src_euclid` for the V⁴ dataset (E3b) + its dataset config. `--verify_parts N` and `--regen_check <sphere>/<level>` are the proofs; the full build needs a compute node (`srun --cpus-per-task=32 … --workers 30`, about 2 minutes). |
| `make_model_configs.py` | The five training configs (reads C for E3a from the dataset's `_validate_hfmm.json`). |

## Data (nothing new is generated; no patch file is copied)

| Path | Content |
|---|---|
| `…/gaussian_patches/sphere_iso_log_mm_80_k4f1_hfmm/` | `rows_k4_hfmm.npy` (6,960,000 rows), `rows_uniform_hfmm.npy` (1,040,000 rows), `floor_mix_summary.json` — 64 MB |
| `…/gaussian_patches/sphere_iso_log_mm_80_uniform_hfmm_w4/` | `loss_weights_v2.npy` (7,988,240 weights), summary — 64 MB |
| `…/gaussian_patches/sphere_iso_log_mm_80_k4_hfmm_se/` | `src_euclid_ring4.npy` (7,998,400 × 73, float64), summary — 4.7 GB |

Floor mix, exactly 8,000,000 rows: level 1 (V = 6800) 5,663,040 (70.788 %), level 2
1,088,000 (13.6 %), level 3 208,960 (2.612 %) from the V⁴ dataset in its own proportions
(70,788 / 13,600 / 2,612 rows per sphere); levels 4–16 80,000 rows each (1 %; 1,000 per sphere)
from the uniform dataset.

## New config keys

| Key | Where | Meaning |
|---|---|---|
| `row_subset: <.npy>` | dataset config, per data source | strictly increasing int64 row indices into that source's data file; only these rows are loaded |
| `sidecar_columns: {attr: <.npy>}` | dataset config, per data source | an attribute of `attributes` that is not in the data file: shape (file rows, saved cap + 1) = one value per saved neighbour slot, then the point's value |
| attribute `src_euclid` | dataset config | Euclidean distance to the source **relative to the target's**: e(neighbour) − e(target), scaled like a distance in both normalization stages; the target's own value is 0. Needs one source per example. |
| `training.loss_weight_file: <.npy>` | training config | one float64 weight per dataset row; loss = mean of weight × per-example loss, summed in float64. Losses: mse, l1, smooth_l1, huber. |
| `training.loss_weight_selection` | training config | `weighted_mae` (default) or `weighted_loss`: the validation value that selects the best checkpoint and drives early stopping when weights are used |
| `model.uc_bound: C` | training config | with `fmm_correction`: u_C = C·tanh(raw / C) |
| `model.formulation: additive_factorization` | training config | u = ‖x − x₀‖ + u₁: the encoder sees u₁ of the visited neighbours (smallest value shifted to 0), the head predicts u₁ of the target (signed, no Softplus), the Euclidean term is added back |

## Things to know

- **Checkpoint selection of E2c.** The trainer selects the best checkpoint by validation
  **MAE** (not loss) for every model. With loss weights the selection value is the weighted
  validation MAE, Σ w·|e| / Σ w — what the V² model's own selection measures on its V²-allocated
  validation rows. The weighted validation loss and the unweighted MAE are logged beside it
  (`val_wmae`, `val_wloss` in the history; `val/weighted_*` in W&B). `best_val_mae` in the
  checkpoint then holds the weighted value.
- **C of E3a** = 1.5 × 0.5222880256 = 0.7834320384. u_C = (u − u_FMM) / h is dimensionless, so
  the value measured on the stored rows bounds the same quantity inside the model.
- **How the side-car was built.** Each stored row is identified from the mesh and the stored
  ground truth: the target by its mesh size (exact), the neighbours by position (< 2e-16), the
  source by reproducing the stored geodesics and label (residual exactly 0). 2,118 rows have a
  second source that fits the visited values to round-off (the only visited neighbours lie on
  the geodesic from that source); they are resolved with the stored FMM values of all 72 slots,
  and exactly one source fits each. `--regen_check` regenerates rows through
  `create_train_example` with the `src_euclid` attribute: every stored column and the side-car
  values are reproduced bit for bit.
- **Inference of E3b** needs no side-car: `run_eval_propagation.py` sets the Euclidean
  distances from the vertex positions and the source position
  (`GaussianInputBuilder.set_src_euclid_distances`). It stops if the run has more than one
  source.
- **Memory.** A training loads its rows twice (training set and a deterministic validation
  copy): about 75 GB of RAM for the V⁴ and uniform datasets, 80 GB with the side-car.
- **`loss_weight_file` and row order.** Weights are indexed by dataset row (after `row_subset`).
  `GaussianPatchSubsetDataset` re-orders rows and is rejected; `max_examples` on the combined
  datasets is fine.
- Row lists and weights depend on the part order of `_parts_manifest.json`. If a dataset is
  rebuilt, rerun the scripts (the checks stop on a mismatch).

## Tests

```bash
pytest DataSets/tests/test_row_subset_sidecar.py models/tests/test_plan_e2_e3.py \
       geodesic_propagation/tests/test_additive_factorization_inference.py -q
```

---

## Spherical-cap meshes for E1 (h → 0 below the trained range)

Step E1-2 of [plans/plan_experiment_run_E1_E3_2026-12-17.md](../../../../plans/plan_experiment_run_E1_E3_2026-12-17.md).
A cap with 1/16 (1/64) of the area of the unit sphere has the mesh size of a 1,740,800-
(6,963,200-) vertex sphere with about 108,800 vertices. The reference stays analytic.

### Sets

Five caps each (`sphere80` … `sphere84`), one level `level_1_v<count>` per cap.

| Set | Root (`TrainData/Sphere/…`) | How it is made | h | What it tests |
|---|---|---|---|---|
| cut16 | `mesh_caps_iso_cut16` | vertices of the existing 1,740,800-vertex sphere within distance R = arccos(7/8) = 0.5054 of the evaluation source; coordinates and reference distances copied bit for bit | 0.00291 (h_min/16) | the truncation alone |
| gen16 | `mesh_caps_iso_gen16` | force relaxation inside the same cap, 108,800 points, seed = sphere index | 0.00291 (h_min/16) | the generator |
| gen32 | `mesh_caps_iso_gen32` | the same with R = arccos(31/32) = 0.2507 | 0.00146 (h_min/32) | the new point |

Evaluation set definitions (the fleet runs them unchanged):
`--mesh_root TrainData/Sphere/mesh_caps_iso_{cut16,gen16,gen32} --shapes 80-84 --levels 1`.

### Files of a level

`mesh.ply` (float64), `gt_geodesic.npz` (ONE source, `dvert` float64, shape (1, V)),
`normals.npz`, `source_map.npz`, `avg_edge_length.txt`, `cap_info.json`, and for cut caps
`cap_map.npz` (`cap_to_full`: cap index → sphere index). In the set root:
`manifest_caps.json` (every `cap_info`) and `validate_caps.json`.

The directory name carries the vertex count of the CAP. The size of the sphere with the same
mesh size is `equivalent_full_sphere_V` in `cap_info.json`; use `h_mean` (or
`avg_edge_length.txt`) as the abscissa, not the count.

### Reading the error

Read the error only on vertices whose distance from the source is at most `r_read`
(`cap_info.json`), `r_read = R − 6·h_mean − |source − centre|`. A breadth-first search from
the border confirms for every cap that these vertices are at least 5 rings from the border
(`min_rings_inside_r_read`: 5 on the cut caps, 6 on the generated ones), so their ring-4
patches are complete. `ring_radius[k]` gives the radius inside which every vertex is at
least k + 1 rings from the border, for a stricter read-out. For a comparison with a full
sphere, restrict the sphere's error to the same distance from its source.

The source is the vertex nearest to the cap centre (generated caps) or the source that the
stored full-sphere evaluation used (cut caps: row 55 of `gt_geodesic.npz`, the draw of
`run_eval_propagation.py` with seed 42; `create_sphere_cap.py` cross-checks it against the
stored result).

### Build and check

```bash
bash scripts/sphere_mesh/iso_log/plan/build_caps.sh                    # all three sets + validation (CPU sruns, about 6 min)
bash scripts/sphere_mesh/iso_log/plan/build_caps.sh --sets gen32       # one set
bash scripts/sphere_mesh/iso_log/plan/build_caps.sh --validate_only    # re-check from disk
pytest GenerateData/sphere_mesh/tests/test_sphere_cap.py -q            # 14 tests
```

Generator: [GenerateData/sphere_mesh/create_sphere_cap.py](../../../../GenerateData/sphere_mesh/create_sphere_cap.py)
(`--preset cut16|gen16|gen32`, `--shapes`, `--skip_existing`, `--dry_run`, `--validate`).
Gates: on the unit sphere to 1e-12, disk topology (one border loop), outward winding, edge
CV < 10 % and min angle ≥ 25° on the interior, min angle ≥ 25° in the border zone, and the
5-ring read-out guarantee. A cap that fails a gate is not saved.

Generated caps: random points in the cap, the repulsive edge springs of `iso_force_rand`
(200 iterations), points that leave the cap are put back on the border circle, and at the
end the few points that were still on their way to the border (a fraction of an edge inside
the circle, forming a flat triangle with two border points) are put on the circle. The
triangulation is the convex hull of the points plus one apex at the antipode of the centre.

### Does a cap reproduce the sphere? (`check_cap_inference.py`)

```bash
srun --cpus-per-task=16 python scripts/sphere_mesh/iso_log/plan/check_cap_inference.py \
    --level_dir TrainData/Sphere/mesh_multilevel_iso_log/sphere80/level_1_v6800 \
    --area_fraction 0.25 --run_full --work_dir TrainData/Sphere/_capcheck_tmp
```

It cuts a cap from an existing level, evaluates cap and sphere on the same device and
compares the predictions vertex by vertex. `--work_dir` must be on the shared file system
(compute nodes do not see the login node's `/tmp`).

Result (17 December 2026; reference model `sphere_iso_log_mm_80_k4_geo_ring4`, sphere80,
V = 6800, cap of 1/4 of the area = 1,698 vertices, 947 of them inside `r_read`, CPU):

| Comparison | Largest difference inside `r_read` | Mean error inside `r_read` (cap / sphere) |
|---|---|---|
| as the pipeline runs | 5.5e-5 (946 of 947 vertices differ; mean 1.1e-5) | 1.81e-5 / 1.69e-5 |
| same padding rows for the same patch (`_eval_patch_seeded_padding.py`) | **6.0e-8** (float32 round-off) | 1.923693e-5 / 1.923783e-5 |

With the padding fixed, cap and sphere agree to round-off on every vertex that is 4 or
more rings from the border; rings 0-3 differ by up to 1.6e-3. So the border has no effect
inside `r_read`, and the whole cap-against-sphere difference of the normal pipeline comes
from the random padding described below.

Things to know:

- The inference accepts an open mesh: no failure at the border, every vertex is reached.
- **The evaluation is not deterministic per vertex.** Patches are padded with randomly
  chosen duplicate rows (`DataSets/utils/training_patches_helpers.py`, `np.random.choice`
  on the global numpy generator). The reduction from the saved 72 rows to the model's 60
  keeps the visited rows and fills the rest from unvisited and duplicate rows, and the
  centroid of the rows that survive sets the per-patch scale (`max_dist`, 4.7 % apart in the
  case that was traced). Three runs on the SAME sphere and source that differ only in these
  draws (`_eval_reseeded_padding.py`): mean error 1.51e-5, 1.64e-5, 1.46e-5; they differ
  from each other by 1.0-1.2e-5 per vertex on average (largest 1.1e-4). A run is
  reproducible only because the seed is fixed (CPU and GPU runs with seed 42 agree to
  1e-9). A cap consumes the generator differently, so it cannot equal its sphere vertex by
  vertex; means over the read-out region agree within this run-to-run spread.
- The Stage-1 normalization factor is a mean over the whole evaluated mesh. It differs
  between cap and sphere by 3e-5 (relative); forcing the sphere's value on the cap changes
  no prediction (`check_cap_inference.py --sphere_norm`).

# Plan — Recursive KNN (KNNᵢ,ₖ) Neighborhood Option

**Date:** 2026-06-18
**Author:** Claude + rotem
**Source:** Huberman, Bracha, Kimmel — *"Deep Accurate Solver for the Geodesic
Problem"* (arXiv:2602.22275v1), §5.3 Eq (15)
(`report_presentation/notebooklm_2026-05-28/2602.22275v1.pdf`)
**Files primarily touched:**
[GenerateData/utils/data_generation_utils.py](../GenerateData/utils/data_generation_utils.py),
[geodesic_propagation/input_builder.py](../geodesic_propagation/input_builder.py)

---

## Goal

Add a new, opt-in neighborhood-construction option — **recursive KNN** — that
reproduces the article's local-support definition (Eq 15):

```
KNN_{1,k}(p) = KNN_k(p)
KNN_{i+1,k}(p) = KNN_{i,k}(p) ∪ ( ∪_{p_j ∈ KNN_{i,k}(p)} KNN_{1,k}(p_j) )
```

The article's key idea: use a **fixed small k** (they use k=6, e.g. KNN₃,₆ for the
3-ring solver support and KNN₁,₆ for wavefront updates) and grow the neighborhood
by **recursion depth i**, which mimics the intrinsic mesh ring far better than one
large single-shot KNN₁,ₖ (which grabs Euclidean shortcuts across the surface).

Must work with **both** Euclidean and (two-stage symmetric) **Mahalanobis** ring-1.

### Key observation (why this is "thin reuse")
The existing
[`get_neighborhood_by_ring(point, ring, ring1_nbrs)`](../GenerateData/utils/data_generation_utils.py#L486-L528)
**already computes exactly KNNᵢ,ₖ** when `ring1_nbrs = KNNₖ`: ring-2 unions the
ring-1 sets of each ring-1 member, ring-3 unions again, etc. Algebraically its
ring-3 output equals Eq 15's `KNN_{3,k}` (because `∪_{p_j∈ring1} KNN₁(p_j)` is
the ring-2 shell, already in the accumulated union — verified by hand). So the
**only** thing the recursive option needs to do differently from the current
code is: set ring-1's k to a small `recursive_k` (e.g. 6) and **bypass the
adaptive binary-search branch**. The recursion machinery already exists.

---

## Decisions (confirmed with user 2026-06-18 — 20 questions)

| # | Decision | Choice |
|---|----------|--------|
| 1 | Selection mechanism | **Boolean `use_recursive_knn` flag** (works with Euclidean + Mahalanobis) |
| 2 | Size control | **Paper-exact KNNᵢ,ₖ** — fixed small k + fixed depth (no target-size search) |
| 3 | Implementation style | **Thin reuse** of the existing ring-expansion path |
| 4 | Mahalanobis ring-1 | **Reuse the two-stage symmetric** Mahalanobis (Euclidean pool → symmetric re-rank) |
| 5 | Tracks | **Both** polynomial + TOSCA-Gaussian (mesh-vertex track excluded — uses topology) |
| 6 | Inference | **Both** patch-generation AND FM inference (`input_builder.py`) |
| 7 | Config strategy | **Add keys to existing configs, default off** (no separate variant dir) |
| 8 | Default | **Fully backward-compatible** — absent keys ⇒ unchanged behavior |
| 9 | `recursive_k` default | **6** (paper value) |
| 10 | `recursive_levels` default | **3** (paper value) |
| 11 | rings / size_mapping interplay | **Reuse `rings` as recursion depths; keep `ring_size_mapping` padding caps** |
| 12 | `symmetrize_neighbors` | **Honor it** — same as other methods |
| 13 | Test location | **GenerateData/tests** |
| 14 | Test depth | **Unit + tiny smoke** (no large real-data run) |
| 15 | Correctness checks | **Eq 15 exact, Maha differs, backward-compat, train==inference** |
| 16 | Run env | **CPU via srun (geo_splat) first, then fast tests on GPU** |
| 17 | Plan file | **Yes** (this file) |
| 18 | Done bar | **Implement + pass new tests** |
| 19 | Git | **Current branch `merge-upstream`, no commits unless asked** |
| 20 | Docs | **GenerateData/, DataSets/, geodesic_propagation/, root CLAUDE.md** |

### Reconciliation of #10 vs #11
Since `rings: [2,3]` drives the per-ring patch loop (`get_neighborhood_by_ring`
is called once per ring entry), the `rings` entries ARE the recursion depths `i`:
ring-2 patch → KNN₂,₆, ring-3 patch → KNN₃,₆. So `recursive_k` sets ring-1's k and
`recursive_levels` is a **documented default/cap** (defaults to 3) used when no
`rings` list is driving the loop (e.g. as a sanity check / for inference where a
single `ring` is used from the checkpoint YAML). `recursive_levels` does not need
to override `rings`; if set, we warn when `max(rings) != recursive_levels`.

---

## Algorithm detail

### Core change — `GenerateData/utils/data_generation_utils.py`

Add three params to **both**
[`get_all_points_nbrs_all_rings`](../GenerateData/utils/data_generation_utils.py#L754)
and
[`get_all_points_nbrs_single_ring`](../GenerateData/utils/data_generation_utils.py#L822):

```python
use_recursive_knn: bool = False,
recursive_k: int = 6,
recursive_levels: int = 3,   # documented default/cap; rings drives actual depth
```

New precedence at the top of the ring-1 computation (BEFORE the adaptive check):

```python
if use_recursive_knn:
    # Paper-exact KNN_{i,k}: ring-1 = KNN with a small fixed recursive_k
    # (Euclidean OR two-stage symmetric Mahalanobis); higher rings come from
    # the existing recursive union (get_neighborhood_by_ring == Eq 15).
    ring1_nbrs, mean_dist, per_point_dist = ring1_neighbors_gaussians(
        vertices,
        n_neighbors=recursive_k,
        use_mahalanobis=use_mahalanobis,
        gaussian_scales=gaussian_scales,
        gaussian_rotations=gaussian_rotations,
        symmetrize=symmetrize,
        candidate_factor=candidate_factor,
    )
elif adaptive_target_ring is not None and adaptive_target_neighbors is not None:
    ... existing adaptive ...
else:
    ... existing fixed ...
```

Everything downstream (ring2/ring3/ring4 via `get_neighborhood_by_ring`) is
**unchanged** — it already produces KNNᵢ,ₖ. Update the module docstring with a
"Recursive KNN" section.

### Inference — `geodesic_propagation/input_builder.py`

1. In `__init__` (~line 216) read:
   ```python
   use_recursive_knn = _cfg.get('use_recursive_knn', False)
   recursive_k = _cfg.get('recursive_k', 6)
   symmetrize_neighbors = _cfg.get('symmetrize_neighbors', False)
   candidate_factor = _cfg.get('mahalanobis_candidate_factor', 8)
   ```
   and forward to `_compute_neighborhoods(...)`.
2. In `_compute_neighborhoods` add `use_recursive_knn=False, recursive_k=6,
   symmetrize=False, candidate_factor=8` params and a **first** branch:
   ```python
   if use_recursive_knn:
       ring1_nbrs, mean_nn_dist, per_point_nn_dist = ring1_neighbors_gaussians(
           vertices=self.positions, n_neighbors=recursive_k,
           use_mahalanobis=use_mahalanobis,
           gaussian_scales=self.scales if use_mahalanobis else None,
           gaussian_rotations=self.rotations if use_mahalanobis else None,
           symmetrize=symmetrize, candidate_factor=candidate_factor)
   elif adaptive_target_ring is not None and ...:
       ...
   ```
   Then `get_neighborhood_by_ring(i, self.ring, ring1_nbrs)` (self.ring from the
   checkpoint YAML) yields KNN_{self.ring, recursive_k} — consistent with training.

This guarantees the **two-stage normalization consistency** the project requires:
a model trained on recursive-KNN patches gets the identical neighborhood graph at
FM inference.

---

## Config plumbing (default off — fully backward-compatible)

1. **argparse** in both
   [DataSets/create_gaussian_training_patches.py](../DataSets/create_gaussian_training_patches.py)
   and [DataSets/create_tosca_training_patches.py](../DataSets/create_tosca_training_patches.py):
   - `--use_recursive_knn` (store_true)
   - `--recursive_k` (int, default 6)
   - `--recursive_levels` (int, default 3)
2. **`merge_config_with_args`** in
   [DataSets/utils/training_patches_helpers.py](../DataSets/utils/training_patches_helpers.py):
   - add `'recursive_k'`/`'recursive_levels'` to `config_mapping` + the int-merge
     branch; add `'use_recursive_knn'` to the boolean-merge branch.
3. **Call sites** (forward the three new args):
   - `create_gaussian_training_patches.py:647-661`
   - `create_tosca_training_patches.py:643-657` (point-cloud path only; mesh path
     untouched)
   - Print a one-line "Recursive KNN: KNN_{rings}, k=recursive_k" status.
4. **Configs** (add keys, default off, so the schema supports them):
   - Polynomial: `configs/polynomial/new_data_4_sources/{paraboloid,saddle,hyperbolic_paraboloid,combined_polynomial}_all.yaml`
   - TOSCA: `configs/tosca/subdivide/tosca_cat_ncc_3d.yaml` (+ the combined tosca config if present)
   - Add:
     ```yaml
     use_recursive_knn: false   # paper KNN_{i,k} recursive neighborhood (Eq 15)
     recursive_k: 6             # fixed small ring-1 k, recursively expanded
     recursive_levels: 3        # depth cap; `rings` drives the actual depths
     ```

---

## Files to change

| File | Change |
|------|--------|
| `GenerateData/utils/data_generation_utils.py` | Add `use_recursive_knn`/`recursive_k`/`recursive_levels` to `get_all_points_nbrs_all_rings` + `get_all_points_nbrs_single_ring`; new precedence branch; module docstring |
| `geodesic_propagation/input_builder.py` | Read 4 config keys in `__init__`; add recursive branch + params to `_compute_neighborhoods` |
| `DataSets/create_gaussian_training_patches.py` | 3 argparse args + forward at call site + status print |
| `DataSets/create_tosca_training_patches.py` | same (point-cloud path) |
| `DataSets/utils/training_patches_helpers.py` | `merge_config_with_args` mapping (2 int + 1 bool) |
| `DataSets/configs/polynomial/new_data_4_sources/*.yaml` | add 3 keys (off) |
| `DataSets/configs/tosca/subdivide/*.yaml` | add 3 keys (off) |
| `GenerateData/tests/test_data_generation_utils.py` | new `TestRecursiveKNN` class |
| `GenerateData/CLAUDE.md`, `DataSets/CLAUDE.md`, `geodesic_propagation/CLAUDE.md`, `CLAUDE.md` | doc the option |

---

## Tests — `GenerateData/tests/test_data_generation_utils.py` (new `TestRecursiveKNN`)

Run via `GenerateData/tests/run_tests.sh` (SLURM + `geo_splat`).

1. **Eq 15 exact (Euclidean)**: build ring-1 = KNN₆ on a small synthetic cloud;
   assert `get_all_points_nbrs_single_ring(..., use_recursive_knn=True,
   recursive_k=6, ring=2)` ring-2 == manual `KNNₖ ∪ (∪ neighbors-of-neighbors)`;
   and ring-3 ⊇ ring-2 (monotonic growth with i).
2. **recursive_k controls ring-1 size**: ring-1 has exactly `recursive_k`
   neighbors per point (directed graph, before symmetrize).
3. **Mahalanobis path differs**: with anisotropic Gaussians the recursive
   Mahalanobis neighborhood runs and differs from the Euclidean one on ≥1 point.
4. **Backward-compat**: `use_recursive_knn=False` ⇒ output byte-identical to the
   current `get_all_points_nbrs_*` (same seed/inputs).
5. **Train==inference**: `GaussianInputBuilder` (recursive config) produces the
   same `ring1_neighbors` / `ring_neighbors[p]` as the patch-gen path for the same
   points (import `geodesic_propagation.input_builder`, small synthetic cloud).
6. **Tiny smoke**: end-to-end `create_gaussian_training_patches`-style call on a
   tiny synthetic Gaussian set with `use_recursive_knn=True` produces a valid,
   non-empty patch array (or, if a full pipeline is too heavy, generate examples
   via `generate_training_examples` with recursive rings).
7. Existing tests stay green.

---

## Risks / notes

- **No behavior change to existing datasets** — recursive KNN is strictly opt-in;
  every existing config omits the keys and keeps the adaptive/fixed path.
- `recursive_k=6` ring-1 is *small*; ring-3 sizes will differ from the tuned
  adaptive 128/192. `ring_size_mapping` padding caps still apply — re-check ring
  sizes vs caps before trusting generated patches (**Suspicious Data Policy**).
- Inference path currently does **not** forward `symmetrize` for the
  adaptive/fixed branches (pre-existing). We forward it for the **recursive**
  branch so train==inference holds for the new option; we leave the other
  branches as-is (out of scope).
- The mesh-vertex track (`input_type: mesh`) is untouched — it uses mesh topology,
  not KNN.

---

## Status

- [x] Plan approved (20-question Q&A, 2026-06-18)
- [x] Core recursive branch in `data_generation_utils.py`
- [x] Config plumbing (argparse + merge + call sites, both tracks)
- [x] Inference wiring in `input_builder.py`
- [x] Config keys added (off) to representative configs
- [x] `TestRecursiveKNN` added + green (CPU via srun, then GPU fast)
- [x] Docs updated (4 CLAUDE.md)
- [x] Final report (below)

---

## Final Report (2026-06-18)

### What changed

- **Core** — [GenerateData/utils/data_generation_utils.py](../GenerateData/utils/data_generation_utils.py):
  added `use_recursive_knn` / `recursive_k` / `recursive_levels` params to
  `get_all_points_nbrs_all_rings` and `get_all_points_nbrs_single_ring`. When
  `use_recursive_knn` is set, ring-1 is computed with the small fixed
  `recursive_k` via `ring1_neighbors_gaussians` (Euclidean OR two-stage symmetric
  Mahalanobis), and the **existing** `get_neighborhood_by_ring` recursion yields
  KNNᵢ,ₖ (= Eq 15, verified by a from-scratch reference in the tests). The new
  branch takes precedence over the adaptive binary search; `symmetrize` /
  `candidate_factor` are forwarded. Module docstring gained a "Recursive KNN"
  section. **No change to the recursion machinery itself** (thin reuse).
- **Patch generation** —
  [create_gaussian_training_patches.py](../DataSets/create_gaussian_training_patches.py)
  and [create_tosca_training_patches.py](../DataSets/create_tosca_training_patches.py):
  `--use_recursive_knn` / `--recursive_k` / `--recursive_levels` args, forwarded
  at the `get_all_points_nbrs_all_rings` call sites, plus a status print.
  [training_patches_helpers.py](../DataSets/utils/training_patches_helpers.py)
  `merge_config_with_args`: mapped the 2 ints + 1 bool.
- **Inference** — [geodesic_propagation/input_builder.py](../geodesic_propagation/input_builder.py):
  reads the 4 keys (`use_recursive_knn`, `recursive_k`, `symmetrize_neighbors`,
  `mahalanobis_candidate_factor`) in `__init__`, forwards to
  `_compute_neighborhoods`, which gained a recursive branch (precedence over
  adaptive). Guarantees the inference neighborhood == the recursive-KNN training
  neighborhood (asserted by `test_train_equals_inference`).
- **Configs** (off-default, fully backward-compatible): 4 polynomial
  `new_data_4_sources/*.yaml` + 2 TOSCA `subdivide/*ncc_3d*.yaml` gained the 3
  keys with `use_recursive_knn: false`. Any other config opts in by adding them.
- **Tests** — [GenerateData/tests/test_data_generation_utils.py](../GenerateData/tests/test_data_generation_utils.py):
  new `TestRecursiveKNN` (9 tests): ring-1 size == recursive_k; Eq 15 exact for
  ring-2 and ring-3 (vs a from-scratch recursion); monotonic growth with depth;
  Mahalanobis path runs, satisfies Eq 15, and differs from Euclidean on
  anisotropic Gaussians; backward-compat identity when off; precedence over
  adaptive; **train==inference** (via `GaussianInputBuilder`); end-to-end
  **smoke** (recursive neighborhoods → valid `build_input` patch).
- **Docs** — `GenerateData/CLAUDE.md`, `DataSets/CLAUDE.md`,
  `geodesic_propagation/CLAUDE.md`, root `CLAUDE.md`.

### Test results

- **CPU via srun (`geo_splat`)**: `TestRecursiveKNN` → **9 passed**.
- **GPU via srun**: full `test_data_generation_utils.py` → **83 passed** (no
  regressions; the 3 `TestBuildCovarianceMatrices` cases that fail CPU-only — a
  pre-existing `strip_symmetric` cuda hardcode — pass on GPU).
- **GPU regression**: `geodesic_propagation/tests/test_input_builder.py` →
  **58 passed, 1 failed**. The single failure
  (`TestVisitedFiltering::test_no_visited_gives_at_most_one_valid`) is
  **pre-existing** and unrelated to this change — independently confirmed by
  stashing the recursive-KNN edits and re-running (still fails). It stems from
  earlier uncommitted branch work on the outlier-filter / `normalize_per_patch`
  path in `input_builder.py`, which this change does not touch.

### Notes / follow-ups for the user

- Recursive KNN is **strictly opt-in**; no existing dataset/experiment changes.
- `recursive_k=6` makes ring-1 small; ring-3 sizes differ from the tuned adaptive
  128/192. `ring_size_mapping` padding caps still apply — eyeball ring-size stats
  vs caps after generating recursive patches (**Suspicious Data Policy**).
- The pre-existing `test_no_visited_gives_at_most_one_valid` failure is worth a
  separate look (it predates this work).
- Git: changes left on `merge-upstream`, uncommitted (per request). During
  verification a `git stash` round-trip on `input_builder.py` produced a 1-line
  merge conflict that was resolved (kept the recursive version); the file and the
  rest of the staged set were verified intact (no stray conflict markers, suite
  green).

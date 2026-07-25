# Plan: SDF Subdivide Pipeline (sources-txt + tmux), Vanilla Binary-Search Mode, and Mode A vs C Comparison on cat0

---

## Metadata

| field                | value                                                                                              |
|----------------------|----------------------------------------------------------------------------------------------------|
| author               | Copilot (agent session)                                                                            |
| created              | 2026-05-17                                                                                         |
| status               | draft — awaiting user sign-off before implementation                                                |
| workspace            | `/home/rotem.shezaf/RaDe-GS`                                                                       |
| runtime env          | conda `geo_splat` (`/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python`)                       |
| GPU                  | mandatory — allocate via `srun --nodelist=gipdeep10 --gres=gpu:1` per [runtime_env.md](../memories/runtime_env.md) |
| supersedes / extends | [plan_sdf_improvements.md](../plan_sdf_improvements.md) (Modes A/B/C already implemented)            |
| related files        | [calculate_centers_sdf.py](../calculate_centers_sdf.py), [calculate_sdf.py](../calculate_sdf.py), [scripts/sdf/calculate_sdf_tmux_subdivide.sh](../scripts/sdf/calculate_sdf_tmux_subdivide.sh), [scripts/sdf/calculate_sdf_subdivide_all.sh](../scripts/sdf/calculate_sdf_subdivide_all.sh), [scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh](../scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh), [scripts/tosca/train_gaussians/train_tmux.sh](../scripts/tosca/train_gaussians/train_tmux.sh), [DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt](../DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt) |
| skill artefact       | `skills/analyze_sdf/SKILL.md` (new — Phase D output)                                                |

---

## TL;DR

Four deliverables, in order:

1. **Sources-txt driver for SDF.** Add a new bash `scripts/sdf/calculate_sdf_sources_txt.sh` that reads Gaussian-output paths from a txt file (same format as [`compute_geodesic_sources_txt.sh`](../scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh)) and runs [`calculate_sdf.py`](../calculate_sdf.py) per path, in a bounded parallel pool. Refactor [`scripts/sdf/calculate_sdf_tmux_subdivide.sh`](../scripts/sdf/calculate_sdf_tmux_subdivide.sh) to drive this new script with a `--sources_txt` argument defaulting to [`tosca_all_ncc_3d.txt`](../DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt).
2. **Tmux/srun wrapper for the geodesic sources-txt runner.** Add a new bash `scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt_tmux.sh` modelled on [`scripts/tosca/train_gaussians/train_tmux.sh`](../scripts/tosca/train_gaussians/train_tmux.sh) — allocates a GPU on `gipdeep10` via `srun`, attaches a long-lived tmux session, runs [`compute_geodesic_sources_txt.sh`](../scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh).
3. **New `search_mode='binary'` in [`calculate_centers_sdf.py`](../calculate_centers_sdf.py).** A vanilla α=τ binary search with the existing wide bracket but **without** the three-way split, fork second-bracket, or `_select_by_heuristic` machinery — strict two-interval midpoint refinement using cached endpoint esdf values. Surface as `--search_mode binary` in [`calculate_sdf.py`](../calculate_sdf.py).
4. **Mode-A vs Mode-C comparison on `cat0`** at the latest iteration of the existing `ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17` output. Run both modes, sweep Mode-C `K_LAP × K_EPS_LAP` if Mode A wins by RMSE > 5%, produce a single-page summary, and freeze the methodology into `skills/analyze_sdf/SKILL.md`.

---

## Phases

### Phase A — Sources-txt drivers and tmux wrappers *(item 2 in the request)*

Per user clarification (2026-05-19): **none** of the new scripts must pass
`--side_override` to [`calculate_sdf.py`](../calculate_sdf.py). Two parallel
script pairs are produced:

| pair       | inner runner                                       | tmux wrapper                                                  | search_mode forwarded                       |
|------------|----------------------------------------------------|---------------------------------------------------------------|---------------------------------------------|
| **generic**| `scripts/sdf/calculate_sdf_sources_txt.sh`         | `scripts/sdf/calculate_sdf_tmux_subdivide.sh`                 | none — caller controls via `--extra`        |
| **mode-c** | `scripts/sdf/calculate_sdf_sources_txt_mode_c.sh`  | `scripts/sdf/calculate_sdf_tmux_subdivide_mode_c.sh`          | hardcodes `--search_mode laplacian`         |

Neither pair emits `--side_override`. Mode-C runs use the default dispatch in
[`calculate_centers_sdf.py`](../calculate_centers_sdf.py) (which is `side_override=None`).

**A.1 — Generic inner runner `scripts/sdf/calculate_sdf_sources_txt.sh`.**
Modelled on the structure of [`compute_geodesic_sources_txt.sh`](../scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh).

CLI:
```
--sources_txt FILE        default: DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
--shapes LIST             optional comma filter (matches the shape segment in the path)
--animals LIST            optional, expanded via tosca_animal_map.sh
--max_parallel N          default 1   (each SDF job needs the whole GPU)
--skip_existing           skip if iteration_<N>/centers_sdf<suffix>.ply exists
--extra "ARGS"            forwarded verbatim to calculate_sdf.py
--dry_run                 print only
--sequential              alias for --max_parallel 1
```

Per non-blank/non-`#` line in `--sources_txt`:
- Treat the line as `MODEL_PATH` (a Gaussian output dir containing `point_cloud/`).
- Derive `SOURCE_PATH = dirname(MODEL_PATH)` (the `<light_id>` parent — verified against `tosca_all_ncc_3d.txt` paths which end in `…/light_0/sweep_uK`).
- Extract shape via regex `_texture/<shape>/…` for the optional `--shapes / --animals` filter (same regex pattern as the geodesic sources-txt runner).
- Skip if `point_cloud/` missing or if `--skip_existing` and the SDF PLY is already on disk.
- Build `python calculate_sdf.py -s $SOURCE_PATH -m $MODEL_PATH --eval $EXTRA`.

Logging: per-job log to `$MODEL_PATH/calculate_sdf.log`. Parallel pool copies the
`_PIDS / _reap_one / _throttle / _drain / _cleanup` helpers from
[`compute_geodesic_sources_txt.sh`](../scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh)
for a clean bounded-concurrency pool with per-job pass/fail summary. No merge
phase (SDF runs are independent).

**A.2 — Generic tmux wrapper `scripts/sdf/calculate_sdf_tmux_subdivide.sh`.**
- `--sources_txt FILE` defaults to `tosca_all_ncc_3d.txt`.
- Replace the inner `bash scripts/sdf/calculate_sdf_subdivide_all.sh …` invocation
  with `bash scripts/sdf/calculate_sdf_sources_txt.sh --sources_txt $SOURCES_TXT …`.
- Keep `--shapes / --animals / --extra / --dry_run / --node / --gpus / --cpus / --time / --session / --conda_env`.
- Defaults: `NODE=gipdeep10`, `SESSION_NAME=tosca_sdf_sources_txt`.
- Leaves [`scripts/sdf/calculate_sdf_subdivide_all.sh`](../scripts/sdf/calculate_sdf_subdivide_all.sh) on disk for backward compatibility.

**A.3 — Mode-C inner runner `scripts/sdf/calculate_sdf_sources_txt_mode_c.sh`.**
A thin wrapper that delegates to A.1 with two extras hardcoded:
- `--search_mode laplacian`
- `--output_suffix mode_c` (so Mode-C results don't overwrite the generic
  `centers_sdf.ply`; produces `centers_sdf_mode_c.ply`)

User-supplied `--extra "..."` is appended **after** these defaults, so the
caller can still override (e.g. `--extra "--output_suffix mode_c_klap0.75"`).

**A.4 — Mode-C tmux wrapper `scripts/sdf/calculate_sdf_tmux_subdivide_mode_c.sh`.**
Same shape as A.2 but inner command points at A.3 and defaults
`SESSION_NAME=tosca_sdf_mode_c`.

**A.5 — Documentation (in-file header).**
Every new script's header comment block (between `#!/bin/bash` and `set -e`)
must include:
- One-line description.
- USAGE line.
- OPTIONS table with defaults.
- For the Mode-C variants: a CONTRACT note "Forces --search_mode laplacian
  and --output_suffix mode_c; no --side_override is emitted (uses the default
  evaluator dispatch)."

**A.6 — Validation (Phase A).**

Static checks (no GPU, no srun):
1. `bash -n scripts/sdf/calculate_sdf_sources_txt.sh` — syntax OK.
2. `bash -n scripts/sdf/calculate_sdf_sources_txt_mode_c.sh` — syntax OK.
3. `bash -n scripts/sdf/calculate_sdf_tmux_subdivide.sh` — syntax OK.
4. `bash -n scripts/sdf/calculate_sdf_tmux_subdivide_mode_c.sh` — syntax OK.

Dry-run command-generation checks (on `cat0`, no execution):
5. `bash scripts/sdf/calculate_sdf_sources_txt.sh --shapes cat0 --dry_run`
   - Must list exactly **2** jobs (cat0/sweep_u17, cat0/sweep_u16 per [`tosca_all_ncc_3d.txt`](../DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt)).
   - Generated command must contain `-s …/light_0` and `-m …/sweep_uK`.
   - Must **NOT** contain `--side_override` or `--search_mode`.
6. `bash scripts/sdf/calculate_sdf_sources_txt_mode_c.sh --shapes cat0 --dry_run`
   - Same 2 jobs.
   - Generated command must contain `--search_mode laplacian --output_suffix mode_c`.
   - Must **NOT** contain `--side_override`.
7. `bash scripts/sdf/calculate_sdf_tmux_subdivide.sh --shapes cat0 --dry_run`
   - Echoes srun command with `--nodelist=gipdeep10 --gres=gpu:1`.
   - Inner cmd references `calculate_sdf_sources_txt.sh`.
8. `bash scripts/sdf/calculate_sdf_tmux_subdivide_mode_c.sh --shapes cat0 --dry_run`
   - Echoes srun command with `--nodelist=gipdeep10`.
   - Inner cmd references `calculate_sdf_sources_txt_mode_c.sh`.
   - Default session name is `tosca_sdf_mode_c`.

Live validation (gated — only after the four dry-runs pass):
9. `bash scripts/sdf/calculate_sdf_tmux_subdivide_mode_c.sh --shapes cat0`
   launched in tmux. Success criterion: `centers_sdf_mode_c.ply` appears under
   `…/cat0/…/sweep_u17/point_cloud/iteration_<N>/` and
   `…/sweep_u16/point_cloud/iteration_<N>/`; the `calculate_sdf.log` per output
   ends with `Floaters: K/N  finite: M` (the standard finish line from
   [`calculate_centers_sdf.py`](../calculate_centers_sdf.py)).

---

### Phase B — Tmux wrapper for the geodesic sources-txt runner *(item 2 in the request)*

**B.1 — New script `scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt_tmux.sh`.**
Modelled exactly on [`scripts/tosca/train_gaussians/train_tmux.sh`](../scripts/tosca/train_gaussians/train_tmux.sh).

CLI:
```
--node NAME                default: gipdeep10
--gpus N                   default: 1
--cpus N                   default: 10
--time HH:MM:SS            default: 12:00:00
--session NAME             default: tosca_geodesic_sources_txt
--conda_env NAME           default: geo_splat
--sources_txt FILE         default: DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt
--extra "ARGS"             forwarded to compute_geodesic_sources_txt.sh
--dry_run                  print only
```

Inner srun command:
```bash
srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$CPUS --time=$TIME --pty bash -c '
  cd $PROJECT_ROOT && \
  source $(conda info --base)/etc/profile.d/conda.sh && \
  conda activate $CONDA_ENV && \
  bash scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh \
    --sources_txt $SOURCES_TXT $EXTRA
'
```

Use the exact tmux `has-session` / `new-session -d` / `send-keys` block from [`train_tmux.sh`](../scripts/tosca/train_gaussians/train_tmux.sh). Echo a "Launched. Attach with: tmux attach -t $SESSION_NAME" footer.

**B.2 — Validation.**
1. `bash scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt_tmux.sh --dry_run` — prints node, srun command, session name; exits without launching.
2. Live run (out of scope for this plan to actually launch — gate behind explicit user "go").

---

### Phase C — Vanilla binary-search mode in [`calculate_centers_sdf.py`](../calculate_centers_sdf.py) *(item 3 in the request)*

**C.1 — Define semantics.**
Add a fourth `search_mode` value: `'binary'`. Semantically identical to Mode A's α=τ root but **without** the fork machinery:
- Initial bracket: `(p_left, p_right) = centers ∓ K_RADIUS_BRACKET · max_scale · n` (same as Mode A).
- Floater criterion: `esdf_left ≤ 0` OR `esdf_right ≥ 0` (no sign change in bracket). Identical to Mode A's `floater_A`.
- Each step: evaluate `esdf` at the midpoint; keep the half whose endpoints straddle zero. Cache endpoint esdf in lockstep with the endpoints. No three-way split, no fork.
- `fork_heuristic` is ignored when `search_mode == 'binary'`.
- Surface point = final midpoint; sign / sdf magnitude / outlier guard reuse the existing post-processing.

**C.2 — Implementation sketch.**
Insert a new branch in the `if resolved_mode == …` dispatch (after the existing three branches):
```python
elif resolved_mode == 'binary':
    floater_A = (esdf_left > 0) | (esdf_right < 0)  # reuse Mode-A criterion
    bs_l, bs_r = p_left.clone(), p_right.clone()
    eL, eR = esdf_left.clone(), esdf_right.clone()
    valid = ~floater_A
    for _ in range(n_binary_steps):
        if not valid.any(): break
        q_mid = (bs_l[valid] + bs_r[valid]) / 2.0
        e_mid = eff_sdf_at(q_mid)
        # keep half straddling zero: eL<0,eR>0 invariant.
        # If e_mid >= 0 → new right endpoint; else new left.
        go_left = e_mid >= 0
        bs_r[valid] = torch.where(go_left.unsqueeze(-1), q_mid, bs_r[valid])
        eR[valid]   = torch.where(go_left, e_mid, eR[valid])
        bs_l[valid] = torch.where(~go_left.unsqueeze(-1), q_mid, bs_l[valid])
        eL[valid]   = torch.where(~go_left, e_mid, eL[valid])
    surface_pt = torch.where(valid.unsqueeze(-1), (bs_l + bs_r) / 2.0, surface_pt)
```

Aggregate-floater block: extend the `if resolved_mode == 'derivative' / 'laplacian' / else` ladder with a `'binary'` arm that prints "Mode binary".

**C.3 — CLI plumbing.**
- [`calculate_sdf.py`](../calculate_sdf.py) line ~251: extend `choices=['alpha','derivative','laplacian']` → `choices=['alpha','derivative','laplacian','binary']`. Update help string.
- Default dispatch (when `search_mode is None`) is unchanged — `binary` must be opt-in to avoid silently changing existing behaviour.

**C.4 — Validation.**
Single-shape smoke test on `cat0` (see Phase D for the harness). Expected: `binary` SDF distribution roughly matches Mode A on points where Mode A does not fork; differs only on the ~few-percent forked rows (Mode A's pre-refactor "sharpest interval" tie-break is exactly this vanilla two-interval refinement applied per side).

---

### Phase D — Mode A vs Mode C on `cat0` *(item 4 in the request)*

**Target output:** `TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0/sweep_u17` (one of the two cat0 entries in [`tosca_all_ncc_3d.txt`](../DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt); the other is `sweep_u16` — use as a cross-check if time permits).

**D.1 — Reference metric.**
Reuse [`test_sdf_accuracy.py`](../test_sdf_accuracy.py) for RMSE / MAE / sign-accuracy vs the GT TOSCA mesh, and [`analyze_sdf_correlation_tosca.py`](../analyze_sdf_correlation_tosca.py) for correlation plots. No new metric script.

**D.2 — Initial A vs C run (default hyperparams).**
```bash
SRC=TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/cat0/high_res_subdivide_butterfly_3/light_0
MODEL=$SRC/sweep_u17

# Mode A (default fork heuristic 'furthest')
python calculate_sdf.py -s $SRC -m $MODEL --eval \
  --side_override above --search_mode alpha --output_suffix mode_a

# Mode C
python calculate_sdf.py -s $SRC -m $MODEL --eval \
  --side_override all_cameras --search_mode laplacian --output_suffix mode_c
```

Then for each: `python test_sdf_accuracy.py --centers_sdf_ply $MODEL/point_cloud/iteration_<N>/centers_sdf_mode_<x>.ply --mesh <GT mesh path>` → JSON metrics.

**D.3 — Decision rule.**
- If `RMSE_A ≤ 1.05 · RMSE_C` AND `sign_acc_A ≥ sign_acc_C`: declare **Mode A** the winner for `cat0`. Stop.
- Else if `RMSE_C ≤ 1.05 · RMSE_A` AND `sign_acc_C ≥ sign_acc_A`: declare **Mode C** the winner. Stop.
- Otherwise: enter Phase D.4 (Mode C tuning).

**D.4 — Mode C hyperparameter sweep (only if D.3 inconclusive).**
2D grid sweep `K_LAP × K_EPS_LAP` via the existing env-var hooks `RADEGS_K_LAP`, `RADEGS_K_EPS_LAP`:
- `K_LAP ∈ {0.35, 0.5, 0.75, 1.0}`
- `K_EPS_LAP ∈ {0.15, 0.25, 0.4}`
- 12 runs total. Per run: produce `centers_sdf_mode_c_klap{K}_keps{E}.ply`, run [`test_sdf_accuracy.py`](../test_sdf_accuracy.py), collect (K_LAP, K_EPS_LAP, RMSE, MAE, sign_acc, valid_lap_frac).
- Pick the (K_LAP, K_EPS_LAP) maximising sign_acc subject to RMSE ≤ best+5%.
- Re-run decision rule D.3 against Mode A.

**D.5 — Output artefacts (under `analysis/sdf_mode_a_vs_c_cat0/`).**
- `metrics.json` — per-mode `{rmse, mae, sign_acc, valid_frac, n_floaters, hyperparams}`.
- `summary.md` — one-page table + winner declaration + the exact reproduction commands.
- `tune_grid.csv` (only if D.4 ran) — full grid.
- All artefacts are under the repo so the user has access; commit-eligible.

**D.6 — Skill file `skills/analyze_sdf/SKILL.md`.**
Freeze the D.2–D.5 methodology into a reusable skill the agent can re-invoke:
```
---
name: analyze_sdf
description: Compare alpha-SDF search modes (alpha / derivative / laplacian / binary)
             on a single Gaussian-splatting output against GT mesh / analytic surface.
             Produces RMSE / MAE / sign-accuracy and a winner declaration. Triggers a
             hyperparameter sweep for the losing mode only when results are within 5%.
---

# Methodology
1. Required inputs: MODEL_PATH (Gaussian output dir), SOURCE_PATH, GT_MESH or surface_type.
2. Run calculate_sdf.py once per mode with --output_suffix mode_<x>.
3. Run test_sdf_accuracy.py per resulting PLY → metrics JSON.
4. Apply the 5% RMSE / sign-accuracy decision rule.
5. If tied, sweep losing mode's hyperparams (Mode C: K_LAP × K_EPS_LAP env vars;
   Mode B: K_DERIV × K_EPS_DERIV; Mode A: fork_heuristic).
6. Emit analysis/<scene>/{metrics.json, summary.md, tune_grid.csv?}.

# Hyperparameter env-var hooks
- RADEGS_K_RADIUS_BRACKET (Mode A/Binary bracket radius, default 8.0)
- RADEGS_K_LAP            (Mode C bracket half-width, default 0.5)
- RADEGS_K_EPS_LAP        (Mode C stencil step, default 0.25)
```

---

## Out of Scope

- Changing `evaluage_alpha` / `evaluage_alpha_surface_aware`.
- Removing or deprecating [`scripts/sdf/calculate_sdf_subdivide_all.sh`](../scripts/sdf/calculate_sdf_subdivide_all.sh) — keep for backward compat.
- Re-running the geodesic computation as part of this plan (Phase B is wrapper-only; live execution is gated).
- Extending Mode B or Mode A semantics (binary is a new mode, not a modification of A).

## Verification Checklist (consolidated)

- [ ] `bash scripts/sdf/calculate_sdf_sources_txt.sh --sources_txt … --dry_run` prints expected job list.
- [ ] `bash scripts/sdf/calculate_sdf_tmux_subdivide.sh --dry_run` shows srun + tmux send-keys plan.
- [ ] `bash scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt_tmux.sh --dry_run` shows srun + tmux send-keys plan.
- [ ] `--search_mode binary` accepted by [`calculate_sdf.py`](../calculate_sdf.py); produces `centers_sdf.ply` with finite SDF on a sanity test.
- [ ] `analysis/sdf_mode_a_vs_c_cat0/summary.md` exists with metrics + winner.
- [ ] `skills/analyze_sdf/SKILL.md` exists with the methodology.

## Open Questions (please confirm before I implement)

1. **Sources_txt for SDF**: should the new `calculate_sdf_sources_txt.sh` default to [`tosca_all_ncc_3d.txt`](../DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt) (current draft) or require explicit `--sources_txt`? I propose **default = `tosca_all_ncc_3d.txt`** to mirror the tmux wrapper's "just run it all" UX. Confirm or override.
2. **GPU vs parallel pool**: SDF runs need a single GPU each — running 4 in parallel will serialise on the GPU. I propose `--max_parallel 1` as default for the SDF sources-txt driver (vs 4 for geodesic, which is CPU-bound). OK?
3. **Cat0 GT mesh path**: needed for Phase D.2 `test_sdf_accuracy.py`. I'll pull it from the existing TOSCA processed root used by [`compute_geodesic_sources_txt.sh`](../scripts/tosca/subdivide/geodesic/compute_geodesic_sources_txt.sh) (`TrainData/TOSCA/processed/cat0/...`). Confirm that's the right ground truth for SDF evaluation, or point me to a different mesh.
4. **Mode-C decision tie-break**: my draft uses RMSE+sign-accuracy. If you prefer correlation (from [`analyze_sdf_correlation_tosca.py`](../analyze_sdf_correlation_tosca.py)) as the decisive metric, say so and I'll swap.

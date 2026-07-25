---
name: embed-geodesic-pipeline
description: >-
  End-to-end driver for the RaDe-GS TOSCA Gaussian-track ground-truth pipeline:
  given a sources .txt of sweep paths, it (1) builds the embedded mesh (isotropic
  protected remesh by default; butterfly subdivision as an opt-in), (2) validates
  mesh quality (slivers, holes-vs-GT, connected components, Gaussian-pin integrity),
  (3) computes geodesic GT with the VTP solver and barycentric transfer to ALL
  Gaussians, and (4) validates the geodesic (completeness, symmetry, triangle
  inequality, Inf). Use this skill WHENEVER the user wants to create embedded meshes
  and then compute/validate geodesic ground truth for a set of TOSCA ncc_3d sweeps —
  e.g. "embed and run geodesic for these sweeps", "build meshes and geodesic for the
  new cat/dog sweeps", "run the full embed→geodesic pipeline", "generate GT for the
  _new sweeps", "make embedded meshes then geodesic and validate", or any request that
  chains mesh embedding + geodesic GT + validation on the TOSCA Gaussian track. This is
  the Gaussian/sweep track (embeds Gaussians into the GT mesh); for the pure mesh-vertex
  track use launch-mesh-geodesic instead.
---

# embed-geodesic-pipeline

Orchestrates the four stages of TOSCA Gaussian-track GT generation over a list of
sweeps. It is a **thin wrapper** over the project's existing, battle-tested stage
scripts — its value is sequencing them safely with **dry-run previews** and
**checkpoint gates** so the heavy compute (remesh, geodesic) only launches after the
cheaper stages (embed, validate) look right.

## When to reach for this
The user has a set of TOSCA `ncc_3d` sweeps (usually a per-animal `_new`/`_sdf` or
`tosca_all_ncc_3d.txt` sources file) and wants embedded meshes **and** geodesic GT
**and** the validation that proves they're correct. Running the four stages by hand
is error-prone (wrong order, no gate before a multi-hour geodesic launch, forgetting
to validate). This skill makes the whole chain one command with safe defaults.

## The driver

```bash
bash .claude/skills/embed-geodesic-pipeline/scripts/run_pipeline.sh \
    --sources DataSets/configs/tosca/subdivide/gaussian_sources/tosca_cat_ncc_3d_new.txt \
    --method isotropic --num_sources 64 --current_sources 32 --dry_run
```

Always start with `--dry_run` to preview every stage's commands and the sweep count.
Drop `--dry_run` to execute; in `--stage all` the driver **pauses between stages** and
asks before continuing (pass `--yes` to run unattended, e.g. in a tmux job).

### Options
| Flag | Default | Meaning |
|------|---------|---------|
| `--sources FILE` | (required) | txt of sweep paths (comments `#` and blanks ignored) |
| `--method {isotropic,butterfly}` | `isotropic` | mesh refinement. Isotropic is the validated default (fewest slivers, MMP-safe). Butterfly (`GenerateData/tools/butterfly_embed.py`) is an opt-in alternative that retains 100% of Gaussians but produces more slivers — only choose it deliberately. |
| `--embed_before {1,2}` | `1` | butterfly only: embed/lock Gaussians this many levels before max |
| `--num_sources N` | `64` | FPS sources for the geodesic |
| `--current_sources N` | `32` | nested FPS subset (e.g. 32 of 64) |
| `--nodes "a,b,c"` | auto | SLURM node list for the geodesic stage |
| `--stage S` | `all` | run one stage: `embed`, `validate-mesh`, `geodesic`, `validate-geodesic` |
| `--pilot` | off | geodesic with **1 source** only (the Step-8 sanity pilot) |
| `--dry_run` | off | print commands, run nothing; stops at the first gate |
| `--yes` | off | auto-proceed through gates (unattended runs) |

## Recommended flow (matches the validated pipeline)
1. **Dry-run** the whole thing: `--dry_run`. Confirm sweep count + commands.
2. **Embed + validate-mesh** first (cheap, catches bad inputs):
   `--stage embed` then `--stage validate-mesh`. Read `_pipeline_mesh_validation.md`.
   Expect: 0 sentinel holes mismatches, `gaussian_pin_err≈0`, slivers within tolerance.
3. **Geodesic pilot**: `--stage geodesic --pilot` (1 source). Then validate the `.vtp`/
   partials look sane (distances increase from the source, no skipped regions).
4. **Full geodesic**: `--stage geodesic --num_sources 64 --current_sources 32`.
5. **Validate-geodesic**: `--stage validate-geodesic`, then the `validate-geodesic` skill
   for the full deep report (1M triangle-inequality triples, NN-Euclidean, Inf fraction).

## What each stage actually calls
- **embed** → `geodesic/create_embedded_meshes_sources_txt.sh` (embed Gaussians into the
  GT mesh) **+** `protected_remesh/dispatch_remesh_all.sh --method <m>` (refinement).
- **validate-mesh** → `protected_remesh/validate_all.py` (recognizes both isotropic
  `protected_remesh_stats.json` and butterfly `butterfly_embed_stats.json`).
- **geodesic** → `geodesic/compute_geodesic_sources_txt.sh` (full) or
  `geodesic/run_geodesic_one_source_all_srun.sh` (`--pilot`). VTP solver; barycentric
  transfer handles the ~0.04% Gaussians a remesh may drop (proven — they still get a
  correct interpolated geodesic, see `scripts/.../test_barycentric_dropped_gaussians.py`).
- **validate-geodesic** → `geodesic/step7b_validate_2026-05-22.py` + the `validate-geodesic`
  skill.

## Conventions & gotchas
- **Conda env `geo_splat`** is required; the driver calls the env's python directly.
- **One srun, split GPUs** is irrelevant here — these stages are CPU-bound; one srun per
  output (geodesic) / per shape (remesh) is correct.
- **Never skip validate-mesh before geodesic.** Slivers hang the MMP solver; the gate
  exists so you see the sliver report before committing hours of geodesic compute.
- **Method choice is sticky downstream.** If you embed with butterfly, the geodesic runs
  on that mesh — keep `--method` consistent across stages for a given sources file.
- After any mesh change, stale geodesic caches must be rebuilt; the geodesic stage keys
  off the sweep's `geodesic_distance/` — clean it first if re-running a changed mesh.

See `plans/plan_butterfly_embed_tosca_2026-06-24.md` for the full design and the
isotropic-vs-butterfly comparison that set `isotropic` as the default.

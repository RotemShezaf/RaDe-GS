# One srun, split across GPUs — FM propagation eval

This documents a fix applied to the FM-propagation evaluation launchers on
**2026-06-04**, and the convention every multi-GPU "run many jobs" script in
this repo should follow.

## The bug

`run_eval_propagation_all.sh` used to launch **one background `srun` per shape**
inside a `--max_parallel` loop, each requesting the full GPU count:

```bash
GRES_FLAG="--gres=gpu:$GPUS"          # e.g. --gres=gpu:3
...
for shape in ...; do
    wait_for_slot                     # throttle to $MAX_PARALLEL
    srun --nodelist="$NODE" $GRES_FLAG --cpus-per-task=6 \
        bash -c "$PYTHON_CMD" > "$LOG_FILE" 2>&1 &   # one srun PER shape
done
```

With the launcher's real defaults (`--gpus 3 --max_parallel 3`) this requested

```
GPUS × MAX_PARALLEL = 3 × 3 = 9 GPUs
```

across **three separate SLURM allocations**, even though each Python process
uses exactly **one** GPU. Symptoms: jobs stuck `PENDING` waiting for 9 GPUs,
or three independent allocations fighting for resources on the node.

## The fix — one allocation, fan out over GPUs

Mirror the established pattern already used by
`scripts/tosca/benchmark/benchmark_tmux_ncc3d.sh` +
`scripts/tosca/benchmark/benchmark_sweep_ncc3d.sh`:

1. **The tmux launcher does exactly ONE `srun`.**
   `run_eval_propagation_tmux.sh` builds

   ```bash
   srun --nodelist=$NODE --gres=gpu:$GPUS --cpus-per-task=$((6*GPUS)) --time=$TIME --pty \
       bash -c 'cd <root> && conda activate geo_splat && \
                bash run_eval_propagation_all.sh --gpus $GPUS --max_parallel $GPUS ...'
   ```

2. **The worker runs INSIDE that allocation and never calls `srun`.**
   `run_eval_propagation_all.sh` detects the visible GPUs
   (`nvidia-smi -L`), keeps a pool of free GPU slots, and launches each shape
   as a plain background process pinned to one GPU:

   ```bash
   wait_for_slot          # block until a GPU is free (≤ GPUS running)
   _pop_gpu_slot          # take GPU id from the free pool
   CUDA_VISIBLE_DEVICES="$ASSIGNED_GPU" bash -c "$PYTHON_CMD" > "$LOG" 2>&1 &
   # ...slot released back to the pool when the job finishes
   ```

Inside an `srun --gres=gpu:N` allocation, `nvidia-smi` exposes exactly the N
allocated GPUs as indices `0..N-1`, so `CUDA_VISIBLE_DEVICES=<idx>` maps to a
real, dedicated GPU. Total GPU request is now **N (not N×M)**, and at most one
job runs per GPU.

### Result

| | GPUs requested | SLURM allocations | jobs per GPU |
|---|---|---|---|
| Before | `GPUS × MAX_PARALLEL` (9) | `MAX_PARALLEL` (3) | over-subscribed |
| After  | `GPUS` (3)               | 1                  | exactly 1 |

## Scope of the audit (scripts/tosca)

The whole `scripts/tosca` tree was audited for this anti-pattern
(background `srun --gres=gpu:$GPUS &` inside a `max_parallel` loop). **Only one
script had it:** `run_eval_propagation_all.sh` (now fixed).

Other `srun`-using scripts are intentionally different and were left as-is:

- **MMP / geodesic dispatchers** (`subdivide/geodesic/dispatch_*.sh`,
  `run_geodesic_one_source_all_srun.sh`, …) deliberately submit **one srun per
  source/shape as separate, independent cluster jobs**. They are CPU-only
  (`--cpus-per-task=N`, no `--gres=gpu`) and *want* N allocations spread across
  nodes — that is the correct design for MMP, not the bug above.
- **Single-job launchers** (`run_eval_propagation.sh`, `evaluate_geodesic.sh`,
  `evaluate_model_vs_gt.sh`, …) run exactly one `srun --pty`. No loop.
- **Benchmark / train / render `*_tmux.sh`** already use the one-srun +
  `CUDA_VISIBLE_DEVICES` pool convention.

## Related fix — `--skip_existing` keys off the RESULT, not the log

Same date, same scripts. The old skip test was:

```bash
if [ "$SKIP_EXISTING" = true ] && [ -f "$LOG_FILE" ]; then ... skip ... fi
```

`$LOG_FILE` is created the instant a run starts (`srun ... > "$LOG_FILE"`), so an
**interrupted** run leaves a stub log behind and the next `--skip_existing` run
skipped it forever — even though it never produced a result. Conversely a shape
with a complete result but no log (e.g. produced by a different launcher) was
needlessly re-run.

Now the skip decision lives in `geodesic_propagation/run_eval_propagation.py`
(`--skip_existing`), which checks the **final result artifact**
`propagation_debug.npz` (written last) in its own computed output dir:

- result `.npz` present → skip (print `[skip_existing] complete result already exists`, exit 0).
- result `.npz` absent (fresh **or** interrupted) → run.

The bash worker no longer tests the log file. It only forwards `--skip_existing`
to the Python (so the path logic lives in one place, immune to the
`build_eval_output_dir` / `infrastructure.save_dir` path rules), and classifies a
finished job as `[SKIPPED]` vs `[COMPLETED]` by grepping that marker from the log.
With the launcher default `SKIP_EXISTING=false`, the flag is never passed, so
nothing is skipped.

## Convention for new scripts

When a script needs to run **many GPU jobs and use M GPUs**:

- Request the GPUs **once**: a single `srun --gres=gpu:M` (in the tmux launcher).
- Inside the allocation, split jobs across GPUs with `CUDA_VISIBLE_DEVICES`
  and a free-slot pool. Do **not** put `srun` inside the per-job loop.
- One `srun` per job is only correct when each job is a genuinely independent
  cluster allocation (e.g. CPU-only MMP sources), not GPU lanes on one node.

> ### Polynomial copies
>
> The 4 polynomial `run_eval_propagation_all.sh` workers
> (`scripts/polynomial/{,new_data_4_sources/,new_data_4_sources_uniform/,new_dataset_1_source/}evaluate_scripts/`)
> were fixed with a **self-srun-once** variant: the worker re-execs itself inside
> ONE `srun --gres=gpu:$GPUS` allocation (guarded by `_EVAL_INSIDE_ALLOC`), then
> fans out across the allocated GPUs with the same `CUDA_VISIBLE_DEVICES` pool.
> This was chosen over the tosca "launcher does the srun" shape because those
> workers are also driven by `run_all_parallel_tmux.sh` orchestrators in plain
> tmux panes — self-srun-once means the launchers and orchestrators need **no**
> changes. (Verified: syntax, dry-run, re-exec builds one allocation, inside-alloc
> GPU split — but not yet runtime-verified on a GPU.)
>
> Still on the old per-job-`srun` pattern (same bug, not yet refactored):
> `evaluate_geodesic_all.sh` and `evaluate_model_vs_gt_all.sh` in the 3 main
> polynomial dirs. The result-based `--skip_existing` fix, however, only lives in
> `run_eval_propagation.py`, so those scripts still pass the *old log-based* skip.

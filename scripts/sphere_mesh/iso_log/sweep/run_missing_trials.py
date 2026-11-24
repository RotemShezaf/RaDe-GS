#!/usr/bin/env python3
"""Retry runner for the dataset-size sweep: run every trial that was STARTED but
died (host preempted, crash) — i.e. has a save_dir, no TRIAL_DONE, and no file
written for ACTIVE_WINDOW_MIN minutes. plan_sphere_icml_experiments_2026-11-16.md.

`wandb agent` never re-issues a crashed grid point, so this is the mop-up path.
Retried trials log to W&B as ordinary runs of the same project, grouped as
`sphere-iso-log-k4-datasize` with tag `datasize-retry` (a run cannot be attached
to an existing sweep from outside its agent). `--all` also takes trials that were
never started (use only when no sweep agent is alive any more).

Runs INSIDE a GPU allocation (no srun), one trial at a time, until nothing is left:
    nohup python scripts/sphere_mesh/iso_log/sweep/run_missing_trials.py --workers 24 > <log> 2>&1 &
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_datasize_trial as T  # noqa: E402

SIZES = [10000, 30000, 100000, 300000, 1000000, 3000000, -1]


def pending(take_unstarted: bool):
    out = []
    for fam in ("transformer", "deep_solver"):
        for n in SIZES:
            d = T.ROOT / "checkpoints" / T.SWEEP_REL / T.trial_name(fam, n)
            if (d / "TRIAL_DONE").exists():
                continue
            if not d.is_dir() and not take_unstarted:
                continue
            if T.last_activity_minutes(d) < T.ACTIVE_WINDOW_MIN:
                continue
            out.append((fam, n))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--eval_parallel", type=int, default=3)
    ap.add_argument("--all", action="store_true", help="Also run never-started trials")
    ap.add_argument("--poll_minutes", type=float, default=20.0,
                    help="When nothing is pending, re-check this often; exit once every "
                         "trial is TRIAL_DONE")
    ap.add_argument("--once", action="store_true", help="Exit when nothing is pending now")
    a = ap.parse_args(argv)
    env = dict(os.environ, WANDB_RUN_GROUP="sphere-iso-log-k4-datasize",
               WANDB_TAGS="datasize-retry")
    for k in ("WANDB_SWEEP_ID", "WANDB_RUN_ID", "WANDB_SWEEP_PARAM_PATH"):
        env.pop(k, None)
    while True:
        todo = pending(a.all)
        if todo:
            fam, n = todo[0]
            print(f"[retry] {time.strftime('%F %T')} running {T.trial_name(fam, n)} "
                  f"({len(todo)} pending)", flush=True)
            subprocess.call([sys.executable, str(Path(T.__file__)), "--family", fam,
                             "--max_examples", str(n), "--num_workers", str(a.workers),
                             "--eval_parallel", str(a.eval_parallel)], cwd=T.ROOT, env=env)
            continue
        n_done = sum((T.ROOT / "checkpoints" / T.SWEEP_REL / T.trial_name(f, n) / "TRIAL_DONE").exists()
                     for f in ("transformer", "deep_solver") for n in SIZES)
        if n_done == 2 * len(SIZES) or a.once:
            print(f"[retry] nothing pending ({n_done}/14 done) — exiting", flush=True)
            return 0
        time.sleep(a.poll_minutes * 60)


if __name__ == "__main__":
    raise SystemExit(main())

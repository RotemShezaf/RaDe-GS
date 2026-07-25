#!/usr/bin/env python3
"""
Persistent MMP job monitor.
Every CHECK_INTERVAL_MIN minutes:
  1. Query squeue for job status
  2. For completed jobs (log has "Computation Complete"): run --merge_only
  3. For failed jobs (not in queue, no success marker): resubmit
  4. For merged jobs: validate gt_geodesic.npz
  5. Print a status table

Usage:
  conda run -n geo_splat python monitor_mmp_jobs.py [--once] [--interval N]
  --once     : run one cycle then exit (useful for cron / manual check)
  --interval : check interval in minutes (default 20)
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
LOGDIR = ROOT / "_mmp_logs"
PYTHON = "/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python"
SCRIPT = "GenerateData/compute_gaussian_geodesic_distances_tosca.py"
DATA_ROOT = "TrainData/TOSCA/processed"
BASE = "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
CHECK_INTERVAL_MIN = 20

ENTRIES = [
    ("cat0",       "sweep_u16",      3),
    ("cat0",       "sweep_u17",      3),
    ("cat2",       "sweep_u20",      3),
    ("centaur0",   "sweep_u17",      3),
    ("centaur0",   "sweep_u8",       3),
    ("centaur1",   "sweep_u14",      3),
    ("centaur5",   "sweep_u14",      3),
    ("centaur5",   "sweep_u19",      3),
    ("david0",     "sweep_u16",      3),
    ("david0",     "sweep_u17",      3),
    ("dog0",       "sweep_u15",      3),
    ("dog0",       "sweep_u17",      3),
    ("gorilla5",   "sweep_u14",      3),
    ("gorilla5",   "sweep_u8",       3),
    ("gorilla8",   "sweep_u27",      3),
    ("horse0",     "sweep_u8",       3),
    ("horse10",    "sweep_u14",      3),
    ("horse10",    "sweep_u15",      3),
    ("michael0",   "sweep_u15",      3),
    ("michael0",   "sweep_u17",      3),
    ("michael16",  "sweep_u16",      3),
    ("michael16",  "sweep_u17",      3),
    ("michael2",   "sweep_u14",      3),
    ("michael2",   "sweep_u17",      3),
    ("victoria0",  "sweep_u15",      3),
    ("victoria2",  "sweep_u15_okd",  3),
    ("victoria2",  "sweep_u17",      3),
    ("wolf0",      "sweep_u8",       4),
]

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ts():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def log(msg, file=None):
    line = f"[{ts()}] {msg}"
    print(line, flush=True)
    if file:
        file.write(line + "\n")
        file.flush()


def running_job_names() -> set[str]:
    """Return set of job names currently in squeue for this user."""
    try:
        out = subprocess.check_output(
            ["squeue", "-u", "rotem.shezaf", "--format=%.100j", "--noheader"],
            text=True
        )
        return {line.strip() for line in out.splitlines() if line.strip()}
    except Exception as e:
        print(f"  WARNING: squeue failed: {e}", flush=True)
        return set()


def job_name(shape, sweep):
    return f"mmp_{shape}_{sweep}"


def gauss_out_path(shape, sweep, but):
    return ROOT / BASE / shape / f"high_res_subdivide_butterfly_{but}/light_0" / sweep


def log_path(shape, sweep):
    return LOGDIR / f"{shape}_{sweep}.log"


def partial_dir(shape, sweep, but):
    return gauss_out_path(shape, sweep, but) / "geodesic_distance" / "gt_partial"


def merged_path(shape, sweep, but):
    return gauss_out_path(shape, sweep, but) / "geodesic_distance" / "gt_geodesic.npz"


def metadata_path(shape, sweep, but):
    return gauss_out_path(shape, sweep, but) / "geodesic_distance" / "computation_metadata.json"


def log_has_completion(shape, sweep):
    lp = log_path(shape, sweep)
    if not lp.exists():
        return False
    try:
        text = lp.read_text(errors="replace")
        return "# Computation Complete" in text
    except Exception:
        return False


def log_has_error(shape, sweep):
    """Return (has_error, error_snippet)."""
    lp = log_path(shape, sweep)
    if not lp.exists():
        return False, ""
    try:
        text = lp.read_text(errors="replace")
        for keyword in ["srun: error:", "Traceback (most recent call last)",
                        "Error:", "CANCELLED", "FAILED", "Socket timed out",
                        "OOM", "Killed"]:
            if keyword in text:
                # Grab last relevant line
                for line in reversed(text.splitlines()):
                    if keyword.lower() in line.lower():
                        return True, line.strip()[:120]
        return False, ""
    except Exception:
        return False, ""


def count_partial_batches(shape, sweep, but):
    pd = partial_dir(shape, sweep, but)
    if not pd.exists():
        return 0
    return len(list(pd.glob("sources_batch_*.npz"))) + len(list(pd.glob("sources_range_*.npz")))


# ---------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------

def run_merge(shape, sweep, but, logf):
    """Run --merge_only on the login node (CPU-only, fast)."""
    gout = gauss_out_path(shape, sweep, but)
    cmd = [
        PYTHON, "-u", str(ROOT / SCRIPT),
        "--gaussian_output", str(gout),
        "--shape", shape,
        "--data_root", DATA_ROOT,
        "--mesh_type", "gt",
        "--merge_only",
    ]
    log(f"  [merge] {shape}/{sweep} → running merge_only...", logf)
    merge_log = LOGDIR / f"{shape}_{sweep}_merge.log"
    try:
        with open(merge_log, "w") as mf:
            result = subprocess.run(
                cmd, cwd=ROOT, stdout=mf, stderr=subprocess.STDOUT,
                timeout=600
            )
        if result.returncode == 0:
            log(f"  [merge] {shape}/{sweep} → OK (see {merge_log.name})", logf)
            return True
        else:
            log(f"  [merge] {shape}/{sweep} → FAILED (rc={result.returncode})", logf)
            return False
    except subprocess.TimeoutExpired:
        log(f"  [merge] {shape}/{sweep} → TIMEOUT (>10 min)", logf)
        return False
    except Exception as e:
        log(f"  [merge] {shape}/{sweep} → EXCEPTION: {e}", logf)
        return False


def validate_geodesic(shape, sweep, but, logf):
    """Validate gt_geodesic.npz — returns (ok, summary_str)."""
    mp = merged_path(shape, sweep, but)
    if not mp.exists():
        return False, "file missing"
    try:
        import numpy as np
        d = np.load(mp)
        dists = d["geodesic_distances"]   # shape: (n_sources, n_gaussians)
        sources = d["source_indices"]
        n_src = dists.shape[0]
        n_gauss = dists.shape[1] if dists.ndim == 2 else dists.shape[0]
        # Check: at least 60/64 sources, no all-nan row
        n_nan_rows = int(np.all(~np.isfinite(dists), axis=-1).sum()) if dists.ndim == 2 else 0
        n_inf = int(np.isinf(dists).sum())
        n_nan = int(np.isnan(dists).sum())
        pct_inf = 100.0 * n_inf / dists.size
        size_mb = mp.stat().st_size / (1024 ** 2)
        summary = (f"src={n_src} gauss={n_gauss} "
                   f"inf={pct_inf:.1f}% nan_rows={n_nan_rows} "
                   f"size={size_mb:.1f}MB")
        ok = n_src >= 60 and n_nan == 0 and n_nan_rows == 0
        return ok, summary
    except Exception as e:
        return False, f"load error: {e}"


def resubmit(shape, sweep, but, logf):
    """Resubmit MMP job without nodelist constraint."""
    gout = str(ROOT / BASE / shape / f"high_res_subdivide_butterfly_{but}/light_0" / sweep)
    lp = str(LOGDIR / f"{shape}_{sweep}.log")
    session = job_name(shape, sweep)
    runner = str(LOGDIR / f"{shape}_{sweep}.run.sh")

    inner = (
        f"cd {ROOT} && "
        "source $(conda info --base)/etc/profile.d/conda.sh && "
        "conda activate geo_splat && "
        f"{PYTHON} -u {SCRIPT} "
        f"--gaussian_output {gout} "
        f"--shape {shape} "
        f"--data_root {DATA_ROOT} "
        "--mesh_type gt "
        "--embed_gaussians "
        "--num_sources 64 "
        "--geodesic_method mmp "
        "--n_jobs 17 "
        "--seed 42 "
        "--max_gauss_mesh_dist_for_source 0.8"
    )
    cmd = (
        f"srun --cpus-per-task=16 --time=20:00:00 "
        f"--exclude=gipdeep10 "
        f"--job-name={session} "
        f'bash -lc "{inner}"'
    )

    with open(runner, "w") as rf:
        rf.write(f"#!/bin/bash\n{cmd}\n")
    subprocess.run(["chmod", "+x", runner])
    subprocess.run(["tmux", "kill-session", "-t", session], capture_output=True)
    subprocess.run(["tmux", "new-session", "-d", "-s", session,
                    f'bash "{runner}" >"{lp}" 2>&1'])
    log(f"  [resubmit] {shape}/{sweep} → launched tmux session {session}", logf)


# ---------------------------------------------------------------------------
# One monitoring cycle
# ---------------------------------------------------------------------------

STATUS_DONE    = "DONE"
STATUS_RUNNING = "RUNNING"
STATUS_PENDING = "PENDING"
STATUS_MERGED  = "MERGED"
STATUS_FAILED  = "FAILED"
STATUS_MERGING = "MERGING"


def one_cycle(logf, resubmit_attempted: set):
    in_queue = running_job_names()

    rows = []
    n_done = n_running = n_pending = n_failed = n_merged = 0

    for shape, sweep, but in ENTRIES:
        jname = job_name(shape, sweep)
        mp = merged_path(shape, sweep, but)
        batches = count_partial_batches(shape, sweep, but)
        has_complete = log_has_completion(shape, sweep)
        has_error, err_snippet = log_has_error(shape, sweep)

        if mp.exists():
            status = STATUS_DONE
            n_done += 1
        elif jname in in_queue:
            # Check if PENDING or RUNNING (just label as RUNNING for simplicity)
            status = STATUS_RUNNING
            n_running += 1
        elif has_complete:
            # Finished computing, needs merge
            status = STATUS_MERGING
        elif has_error:
            status = STATUS_FAILED
            n_failed += 1
        else:
            # Not in queue, no success, no error → unknown / not started
            status = STATUS_FAILED
            n_failed += 1

        rows.append((shape, sweep, status, batches, err_snippet))

    # Print table
    log("-" * 80, logf)
    log(f"{'Shape/Sweep':<30} {'Status':<10} {'Batches':>7}  Notes", logf)
    log("-" * 80, logf)
    for shape, sweep, status, batches, err in rows:
        note = err if err else ""
        log(f"{shape+'/'+sweep:<30} {status:<10} {batches:>7}  {note}", logf)
    log("-" * 80, logf)
    log(f"Summary: done={n_done} running={n_running} failed={n_failed}", logf)

    # --- Actions ---
    for shape, sweep, but in ENTRIES:
        jname = job_name(shape, sweep)
        mp = merged_path(shape, sweep, but)
        has_complete = log_has_completion(shape, sweep)
        has_error, err_snippet = log_has_error(shape, sweep)

        if mp.exists():
            # Validate if not already validated
            val_marker = LOGDIR / f"{shape}_{sweep}.validated"
            if not val_marker.exists():
                ok, summary = validate_geodesic(shape, sweep, but, logf)
                if ok:
                    log(f"  [validate] {shape}/{sweep} → OK  {summary}", logf)
                    val_marker.write_text(summary)
                else:
                    log(f"  [validate] {shape}/{sweep} → FAIL  {summary}", logf)

        elif jname not in in_queue and has_complete and not mp.exists():
            # Need to merge
            ok = run_merge(shape, sweep, but, logf)
            if ok:
                ok2, summary = validate_geodesic(shape, sweep, but, logf)
                status_str = "OK" if ok2 else "FAIL"
                log(f"  [validate] {shape}/{sweep} → {status_str}  {summary}", logf)

        elif jname not in in_queue and not mp.exists() and not has_complete:
            # Job not running, no success → failed. Resubmit once.
            key = f"{shape}/{sweep}"
            if key not in resubmit_attempted:
                log(f"  [FAIL] {shape}/{sweep}  err: {err_snippet[:80]}", logf)
                resubmit(shape, sweep, but, logf)
                resubmit_attempted.add(key)
            else:
                log(f"  [FAIL] {shape}/{sweep} already resubmitted, skipping", logf)

    return n_done


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--once", action="store_true",
                        help="Run one cycle then exit")
    parser.add_argument("--interval", type=int, default=CHECK_INTERVAL_MIN,
                        help="Check interval in minutes (default 20)")
    args = parser.parse_args()

    LOGDIR.mkdir(exist_ok=True)
    monitor_log_path = LOGDIR / "monitor.log"
    resubmit_attempted: set = set()

    with open(monitor_log_path, "a") as logf:
        log(f"{'='*80}", logf)
        log(f"MMP Monitor started  (interval={args.interval}min, once={args.once})", logf)
        log(f"{'='*80}", logf)

        while True:
            n_done = one_cycle(logf, resubmit_attempted)

            if args.once:
                break

            if n_done == len(ENTRIES):
                log("All 28 jobs complete and merged. Monitor exiting.", logf)
                break

            log(f"Next check in {args.interval} min ...", logf)
            time.sleep(args.interval * 60)

    print("\nDone. Full log: _mmp_logs/monitor.log")


if __name__ == "__main__":
    main()

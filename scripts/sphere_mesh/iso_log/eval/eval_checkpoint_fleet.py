#!/usr/bin/env python3
"""FM-evaluate ONE checkpoint on the sphere_iso_log eval grid (spheres x levels).

Generic sibling of run_eval_propagation_mesh_all.sh for checkpoints that are not
one of the named --variant/--model pairs (dataset-size sweep trials, ring-3
Huberman runs, ...). Added 2026-11-16, plan_sphere_icml_experiments_2026-11-16.md.

It does NOT call srun: run it INSIDE an existing GPU allocation. Jobs are plain
subprocesses of geodesic_propagation/run_eval_propagation.py sharing the visible
GPU(s) (`--parallel N` concurrent; the models are tiny), each with
`--skip_existing` so the fleet is resumable. Protocol = the stored k4 eval:
`--input_type mesh --seed_mode none`, full propagation, all stored sources.

Usage:
    python scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py \
        --train_config <training yaml> --model_path <.../best_model.pth> \
        --ring 4 --tag my_run [--no_floor] [--parallel 3]

Logs: geodesic_propagation/eval_propagation_debug/_logs_<tag>[_nofloor]/
Results: wherever run_eval_propagation.py puts them (derived from --model_path;
`--no_floor` adds the `_nofloor` suffix to the level dir).
Exit code: 0 iff every job succeeded.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]


def _parse_range(spec: str) -> list[int]:
    out: list[int] = []
    for tok in spec.replace(" ", "").split(","):
        if not tok:
            continue
        if "-" in tok:
            lo, hi = tok.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(tok))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--train_config", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--ring", type=int, required=True)
    ap.add_argument("--tag", required=True, help="Log-dir tag (no spaces)")
    ap.add_argument("--mesh_root", default="TrainData/Sphere/mesh_multilevel_iso_log")
    ap.add_argument("--shapes", default="80-99", help="Sphere indices, e.g. '80-99'")
    ap.add_argument("--shape_names", default=None,
                    help="Explicit shape directory names instead of --shapes: 'cat8,dog10' or "
                         "'@file' (one name per line). For roots that are not sphere<i> "
                         "(TOSCA log ladder, 2026-11-25).")
    ap.add_argument("--levels", default="1-16")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--no_floor", action="store_true")
    ap.add_argument("--arith_dtype", default=None, choices=["float32", "float64"],
                    help="Forwarded --arith_dtype (float64 = same weights, float64 "
                         "arithmetic; results get the '_f64arith' suffix)")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="Forwarded --batch_size (default: run_eval_propagation's)")
    ap.add_argument("--extra", default="",
                    help="Extra run_eval_propagation.py arguments, forwarded verbatim "
                         "(e.g. '--h_override 0.0465'); --log_suffix names the log dir")
    ap.add_argument("--log_suffix", default="",
                    help="Suffix of the log dir (use with --extra, e.g. '_hfix')")
    ap.add_argument("--omp_threads", type=int, default=4)
    ap.add_argument("--output_dir", default=None,
                    help="Forwarded --output_dir (default: run_eval_propagation's)")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args(argv)

    if not Path(a.model_path).exists() and not a.dry_run:
        print(f"ERROR: checkpoint not found: {a.model_path}")
        return 2
    mesh_root = ROOT / a.mesh_root
    log_dir = ROOT / "geodesic_propagation" / "eval_propagation_debug" / (
        f"_logs_{a.tag}" + ("_nofloor" if a.no_floor else "")
        + ("_f64arith" if a.arith_dtype == "float64" else "") + a.log_suffix)
    if a.shape_names:
        if a.shape_names.startswith("@"):
            names = [l.split()[0] for l in Path(a.shape_names[1:]).read_text().splitlines()
                     if l.strip() and not l.startswith("#")]
        else:
            names = [n for n in a.shape_names.split(",") if n]
    else:
        names = [f"sphere{s}" for s in _parse_range(a.shapes)]
    jobs = []
    for name in names:
        for lvl in _parse_range(a.levels):
            hits = sorted((mesh_root / name).glob(f"level_{lvl}_v*"))
            if not hits or not (hits[0] / "mesh.ply").exists() \
                    or not (hits[0] / "gt_geodesic.npz").exists():
                print(f"  [skip] {name} level_{lvl}: missing dir/mesh/gt")
                continue
            jobs.append((f"{name}_level_{lvl}", hits[0].relative_to(ROOT)))
    print(f"eval fleet '{a.tag}' no_floor={a.no_floor}: {len(jobs)} jobs, "
          f"parallel={a.parallel}, logs -> {log_dir}", flush=True)
    if a.dry_run:
        return 0
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS=str(a.omp_threads))

    def run(job):
        tag, rel = job
        cmd = [sys.executable, "geodesic_propagation/run_eval_propagation.py",
               "--train_config", a.train_config, "--model_path", a.model_path,
               "--gaussian_dir", str(rel), "--input_type", "mesh",
               "--ring", str(a.ring), "--seed_mode", "none", "--skip_existing"]
        if a.no_floor:
            cmd.append("--no_floor")
        if a.arith_dtype:
            cmd += ["--arith_dtype", a.arith_dtype]
        if a.batch_size:
            cmd += ["--batch_size", str(a.batch_size)]
        if a.extra:
            import shlex
            cmd += shlex.split(a.extra)
        if a.output_dir:
            cmd += ["--output_dir", a.output_dir]
        with open(log_dir / f"{tag}.log", "w") as fh:
            rc = subprocess.call(cmd, cwd=ROOT, env=env, stdout=fh,
                                 stderr=subprocess.STDOUT)
        return tag, rc

    t0, failed, done = time.time(), [], 0
    with ThreadPoolExecutor(max_workers=max(1, a.parallel)) as ex:
        for fut in as_completed([ex.submit(run, j) for j in jobs]):
            tag, rc = fut.result()
            done += 1
            if rc != 0:
                failed.append(tag)
                print(f"  [FAILED rc={rc}] {tag}", flush=True)
            if done % 20 == 0 or done == len(jobs):
                print(f"  {done}/{len(jobs)} done, {len(failed)} failed, "
                      f"{time.time() - t0:.0f}s", flush=True)
    print(f"FLEET DONE '{a.tag}' no_floor={a.no_floor}: {len(jobs) - len(failed)}"
          f"/{len(jobs)} ok" + (f"; FAILED: {failed}" if failed else ""), flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

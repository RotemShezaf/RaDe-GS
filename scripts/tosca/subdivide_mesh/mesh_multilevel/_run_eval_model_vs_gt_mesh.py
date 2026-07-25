#!/usr/bin/env python3
"""
Inner runner: run evaluate_model_vs_gt.py (input_type=mesh) on every
shape x level of the TOSCA mesh-multilevel dataset, dispatching up to
--max_parallel srun jobs concurrently (each gets its own GPU).

Called by evaluate_model_vs_gt_mesh_tmux.sh; all parameters as CLI args.

A/B twin of scripts/tosca/subdivide/evaluate_scripts/_run_eval_model_vs_gt_ncc3d.py,
but iterates the mesh-vertex layout
  TrainData/TOSCA/mesh_multilevel/<shape>/level_<N>_v<count>/
(mesh.ply + gt_geodesic.npz live directly in the level dir) instead of a
sources_txt of Gaussian output dirs.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project_root", required=True)
    p.add_argument("--train_config", required=True)
    p.add_argument("--mesh_root", default="TrainData/TOSCA/mesh_multilevel",
                   help="Root containing one dir per shape.")
    p.add_argument("--levels", default="3 4 5 6",
                   help="Space-separated level numbers to evaluate.")
    p.add_argument("--shapes", default="",
                   help="Optional space-separated subset of shape names "
                        "(default: all dirs under mesh_root).")
    p.add_argument("--node", default="gipdeep9")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--cpus", type=int, default=6)
    p.add_argument("--time", default="2:00:00")
    p.add_argument("--max_parallel", type=int, default=3)
    p.add_argument("--conda_env", default="geo_splat")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    project_root = Path(args.project_root)
    mesh_root = (project_root / args.mesh_root) if not Path(args.mesh_root).is_absolute() else Path(args.mesh_root)
    levels = [int(x) for x in args.levels.split()]

    # Resolve model_path from train_config (mirrors evaluate_model_vs_gt.py).
    import yaml
    with open(args.train_config) as f:
        train_cfg = yaml.safe_load(f)
    save_dir = train_cfg.get("infrastructure", {}).get("save_dir", "")
    model_path = str(Path(save_dir) / "best_model.pth")

    # For --skip_existing we need the exact eval-output CSV path.
    sys.path.insert(0, str(project_root))
    from geodesic_propagation.utils.output_path import build_eval_output_dir

    # Enumerate shapes.
    if args.shapes.strip():
        shape_names = args.shapes.split()
    else:
        shape_names = sorted(d.name for d in mesh_root.iterdir() if d.is_dir())

    print(f"Mesh root:       {mesh_root}", flush=True)
    print(f"Shapes:          {len(shape_names)}", flush=True)
    print(f"Levels:          {levels}", flush=True)
    print(f"Model:           {model_path}", flush=True)
    print(f"Max parallel:    {args.max_parallel}", flush=True)

    # Build (tag, level_dir) work list.
    pending: list[tuple[str, Path]] = []
    n_missing = 0
    for shape in shape_names:
        for lvl in levels:
            matches = sorted((mesh_root / shape).glob(f"level_{lvl}_v*"))
            if not matches:
                print(f"[SKIP] {shape} level_{lvl} — no level dir", flush=True)
                n_missing += 1
                continue
            level_dir = matches[0]
            # Pass a path relative to project_root: the inner srun cmd cd's to
            # project_root, and build_eval_output_dir only strips known prefixes
            # from a RELATIVE path (an absolute path leaks /home/... into the
            # eval_output tree).
            try:
                level_dir = level_dir.relative_to(project_root)
            except ValueError:
                pass  # mesh_root outside project_root — keep absolute
            tag = f"{shape}_level_{lvl}"
            if not (level_dir / "mesh.ply").exists():
                print(f"[SKIP] {tag} — no mesh.ply", flush=True)
                n_missing += 1
                continue
            if not (level_dir / "gt_geodesic.npz").exists():
                print(f"[SKIP] {tag} — no gt_geodesic.npz", flush=True)
                n_missing += 1
                continue
            if args.skip_existing:
                out_dir = build_eval_output_dir(
                    str(project_root / "geodesic_propagation" / "eval_output"),
                    model_path, str(level_dir),
                )
                if (out_dir / "model_vs_gt.csv").exists():
                    print(f"[SKIP] {tag} — CSV already exists", flush=True)
                    continue
            pending.append((tag, level_dir))

    print(f"\nTo run: {len(pending)} (shape x level) jobs "
          f"(missing/skipped inputs: {n_missing})", flush=True)
    for tag, _ in pending:
        print(f"  - {tag}", flush=True)
    print()

    def build_srun(level_dir: Path) -> list[str]:
        inner = (
            f"source $(conda info --base)/etc/profile.d/conda.sh && "
            f"conda activate {args.conda_env} && "
            f"cd {project_root} && "
            f"python geodesic_propagation/evaluate_model_vs_gt.py "
            f"--train_config {args.train_config} "
            f"--gaussian_dir {level_dir} "
            f"--input_type mesh "
            f"--device {args.device}"
        )
        cmd = ["srun", f"--nodelist={args.node}"]
        if args.gpus > 0:
            cmd.append(f"--gres=gpu:{args.gpus}")
        cmd += [
            f"--cpus-per-task={args.cpus}",
            f"--time={args.time}",
            "bash", "-c", inner,
        ]
        return cmd

    running: list[tuple[subprocess.Popen, str, Path]] = []
    results = {"pass": [], "fail": []}

    def reap(blocking: bool = False) -> None:
        nonlocal running
        while running:
            alive = []
            for proc, tag, log in running:
                ret = proc.poll()
                if ret is None:
                    alive.append((proc, tag, log))
                elif ret == 0:
                    print(f"[DONE  ] {tag}  (log: {log})", flush=True)
                    results["pass"].append(tag)
                else:
                    print(f"[FAIL  ] {tag}  exit={ret}  (log: {log})", flush=True)
                    results["fail"].append(tag)
            running = alive
            if not blocking or not running:
                break
            time.sleep(5)

    log_root = project_root / "geodesic_propagation" / "eval_output" / "_logs_mesh_multilevel_mvg"
    log_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for tag, level_dir in pending:
        while True:
            reap(blocking=False)
            if len(running) < args.max_parallel:
                break
            time.sleep(5)

        log_file = log_root / f"{tag}.log"
        cmd = build_srun(level_dir)
        print(f"\n[START ] {tag}  ({len(running)+1}/{args.max_parallel} slot)", flush=True)
        print(f"         dir: {level_dir}", flush=True)
        print(f"         log: {log_file}", flush=True)
        fh = open(log_file, "w")
        proc = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT)
        running.append((proc, tag, log_file))

    print("\nAll dispatched; waiting for remaining...", flush=True)
    reap(blocking=True)

    elapsed = time.time() - t0
    print(f"\n{'='*60}", flush=True)
    print(f"Total: {len(pending)}  Pass: {len(results['pass'])}  Fail: {len(results['fail'])}", flush=True)
    print(f"Elapsed: {elapsed:.1f}s", flush=True)
    if results["fail"]:
        print("\nFailed jobs:", flush=True)
        for tag in results["fail"]:
            print(f"  - {tag}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

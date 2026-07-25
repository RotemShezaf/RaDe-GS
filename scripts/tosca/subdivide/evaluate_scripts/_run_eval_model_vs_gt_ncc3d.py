#!/usr/bin/env python3
"""
Inner runner: run evaluate_model_vs_gt.py on all ncc_3d_texture TOSCA shapes,
dispatching up to --max_parallel srun jobs concurrently.

Called by evaluate_model_vs_gt_all_ncc3d_tmux.sh; all parameters as CLI args.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project_root", required=True)
    p.add_argument("--sources_txt", required=True)
    p.add_argument("--train_config", required=True)
    p.add_argument("--node", default="gipdeep10")
    p.add_argument("--gpus", type=int, default=1)
    p.add_argument("--cpus", type=int, default=6)
    p.add_argument("--time", default="2:00:00")
    p.add_argument("--max_parallel", type=int, default=3)
    p.add_argument("--conda_env", default="geo_splat")
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()

    project_root = Path(args.project_root)
    sources_txt = Path(args.sources_txt)

    # Parse sources_txt (one absolute path per line, # comments allowed)
    paths = []
    with open(sources_txt) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            paths.append(Path(line))

    print(f"Found {len(paths)} shapes in {sources_txt}", flush=True)
    print(f"Max parallel jobs: {args.max_parallel}", flush=True)

    # Pre-resolve eval_output dir per shape to allow --skip_existing.
    # evaluate_model_vs_gt.py builds the output path via build_eval_output_dir
    # from (--output_dir base, --model_path, --gaussian_dir). The model path
    # is resolved from train_config inside the script, so we mirror the same
    # resolution to compute the expected CSV path.
    import yaml
    with open(args.train_config) as f:
        train_cfg = yaml.safe_load(f)
    save_dir = train_cfg.get("infrastructure", {}).get("save_dir", "")
    model_path = str(Path(save_dir) / "best_model.pth")
    model_name = Path(model_path).parent.name  # e.g. combined_tosca_subdivide_sdf_ring3

    pending: list[tuple[str, Path, Path]] = []  # (shape_tag, gauss_dir, expected_csv)
    for gauss_out in paths:
        parts = gauss_out.parts
        shape_tag = parts[-4] + "_" + parts[-1]
        gt_npz = gauss_out / "geodesic_distance" / "gt_geodesic.npz"
        if not gt_npz.exists():
            print(f"[SKIP] {shape_tag} — no gt_geodesic.npz at {gt_npz}", flush=True)
            continue
        # Expected CSV (mirrors build_eval_output_dir layout):
        # geodesic_propagation/eval_output/<save_dir tail>/<model>/<after-base of gauss_dir>
        expected_csv = (
            project_root
            / "geodesic_propagation"
            / "eval_output"
            / save_dir.split("/")[-2] if "/" in save_dir else "."
        )
        if args.skip_existing:
            # We don't fully simulate build_eval_output_dir here; just check
            # whether ANY model_vs_gt.csv exists under the expected model_name
            # subtree that contains this gauss_out path's tail.
            tail = "/".join(gauss_out.parts[-5:])
            candidates = list(
                (project_root / "geodesic_propagation" / "eval_output").rglob(
                    f"*/{tail}/model_vs_gt.csv"
                )
            )
            if any(model_name in str(c) for c in candidates):
                print(f"[SKIP] {shape_tag} — CSV already exists", flush=True)
                continue
        pending.append((shape_tag, gauss_out, expected_csv))

    print(f"\nTo run: {len(pending)} shapes", flush=True)
    for tag, _, _ in pending:
        print(f"  - {tag}", flush=True)
    print()

    # Build srun command template
    def build_srun(gauss_dir: Path, log_file: Path) -> list[str]:
        inner = (
            f"source $(conda info --base)/etc/profile.d/conda.sh && "
            f"conda activate {args.conda_env} && "
            f"cd {project_root} && "
            f"python geodesic_propagation/evaluate_model_vs_gt.py "
            f"--train_config {args.train_config} "
            f"--gaussian_dir {gauss_dir} "
            f"--device {args.device}"
        )
        gres = f"--gres=gpu:{args.gpus}" if args.gpus > 0 else ""
        cmd = [
            "srun", f"--nodelist={args.node}",
        ]
        if gres:
            cmd.append(gres)
        cmd += [
            f"--cpus-per-task={args.cpus}",
            f"--time={args.time}",
            "bash", "-c", inner,
        ]
        return cmd

    # Parallel dispatch via subprocess.Popen + polling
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
                else:
                    if ret == 0:
                        print(f"[DONE  ] {tag}  (log: {log})", flush=True)
                        results["pass"].append(tag)
                    else:
                        print(f"[FAIL  ] {tag}  exit={ret}  (log: {log})", flush=True)
                        results["fail"].append(tag)
            running = alive
            if not blocking or not running:
                break
            time.sleep(5)

    eval_root = project_root / "geodesic_propagation" / "eval_output" / "_logs_ncc3d_mvg"
    eval_root.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for tag, gauss_dir, _ in pending:
        # Wait until under cap
        while True:
            reap(blocking=False)
            if len(running) < args.max_parallel:
                break
            time.sleep(5)

        log_file = eval_root / f"{tag}.log"
        cmd = build_srun(gauss_dir, log_file)
        print(f"\n[START ] {tag}  ({len(running)+1}/{args.max_parallel} slot)", flush=True)
        print(f"         gauss: {gauss_dir}", flush=True)
        print(f"         log:   {log_file}", flush=True)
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
        print("\nFailed shapes:", flush=True)
        for tag in results["fail"]:
            print(f"  - {tag}", flush=True)
        sys.exit(1)


if __name__ == "__main__":
    main()

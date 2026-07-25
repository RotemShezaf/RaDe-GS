#!/usr/bin/env python3
"""
Inner runner: evaluate geodesic model on all ncc_3d_texture TOSCA shapes.

Called by evaluate_geodesic_all_ncc3d_tmux.sh; all parameters passed as CLI args.
"""
import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project_root", required=True)
    p.add_argument("--sources_txt", required=True)
    p.add_argument("--output_base", required=True)
    p.add_argument("--model_path", required=True)
    p.add_argument("--num_sources", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--ring", type=int, default=3)
    p.add_argument("--device", default="cuda")
    p.add_argument("--no_ply", action="store_true")
    p.add_argument("--skip_existing", action="store_true")
    args = p.parse_args()

    project_root = Path(args.project_root)
    sources_txt  = Path(args.sources_txt)
    output_base  = Path(args.output_base)

    # Read all valid paths from sources txt
    paths = []
    with open(sources_txt) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            paths.append(Path(line))

    print(f"Found {len(paths)} shapes to evaluate", flush=True)

    pass_count = fail_count = skip_count = 0

    for gauss_out in paths:
        # shape_tag: e.g. "cat0_sweep_u17"
        parts = gauss_out.parts
        shape_tag = parts[-4] + "_" + parts[-1]
        out_dir = output_base / shape_tag

        if args.skip_existing and (out_dir / "evaluation_results.npz").exists():
            print(f"[SKIP] {shape_tag} — results exist", flush=True)
            skip_count += 1
            continue

        gt_npz = gauss_out / "geodesic_distance" / "gt_geodesic.npz"
        if not gt_npz.exists():
            print(f"[SKIP] {shape_tag} — no gt_geodesic.npz at {gt_npz}", flush=True)
            skip_count += 1
            continue

        # Pick random source indices from gt_geodesic.npz
        gt = np.load(str(gt_npz), allow_pickle=True)
        src_indices = gt["source_gaussian_indices"]
        rng = np.random.RandomState(args.seed)
        chosen = rng.choice(
            len(src_indices),
            size=min(args.num_sources, len(src_indices)),
            replace=False,
        )
        src_list = [str(src_indices[i]) for i in sorted(chosen)]

        print(f"\n{'='*60}", flush=True)
        print(f"Evaluating: {shape_tag}", flush=True)
        print(f"  gaussian_output: {gauss_out}", flush=True)
        print(f"  output_dir:      {out_dir}", flush=True)
        print(f"  sources:         {src_list}", flush=True)

        cmd = [
            sys.executable, "geodesic_propagation/evaluate_geodesic.py",
            "--model_path",      args.model_path,
            "--gaussian_output", str(gauss_out),
            "--source_indices",  *src_list,
            "--geodesic_data",   str(gt_npz),
            "--output_dir",      str(out_dir),
            "--ring",            str(args.ring),
            "--batch_size",      str(args.batch_size),
            "--device",          args.device,
        ]
        if args.no_ply:
            cmd.append("--no_ply")

        try:
            subprocess.run(cmd, cwd=str(project_root), check=True)
            pass_count += 1
            print(f"[PASS] {shape_tag}", flush=True)
        except subprocess.CalledProcessError as e:
            fail_count += 1
            print(f"[FAIL] {shape_tag} — exit code {e.returncode}", flush=True)

    print(f"\n{'='*60}", flush=True)
    print(
        f"Done: {pass_count} passed, {fail_count} failed, {skip_count} skipped",
        flush=True,
    )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""build_l0_v2_parallel.py — CLI for the source-parallel cascade_ladder_rf_v2 geodesic.

Subcommands:
  stage    --shape S [--num_sources 64 --transfer bary]
  vtp      --shape S --start A --end B [--method vtp]
  finalize --shape S [--method vtp]

See GenerateData/tosca_mesh/build_l0_v2_parallel.py for the pipeline design.
"""
from __future__ import annotations
import argparse, sys, os, traceback
from pathlib import Path

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)

OUT_DEFAULT = "TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2"


def main() -> int:
    from GenerateData.tosca_mesh import build_l0_v2_parallel as P
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("stage")
    s.add_argument("--shape", required=True)
    s.add_argument("--out_root", default=OUT_DEFAULT)
    s.add_argument("--num_sources", type=int, default=64)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--transfer", choices=["bary", "index"], default="index")

    v = sub.add_parser("vtp")
    v.add_argument("--shape", required=True)
    v.add_argument("--out_root", default=OUT_DEFAULT)
    v.add_argument("--start", type=int, required=True)
    v.add_argument("--end", type=int, required=True)
    v.add_argument("--method", choices=["vtp", "fmm", "gdist"], default="vtp")
    v.add_argument("--skip_existing", action="store_true")

    f = sub.add_parser("finalize")
    f.add_argument("--shape", required=True)
    f.add_argument("--out_root", default=OUT_DEFAULT)
    f.add_argument("--method", choices=["vtp", "fmm", "gdist"], default="vtp")

    args = ap.parse_args()
    try:
        if args.cmd == "stage":
            P.stage(args.shape, args.out_root, num_sources=args.num_sources,
                    seed=args.seed, transfer=args.transfer)
        elif args.cmd == "vtp":
            out = Path(args.out_root) / args.shape / "_d0_parts" / \
                f"part_{args.start:04d}_{args.end:04d}.npy"
            if args.skip_existing and out.exists():
                print(f"[skip] {args.shape} [{args.start}:{args.end}] exists"); return 0
            P.vtp_chunk(args.shape, args.out_root, args.start, args.end, method=args.method)
        elif args.cmd == "finalize":
            man = P.finalize(args.shape, args.out_root, method=args.method)
            return 0 if man["ok"] else 1
        return 0
    except Exception as e:
        print(f"[ERROR] {args.cmd} {args.shape}: {e}"); traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""
Dispatch FMM sentinel repair (v3) for all shapes that have a finite
max_abs_viol in geodesic_validation_summary.json (i.e., status=FAIL).

Reads:
  TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/geodesic_validation_summary.json

For each FAIL shape/sweep, constructs the base path:
  <ncc3d_root>/<shape>/high_res_subdivide_butterfly_N/light_0/<sweep>/

and dispatches one srun job per shape (all sources for that shape).

Usage:
  # Dry-run: show commands without executing
  python run_fmm_repair_fail_shapes.py --dry-run

  # Validate: run ONE source on ONE shape first, then ask to continue
  python run_fmm_repair_fail_shapes.py --validate-first --node gipdeep10

  # Run all FAIL shapes (one srun per shape, 8 workers each)
  python run_fmm_repair_fail_shapes.py --node gipdeep10

  # Filter to specific shapes only
  python run_fmm_repair_fail_shapes.py --shapes wolf0 cat0

Options:
  --json PATH          Validation summary JSON (default: auto-detected)
  --shapes NAME...     Only process these shapes (space-separated)
  --node NAME          SLURM node (default: gipdeep10)
  --cpus N             CPUs per srun job (default: 8)
  --time HH:MM:SS      SLURM time limit per job (default: 04:00:00)
  --n-workers N        --n-workers passed to repair script (default: 8)
  --buffer-hops N      --buffer-hops passed to repair script (default: 3)
  --max-patch-verts N  --max-patch-verts passed to repair script (default: 100000)
  --conda-env NAME     Conda environment (default: geo_splat)
  --validate-first     Run one source on first FAIL shape before full dispatch
  --skip-existing      Skip shapes that already have repair_partial/ dir
  --dry-run            Print srun commands without executing
  --only-source N      Pass --only-source N to repair script (for testing)
"""
from __future__ import annotations
import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[4]
NCC3D_ROOT = REPO_ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
DEFAULT_JSON = NCC3D_ROOT / "geodesic_validation_summary.json"
REPAIR_SCRIPT = Path(__file__).parent / "compute_fmm_sentinel_repair_v3.py"


def _find_butterfly_dir(shape_dir: Path) -> Path | None:
    """Return the highest-numbered butterfly_N subdir, or None."""
    candidates = sorted(shape_dir.glob("high_res_subdivide_butterfly_*"))
    return candidates[-1] if candidates else None


def _find_cache_first_source(base: Path) -> int | None:
    """Return the src_v of the first cache file, or None."""
    cache_dir = base / "geodesic_distance_mmp_debug" / "mesh_batch_cache"
    if not cache_dir.exists():
        return None
    files = sorted(f for f in cache_dir.glob("mesh_batch_*.npz") if ".bak" not in f.name)
    if not files:
        return None
    try:
        stem = files[0].stem
        parts = stem.split("_")
        return int(parts[-1])
    except (ValueError, IndexError):
        return None


def _resolve_base(shape: str, sweep: str) -> Path | None:
    shape_dir = NCC3D_ROOT / shape
    butterfly_dir = _find_butterfly_dir(shape_dir)
    if butterfly_dir is None:
        print(f"  WARN: no butterfly subdir found for {shape}", file=sys.stderr)
        return None
    base = butterfly_dir / "light_0" / sweep
    if not base.exists():
        print(f"  WARN: sweep dir not found: {base}", file=sys.stderr)
        return None
    return base


def load_fail_shapes(json_path: Path, shape_filter: list[str] | None) -> list[dict]:
    """Return list of {shape, sweep, base, max_abs_viol} for all FAIL entries."""
    with open(json_path) as f:
        summary = json.load(f)

    results = []
    for entry in summary.get("shapes", []):
        viol = entry.get("max_abs_viol")
        # NaN in JSON shows up as the string 'NaN' or Python float nan
        if viol is None or (isinstance(viol, float) and math.isnan(viol)):
            continue  # WARN shape — skip

        shape = entry["shape"]
        sweep = entry["sweep"]

        if shape_filter and shape not in shape_filter:
            continue

        base = _resolve_base(shape, sweep)
        if base is None:
            continue

        results.append({
            "shape": shape,
            "sweep": sweep,
            "base": base,
            "max_abs_viol": viol,
            "is_complete": entry.get("is_complete", True),
        })

    return results


def _build_srun_cmd(
    base: Path,
    node: str,
    cpus: int,
    time_limit: str,
    n_workers: int,
    buffer_hops: int,
    max_patch_verts: int,
    conda_env: str,
    only_source: int | None,
) -> str:
    repair_args = (
        f"python {REPAIR_SCRIPT} "
        f"--base {base} "
        f"--n-workers {n_workers} "
        f"--buffer-hops {buffer_hops} "
        f"--max-patch-verts {max_patch_verts}"
    )
    if only_source is not None:
        repair_args += f" --only-source {only_source}"

    inner = (
        f"cd {REPO_ROOT} && "
        f"source $(conda info --base)/etc/profile.d/conda.sh && "
        f"conda activate {conda_env} && "
        f"{repair_args}"
    )
    return (
        f"srun --nodelist={node} --cpus-per-task={cpus} --time={time_limit} "
        f"bash -c '{inner}'"
    )


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("--json", type=Path, default=DEFAULT_JSON)
    ap.add_argument("--shapes", nargs="+", default=None,
                    help="Only process these shapes")
    ap.add_argument("--node", default="gipdeep10")
    ap.add_argument("--cpus", type=int, default=8)
    ap.add_argument("--time", default="04:00:00")
    ap.add_argument("--n-workers", type=int, default=8)
    ap.add_argument("--buffer-hops", type=int, default=3)
    ap.add_argument("--max-patch-verts", type=int, default=300_000)
    ap.add_argument("--conda-env", default="geo_splat")
    ap.add_argument("--validate-first", action="store_true",
                    help="Run one source on first FAIL shape before full dispatch")
    ap.add_argument("--skip-existing", action="store_true",
                    help="Skip shapes that already have repair_partial/ output")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only-source", type=int, default=None,
                    help="Pass --only-source to repair script (testing)")
    args = ap.parse_args()

    print(f"Loading: {args.json}")
    fail_shapes = load_fail_shapes(args.json, args.shapes)
    if not fail_shapes:
        print("No FAIL shapes found. Nothing to do.")
        return 0

    print(f"\nFAIL shapes to process ({len(fail_shapes)}):")
    for e in fail_shapes:
        complete_tag = "" if e["is_complete"] else " [incomplete]"
        existing_tag = ""
        repair_dir = e["base"] / "geodesic_distance_mmp_debug" / "repair_partial"
        if args.skip_existing and repair_dir.exists():
            existing_tag = " [SKIP - repair_partial exists]"
        print(f"  {e['shape']}/{e['sweep']:15s}  max_abs_viol={e['max_abs_viol']:.1f}{complete_tag}{existing_tag}")

    # Filter skip-existing
    if args.skip_existing:
        fail_shapes = [
            e for e in fail_shapes
            if not (e["base"] / "geodesic_distance_mmp_debug" / "repair_partial").exists()
        ]
        print(f"\nAfter skip-existing filter: {len(fail_shapes)} remaining")

    if not fail_shapes:
        print("Nothing to run after filtering.")
        return 0

    # ── Validate-first: run one source on first shape ─────────────────────
    if args.validate_first and not args.dry_run:
        first = fail_shapes[0]
        first_src = _find_cache_first_source(first["base"])
        if first_src is None:
            print(f"WARN: could not find first cache source for {first['shape']}/{first['sweep']}")
        else:
            val_cmd = _build_srun_cmd(
                base=first["base"],
                node=args.node,
                cpus=args.cpus,
                time_limit="01:00:00",
                n_workers=1,
                buffer_hops=args.buffer_hops,
                max_patch_verts=args.max_patch_verts,
                conda_env=args.conda_env,
                only_source=first_src,
            )
            print(f"\n{'='*60}")
            print(f"VALIDATION RUN: {first['shape']}/{first['sweep']} source={first_src}")
            print(f"{'='*60}")
            print(f"  CMD: {val_cmd}\n")
            rc = subprocess.call(val_cmd, shell=True)
            if rc != 0:
                print(f"\nValidation run FAILED (exit {rc}). Aborting full dispatch.")
                return 1
            print(f"\nValidation run succeeded. Proceeding with full dispatch.")

    # ── Full dispatch: one srun per shape ────────────────────────────────
    print(f"\n{'='*60}")
    print(f"Dispatching {len(fail_shapes)} shapes")
    print(f"  Node: {args.node}  CPUs: {args.cpus}  Time: {args.time}  Workers: {args.n_workers}")
    print(f"{'='*60}\n")

    for i, entry in enumerate(fail_shapes):
        cmd = _build_srun_cmd(
            base=entry["base"],
            node=args.node,
            cpus=args.cpus,
            time_limit=args.time,
            n_workers=args.n_workers,
            buffer_hops=args.buffer_hops,
            max_patch_verts=args.max_patch_verts,
            conda_env=args.conda_env,
            only_source=args.only_source,
        )
        label = f"{entry['shape']}/{entry['sweep']}"
        print(f"  [{i+1}/{len(fail_shapes)}] {label}")
        if args.dry_run:
            print(f"    CMD: {cmd}\n")
            continue

        print(f"    Running...", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, shell=True)
        elapsed = time.time() - t0
        status = "✓" if rc == 0 else f"✗ (exit {rc})"
        print(f"    {status}  {elapsed:.0f}s\n")

    print("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

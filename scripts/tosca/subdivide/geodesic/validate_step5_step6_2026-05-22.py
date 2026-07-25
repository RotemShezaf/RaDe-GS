#!/usr/bin/env python3
"""validate_step5_step6_2026-05-22.py

Comprehensive validator for the Step 5 (1 source × VTP+MMP) + Step 6
(31 extra sources × MMP) geodesic runs launched on 2026-05-22.

For each shape listed in
``DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt``
this driver:

  1. **Completion**
     - Counts ``gt_partial/sources_batch_*.npz`` under both
       ``<base>/geodesic_distance/`` (VTP) and
       ``<base>/geodesic_distance_mmp_debug/`` (MMP).
     - Reports vs ``--expected_vtp_sources`` (default 1) and
       ``--expected_mmp_sources`` (default 32).
     - Lists missing source indices.

  2. **Numerical sanity** (per subdir, partial-aware)
     - Delegates to ``GenerateData.validate_all_geodesics_tosca.validate_one``
       which already implements: non-negativity, self-distance,
       triangle inequality, Euclidean lower bound, symmetry,
       distance statistics, closest-mesh mapping, inf-leniency,
       per-source max histogram.

  3. **Cross-backend agreement (VTP vs MMP, src #0)**
     - Loads ``sources_batch_0_0_1.npz`` from both subdirs.
     - Restricts to the intersection of finite columns and reports
       (max_abs_diff, mean_abs_diff, rms, relative rms).

  4. **Log scan**
     - Greps ``--log_dirs`` for Traceback / Killed / per_source_timeout /
       "Error" / "MemoryError"; surfaces offending logs per shape.

  5. **Optional merge** (``--merge``)
     - For each shape whose MMP partial count reaches
       ``--expected_mmp_sources``, runs the compute script with
       ``--merge_only --output_subdir geodesic_distance_mmp_debug``
       to produce ``gt_geodesic.npz``.

Outputs:
  - Per-shape JSON report under each subdir as
    ``step6_validation_report.json``.
  - Aggregate table to ``--out_table`` and JSON to ``--out_json``.

USAGE
-----
    python scripts/tosca/subdivide/geodesic/validate_step5_step6_2026-05-22.py \\
        [--sources_txt PATH] [--expected_mmp_sources 32] \\
        [--cross_backend] [--merge] [--out_table PATH] [--out_json PATH]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# Reuse the canonical single-dir validator.
sys.path.insert(0, str(Path(__file__).resolve().parents[4]))
from GenerateData.validate_all_geodesics_tosca import (  # noqa: E402
    _load_partial,
    _load_finished,
    validate_one,
)

REPO_ROOT = Path("/home/rotem.shezaf/RaDe-GS")
COMPUTE_PY = REPO_ROOT / "GenerateData/compute_gaussian_geodesic_distances_tosca.py"
PY_BIN = Path("/home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python")
# Add repo root to sys.path so `from utils.misc import fps_gs` works
# (and the compute_gaussian_... module's select_sources_near_gaussians).
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "GenerateData"))
DEFAULT_SOURCES_TXT = (
    REPO_ROOT
    / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
)
DEFAULT_LOG_GLOBS = [
    "scripts/tosca/subdivide/geodesic/_step5_logs_*",
    "scripts/tosca/subdivide/geodesic/_step6_logs_*",
]


# ── helpers ────────────────────────────────────────────────────────────────

# Filename: ``sources_batch_<batch_idx>_<first_src_VERTEX_idx>_<last_src_VERTEX_idx+1>.npz``
# The two trailing integers are MESH VERTEX INDICES (not FPS-pool slice
# indices), so they vary per shape and per source.  For our 2026-05-22 runs
# each batch file holds exactly ONE source, so #files == #sources.
_BATCH_RE = re.compile(r"sources_batch_\d+_(\d+)_(\d+)\.npz$")


def _read_shapes(sources_txt: Path) -> list[tuple[str, str, Path]]:
    """Return list of (shape, sweep, base_path)."""
    out = []
    for line in sources_txt.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        base = Path(line)
        # .../ncc_3d_texture/<shape>/.../<sweep>
        parts = base.parts
        try:
            i = parts.index("ncc_3d_texture")
        except ValueError:
            continue
        shape = parts[i + 1]
        sweep = parts[-1]
        out.append((shape, sweep, base))
    return out


def _partial_source_count(partial_dir: Path) -> tuple[int, list[int]]:
    """Count distinct source vertex indices across all batch files.

    Opens each ``sources_batch_*.npz`` and reads ``source_indices`` (the
    array of mesh vertex indices computed in that batch).  Returns the
    total count and the sorted list of unique source vertex indices.
    """
    if not partial_dir.exists():
        return 0, []
    seen: set[int] = set()
    for f in sorted(partial_dir.glob("sources_batch_*.npz")):
        try:
            a = np.load(f)
            seen.update(int(x) for x in a["source_indices"])
        except Exception:  # noqa: BLE001
            continue
    return len(seen), sorted(seen)


def _completion_check(
    partial_dir: Path, expected: int
) -> dict:
    n_files = 0
    if partial_dir.exists():
        n_files = len(list(partial_dir.glob("sources_batch_*.npz")))
    n_sources, src_verts = _partial_source_count(partial_dir)
    return {
        "expected_sources": int(expected),
        "n_partial_files": int(n_files),
        "n_distinct_sources": int(n_sources),
        "is_complete": n_sources >= expected,
        "source_vertex_indices_sample": src_verts[:8],
    }


def _load_src0_distances_any(partial_dir: Path) -> Optional[dict]:
    """Load the batch file produced by step 5 (single source FPS-#0).

    Step 5 used ``--current_sources 1 --fps_seed 0`` so the resulting batch
    file contains exactly one source.  Step 6 added 31 more batch files
    (each also 1 source).  We pick the LEXICOGRAPHICALLY FIRST batch file
    — i.e. the one with the smallest leading mesh-vertex index in its
    name — which by FPS-seed determinism is the same source across both
    backends.  If multiple step 5 reruns left several files, we take the
    smallest source-vertex value as the canonical 'first FPS source'.
    """
    if not partial_dir.exists():
        return None
    smallest_src = None
    chosen = None
    for cand in partial_dir.glob("sources_batch_*.npz"):
        try:
            a = np.load(cand)
            sv = int(a["source_indices"][0])
        except Exception:  # noqa: BLE001
            continue
        if smallest_src is None or sv < smallest_src:
            smallest_src = sv
            chosen = a
    if chosen is None:
        return None
    return {
        "source_indices": chosen["source_indices"],
        "source_gaussian_indices": chosen["source_gaussian_indices"],
        "geodesic_distances": chosen["geodesic_distances"],
    }


def _cross_backend_compare(
    vtp_dir: Path, mmp_dir: Path
) -> dict:
    # For our runs source #0 is the FPS-of-1 from a 64-pool with seed 0.
    # The MMP and VTP source-vertex index will match by construction.
    vtp = _load_src0_distances_any(vtp_dir / "gt_partial")
    mmp = _load_src0_distances_any(mmp_dir / "gt_partial")
    if vtp is None or mmp is None:
        return {
            "passed": None,
            "note": "missing src#0 batch in one or both backends",
            "vtp_present": vtp is not None,
            "mmp_present": mmp is not None,
        }
    # src#0 should map to same Gaussian since fps_seed=0, same pool
    vtp_g = int(vtp["source_gaussian_indices"][0])
    mmp_g = int(mmp["source_gaussian_indices"][0])
    if vtp_g != mmp_g:
        return {
            "passed": False,
            "note": "src#0 picks different gaussian across backends",
            "vtp_src_gauss": vtp_g,
            "mmp_src_gauss": mmp_g,
        }
    v = np.asarray(vtp["geodesic_distances"][0], dtype=np.float64)
    m = np.asarray(mmp["geodesic_distances"][0], dtype=np.float64)
    if v.shape != m.shape:
        return {
            "passed": False,
            "note": "shape mismatch",
            "vtp_shape": list(v.shape),
            "mmp_shape": list(m.shape),
        }
    finite = np.isfinite(v) & np.isfinite(m)
    n_finite = int(finite.sum())
    if n_finite == 0:
        return {"passed": False, "note": "no common finite entries"}
    diff = np.abs(v[finite] - m[finite])
    denom = np.maximum(np.abs(v[finite]), 1e-9)
    rel = diff / denom
    rms = float(np.sqrt(np.mean(diff ** 2)))
    rms_rel = float(np.sqrt(np.mean(rel ** 2)))
    # Heuristic pass: rms_rel < 5% AND max_abs < 10% of MMP max distance
    mmp_scale = float(np.nanmax(m[np.isfinite(m)]))
    max_abs = float(diff.max())
    passed = (rms_rel < 0.05) and (max_abs < 0.10 * mmp_scale)
    return {
        "passed": passed,
        "src_gauss": vtp_g,
        "n_finite": n_finite,
        "n_gauss": int(v.shape[0]),
        "vtp_n_inf": int((~np.isfinite(v)).sum()),
        "mmp_n_inf": int((~np.isfinite(m)).sum()),
        "max_abs_diff": max_abs,
        "mean_abs_diff": float(diff.mean()),
        "rms": rms,
        "rms_relative": rms_rel,
        "mmp_max_distance": mmp_scale,
    }


# ── FPS-determinism check ──────────────────────────────────────────────────


_FPS_POOL_CACHE: dict = {}


def _fps_pool_for_shape(
    embedded_mesh_dir: Path, num_sources: int, fps_seed: int,
    gaussian_positions: np.ndarray,
) -> Optional[set[int]]:
    """Reproduce the final set of source vertex indices (after FPS + nearest-
    gaussian remap) that the compute script would produce for this shape.

    Mirrors ``compute_gaussian_geodesic_distances_tosca.main`` lines ~2046-2090:
      1. ``select_sources_near_gaussians`` with the given seed/num_sources.
      2. KDTree(gaussian_positions).query(source_positions) → nearest gauss.
      3. ``find_closest_mesh_vertices(gaussian_positions[g], mesh_vertices)`` →
         final ``source_indices``.

    Returns the set of these final mesh vertex indices, or ``None`` if the
    embedded mesh is missing.
    """
    cache_key = (str(embedded_mesh_dir), int(num_sources), int(fps_seed))
    if cache_key in _FPS_POOL_CACHE:
        return _FPS_POOL_CACHE[cache_key]
    npz = embedded_mesh_dir / "geodesic_mesh_data.npz"
    if not npz.exists():
        _FPS_POOL_CACHE[cache_key] = None
        return None
    d = np.load(npz, allow_pickle=True)
    V = d["vertices"]
    gvi = d["gaussian_vertex_indices"]
    mcm = d["main_component_vertex_mask"] if "main_component_vertex_mask" in d.files else None

    # Lazy import (heavy deps).
    from GenerateData.compute_gaussian_geodesic_distances_tosca import (  # noqa: E402
        select_sources_near_gaussians,
    )
    from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (  # noqa: E402
        find_closest_mesh_vertices,
    )
    from scipy.spatial import KDTree  # noqa: E402
    src_idx, src_pos = select_sources_near_gaussians(
        mesh_vertices=V,
        gaussian_positions=gaussian_positions,  # used only in legacy mode
        num_sources=num_sources,
        gaussian_vertex_indices=gvi,
        gaussian_main_component_mask=mcm,
        fps_seed=fps_seed,
    )
    # Map FPS-picked sources → nearest gaussian → mesh footprint (this is the
    # actual source_indices the compute script writes).
    _, gauss_idx = KDTree(gaussian_positions).query(src_pos)
    final_idx, _ = find_closest_mesh_vertices(
        gaussian_centers=gaussian_positions[gauss_idx.astype(np.intp)],
        mesh_vertices=V,
    )
    pool = set(int(x) for x in final_idx)
    _FPS_POOL_CACHE[cache_key] = pool
    return pool


def _load_gaussian_positions_from_any_partial(
    *partial_dirs: Path,
) -> Optional[np.ndarray]:
    """Read gaussian_positions from the first existing partial npz."""
    for pd in partial_dirs:
        if not pd.exists():
            continue
        for f in sorted(pd.glob("sources_batch_*.npz")):
            try:
                d = np.load(f, allow_pickle=True)
                if "gaussian_positions" in d.files:
                    return np.asarray(d["gaussian_positions"], dtype=np.float64)
            except Exception:
                continue
    return None


def _fps_membership_check(
    base: Path, vtp_dir: Path, mmp_dir: Path,
    num_sources: int, fps_seed: int,
) -> dict:
    """For each backend, check that every observed source-vertex index lies
    in the (final, post-remap) FPS pool reproduced from the embedded mesh.
    """
    embedded_dir = base / "geodesic_distance" / "embedded_mesh"
    g_pos = _load_gaussian_positions_from_any_partial(
        vtp_dir / "gt_partial", mmp_dir / "gt_partial",
    )
    if g_pos is None:
        return {"passed": None, "note": "no partial file to read gaussian_positions from"}
    try:
        pool = _fps_pool_for_shape(embedded_dir, num_sources, fps_seed, g_pos)
    except Exception as exc:  # noqa: BLE001
        return {"passed": None, "note": f"FPS pool computation failed: {exc!r}"}
    if pool is None:
        return {"passed": None, "note": "embedded mesh missing"}

    result: dict = {
        "fps_pool_size": len(pool),
        "num_sources": num_sources,
        "fps_seed": fps_seed,
        "by_backend": {},
    }
    overall_pass = True
    for tag, sd in (("vtp", vtp_dir), ("mmp", mmp_dir)):
        _, observed = _partial_source_count(sd / "gt_partial")
        unexpected = [i for i in observed if i not in pool]
        passed = len(observed) > 0 and len(unexpected) == 0
        if observed and unexpected:
            overall_pass = False
        result["by_backend"][tag] = {
            "n_observed": len(observed),
            "n_in_pool": len(observed) - len(unexpected),
            "n_unexpected": len(unexpected),
            "unexpected_indices_sample": unexpected[:8],
            "passed": passed if observed else None,
        }
    result["passed"] = overall_pass
    return result


def _scan_logs_for_shape(
    log_files: list[Path], shape: str, sweep: str
) -> dict:
    """Grep each matching log for trouble markers."""
    needles_hard = ("Traceback", "MemoryError", "Killed", "Segmentation fault")
    needles_soft = ("per_source_timeout", "stuck", "WARNING", "degenerate mesh")
    hits = {"hard": [], "soft": []}
    for f in log_files:
        # Match logs whose name contains both shape and sweep token.
        if shape not in f.name or sweep.replace("sweep_", "") not in f.name:
            continue
        try:
            text = f.read_text(errors="ignore")
        except OSError:
            continue
        for kind, needles in (("hard", needles_hard), ("soft", needles_soft)):
            for n in needles:
                if n in text:
                    # capture last matching line
                    last = ""
                    for line in text.splitlines():
                        if n in line:
                            last = line[:200]
                    hits[kind].append({"log": f.name, "needle": n, "line": last})
                    break  # one hit per file per category
    return {
        "passed": len(hits["hard"]) == 0,
        "hard_hits": hits["hard"],
        "soft_hits": hits["soft"],
    }


def _maybe_merge(
    base: Path, shape: str, subdir: str, completion: dict, dry_run: bool
) -> dict:
    if not completion["is_complete"]:
        return {"ran": False, "reason": "incomplete"}
    finished = base / subdir / "gt_geodesic.npz"
    if finished.exists():
        return {"ran": False, "reason": "already merged"}
    cmd = [
        str(PY_BIN), "-u", str(COMPUTE_PY),
        "--gaussian_output", str(base),
        "--shape", shape,
        "--data_root", str(REPO_ROOT / "TrainData/TOSCA/processed"),
        "--mesh_type", "gt",
        "--merge_only",
        "--output_subdir", subdir,
    ]
    if dry_run:
        return {"ran": False, "reason": "dry_run", "cmd": " ".join(cmd)}
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    return {
        "ran": True,
        "returncode": r.returncode,
        "stdout_tail": r.stdout.splitlines()[-10:],
        "stderr_tail": r.stderr.splitlines()[-10:],
        "produced": finished.exists(),
    }


# ── main ───────────────────────────────────────────────────────────────────


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sources_txt", type=Path, default=DEFAULT_SOURCES_TXT)
    p.add_argument("--vtp_subdir", default="geodesic_distance")
    p.add_argument("--mmp_subdir", default="geodesic_distance_mmp_debug")
    p.add_argument("--expected_vtp_sources", type=int, default=1)
    p.add_argument("--expected_mmp_sources", type=int, default=32)
    p.add_argument("--inf_frac_threshold", type=float, default=5e-3)
    p.add_argument("--log_globs", nargs="*", default=DEFAULT_LOG_GLOBS,
                   help="Glob patterns (relative to repo root) for log dirs.")
    p.add_argument("--cross_backend", action="store_true", default=True,
                   help="Compare VTP vs MMP src#0 (default: on).")
    p.add_argument("--no_cross_backend", dest="cross_backend",
                   action="store_false")
    p.add_argument("--fps_check", action="store_true", default=True,
                   help="Reproduce the FPS pool (num_sources=64, fps_seed=0) "
                        "from each shape's embedded mesh and verify every "
                        "observed source-vertex index belongs to that pool.")
    p.add_argument("--no_fps_check", dest="fps_check", action="store_false")
    p.add_argument("--fps_num_sources", type=int, default=64)
    p.add_argument("--fps_seed", type=int, default=0)
    p.add_argument("--merge", action="store_true",
                   help="Run --merge_only for MMP-complete shapes.")
    p.add_argument("--merge_dry_run", action="store_true",
                   help="Show the merge command but don't execute.")
    p.add_argument("--shapes", default="",
                   help="Comma-separated <shape>|<sweep> filter.")
    p.add_argument("--out_json", type=Path,
                   default=Path("/tmp/step6_validation.json"))
    p.add_argument("--out_table", type=Path,
                   default=Path("/tmp/step6_validation.txt"))
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def _gather_log_files(globs: list[str]) -> list[Path]:
    files: list[Path] = []
    for g in globs:
        for d in REPO_ROOT.glob(g):
            if d.is_dir():
                files.extend(sorted(d.glob("*.log")))
    return files


def main() -> int:
    args = parse_args()
    shapes = _read_shapes(args.sources_txt)
    if args.shapes:
        want = set(args.shapes.split(","))
        shapes = [t for t in shapes if f"{t[0]}|{t[1]}" in want]
    print(f"Validating {len(shapes)} shapes")

    log_files = _gather_log_files(args.log_globs)
    print(f"Scanning {len(log_files)} log files from {len(args.log_globs)} globs")

    reports: list[dict] = []
    t0 = time.time()
    for i, (shape, sweep, base) in enumerate(shapes, 1):
        if not args.quiet:
            print(f"[{i:2d}/{len(shapes)}] {shape}/{sweep}")
        vtp_dir = base / args.vtp_subdir
        mmp_dir = base / args.mmp_subdir

        rep: dict = {
            "shape": shape, "sweep": sweep, "base": str(base),
            "vtp": {}, "mmp": {},
        }

        # Completion + numerics for each backend
        for tag, sd, expected in (
            ("vtp", vtp_dir, args.expected_vtp_sources),
            ("mmp", mmp_dir, args.expected_mmp_sources),
        ):
            sub: dict = {}
            sub["completion"] = _completion_check(sd / "gt_partial", expected)
            if sd.exists():
                try:
                    sub["numerics"] = validate_one(sd, args.inf_frac_threshold)
                except Exception as exc:  # noqa: BLE001
                    sub["numerics"] = {"error": repr(exc)}
            else:
                sub["numerics"] = {"error": "subdir missing"}
            rep[tag] = sub

        # Cross-backend
        if args.cross_backend:
            rep["cross_backend"] = _cross_backend_compare(vtp_dir, mmp_dir)

        # FPS-determinism membership check
        if args.fps_check:
            rep["fps_membership"] = _fps_membership_check(
                base, vtp_dir, mmp_dir,
                args.fps_num_sources, args.fps_seed,
            )

        # Log scan
        rep["log_scan"] = _scan_logs_for_shape(log_files, shape, sweep)

        # Merge
        if args.merge or args.merge_dry_run:
            rep["merge_mmp"] = _maybe_merge(
                base, shape, args.mmp_subdir, rep["mmp"]["completion"],
                dry_run=args.merge_dry_run,
            )

        # Write per-shape report
        for tag, sd in (("vtp", vtp_dir), ("mmp", mmp_dir)):
            try:
                sd.mkdir(parents=True, exist_ok=True)
                (sd / "step6_validation_report.json").write_text(
                    json.dumps(rep, indent=2, default=str)
                )
            except OSError:
                pass

        reports.append(rep)

    print(f"\nDone in {time.time()-t0:.1f}s")

    # ── Build table ────────────────────────────────────────────────────
    hdr = (
        f"{'shape/sweep':<28} "
        f"{'vtp':>5} {'mmp':>5} "
        f"{'vtp_fail':<24} {'mmp_fail':<24} "
        f"{'cross':<6} {'fps':<6} {'logs':<5}"
    )
    lines = [hdr, "-" * len(hdr)]
    for r in reports:
        sp = f"{r['shape']}/{r['sweep']}"[:28]
        vc = r["vtp"]["completion"]
        mc = r["mmp"]["completion"]
        v_n = r["vtp"].get("numerics", {})
        m_n = r["mmp"].get("numerics", {})
        v_fail = ",".join(v_n.get("hard_fails", []) or
                          ([v_n["error"][:25]] if "error" in v_n else []))
        m_fail = ",".join(m_n.get("hard_fails", []) or
                          ([m_n["error"][:25]] if "error" in m_n else []))
        cb = r.get("cross_backend", {})
        if cb.get("passed") is True:
            cross = "PASS"
        elif cb.get("passed") is False:
            cross = "FAIL"
        else:
            cross = "n/a"
        fm = r.get("fps_membership", {})
        if fm.get("passed") is True:
            fps_tag = "PASS"
        elif fm.get("passed") is False:
            fps_tag = "FAIL"
        else:
            fps_tag = "n/a"
        ls = r["log_scan"]
        logs = (f"H{len(ls['hard_hits'])}S{len(ls['soft_hits'])}"
                if (ls['hard_hits'] or ls['soft_hits']) else "ok")
        lines.append(
            f"{sp:<28} "
            f"{vc['n_distinct_sources']:>2d}/{vc['expected_sources']:<2d} "
            f"{mc['n_distinct_sources']:>2d}/{mc['expected_sources']:<2d} "
            f"{v_fail[:24]:<24} {m_fail[:24]:<24} "
            f"{cross:<6} {fps_tag:<6} {logs:<5}"
        )
    table = "\n".join(lines)
    args.out_table.write_text(table + "\n")
    args.out_json.write_text(json.dumps(reports, indent=2, default=str))
    print(f"\nTable → {args.out_table}\nJSON  → {args.out_json}\n")
    print(table)

    n_vtp_complete = sum(1 for r in reports if r["vtp"]["completion"]["is_complete"])
    n_mmp_complete = sum(1 for r in reports if r["mmp"]["completion"]["is_complete"])
    n_cross_pass = sum(1 for r in reports
                        if r.get("cross_backend", {}).get("passed") is True)
    n_fps_pass = sum(1 for r in reports
                      if r.get("fps_membership", {}).get("passed") is True)
    n_fps_fail = sum(1 for r in reports
                      if r.get("fps_membership", {}).get("passed") is False)
    n_log_clean = sum(1 for r in reports if not r["log_scan"]["hard_hits"])
    print(f"\nSummary: {len(reports)} shapes")
    print(f"  VTP complete ({args.expected_vtp_sources} srcs): {n_vtp_complete}")
    print(f"  MMP complete ({args.expected_mmp_sources} srcs): {n_mmp_complete}")
    print(f"  Cross-backend pass: {n_cross_pass}")
    print(f"  FPS-membership: {n_fps_pass} pass / {n_fps_fail} fail")
    print(f"  Log scan clean    : {n_log_clean}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

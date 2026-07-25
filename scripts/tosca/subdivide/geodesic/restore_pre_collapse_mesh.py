#!/usr/bin/env python3
"""
Restore pre-collapse mesh + MMP data from .bak_pre_collapse_* files.

The Track-A sliver-collapse approach (collapse_slivers_and_remap.py) produced
corrupt MMP distances (triangle inequality violations up to ~600). This script
reverts each sweep to the pre-collapse state by:

  1. Renaming current mesh/MMP files → .bak_post_collapse_<TS> (recoverable)
  2. Copying .bak_pre_collapse_* → active files
  3. Handling gt_partial: only touch if gt_partial_translated_v1.json marker exists
  4. Deleting orphan_fix_v1_applied.json (no longer valid)
  5. Writing restore_pre_collapse_applied.json marker

Cross-check against tarballs in _geodesic_backups_2026-05-23/ is optional
(--skip-tarball-check to disable; tarballs are ~500MB each so it's slow).

Usage:
  # Dry run on one sweep
  python restore_pre_collapse_mesh.py --sweep <abs_path_to_sweep_dir> --dry-run

  # Actually restore one sweep
  python restore_pre_collapse_mesh.py --sweep <abs_path_to_sweep_dir>

  # Restore all sweeps from shapes list
  python restore_pre_collapse_mesh.py --all

  # Restore only specific shapes
  python restore_pre_collapse_mesh.py --all --shapes wolf0 cat0
"""
from __future__ import annotations

import argparse
import datetime as dt
import io
import json
import logging
import shutil
import sys
import tarfile
import traceback
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[4]
SHAPES_LIST = REPO_ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
BACKUP_DIR = REPO_ROOT / "TrainData/_geodesic_backups_2026-05-23"


# ─────────────────────────────────────────────────────────────────────────────
# Sweep discovery
# ─────────────────────────────────────────────────────────────────────────────

def load_all_sweeps(shapes_filter: list[str] | None = None) -> list[Path]:
    sweeps = []
    for line in SHAPES_LIST.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        if shapes_filter:
            # shape name is the 7th component from root: .../ncc_3d_texture/<shape>/...
            try:
                shape = p.parts[p.parts.index("ncc_3d_texture") + 1]
            except (ValueError, IndexError):
                shape = p.name
            if shape not in shapes_filter:
                continue
        sweeps.append(p)
    return sweeps


# ─────────────────────────────────────────────────────────────────────────────
# Bak discovery helpers
# ─────────────────────────────────────────────────────────────────────────────

def find_bak_suffix(directory: Path, filename: str) -> str | None:
    """Return the .bak_pre_collapse_YYYYMMDD_HHMMSS suffix found for filename in directory."""
    pattern = f"{filename}.bak_pre_collapse_*"
    hits = sorted(directory.glob(pattern))
    if not hits:
        return None
    # Use the latest timestamp if multiple (shouldn't happen)
    return hits[-1].suffix + "".join(hits[-1].suffixes[1:])  # .bak_pre_collapse_YYYYMMDD_HHMMSS


def find_bak_file(directory: Path, filename: str) -> Path | None:
    """Return the .bak_pre_collapse_* file for filename in directory, or None."""
    pattern = f"{filename}.bak_pre_collapse_*"
    hits = sorted(directory.glob(pattern))
    return hits[-1] if hits else None


def find_bak_ts(directory: Path, filename: str) -> str | None:
    """Return just the timestamp string YYYYMMDD_HHMMSS from the bak suffix."""
    bak = find_bak_file(directory, filename)
    if bak is None:
        return None
    # Name: <filename>.bak_pre_collapse_YYYYMMDD_HHMMSS
    suffix = bak.name[len(filename):]  # .bak_pre_collapse_YYYYMMDD_HHMMSS
    return suffix.replace(".bak_pre_collapse_", "")


# ─────────────────────────────────────────────────────────────────────────────
# Tarball cross-check
# ─────────────────────────────────────────────────────────────────────────────

def _parse_shape_sweep(sweep: Path) -> tuple[str, str]:
    """Extract (shape, sweep_tag) from path like .../ncc_3d_texture/<shape>/.../sweep_uXX."""
    parts = sweep.parts
    try:
        ncc_idx = parts.index("ncc_3d_texture")
        shape = parts[ncc_idx + 1]
    except ValueError:
        shape = "unknown"
    sweep_tag = sweep.name.replace("sweep_", "")  # u8, u17, u15_okd, …
    return shape, sweep_tag


def tarball_cross_check(sweep: Path, bak_mesh_path: Path, log: logging.Logger) -> bool:
    """Compare vertex count + first 100 vertices of bak mesh vs tarball. Returns True if ok."""
    shape, sweep_tag = _parse_shape_sweep(sweep)
    tarball = BACKUP_DIR / f"{shape}__{sweep_tag}__geodesic.tar.gz"
    if not tarball.exists():
        log.warning("tarball not found: %s — skipping cross-check", tarball)
        return True  # treat as ok if no tarball

    member_path = "geodesic_distance/embedded_mesh/geodesic_mesh_data.npz"
    try:
        with tarfile.open(tarball, "r:gz") as tf:
            try:
                member = tf.getmember(member_path)
            except KeyError:
                log.warning("member %s not in tarball — skipping cross-check", member_path)
                return True
            buf = tf.extractfile(member).read()
        tar_npz = np.load(io.BytesIO(buf), allow_pickle=True)
        tar_v = tar_npz["vertices"]
    except Exception as exc:
        log.warning("tarball read error: %s — skipping cross-check", exc)
        return True

    try:
        bak_npz = np.load(bak_mesh_path, allow_pickle=True)
        bak_v = bak_npz["vertices"]
    except Exception as exc:
        log.error("bak mesh read error: %s", exc)
        return False

    if tar_v.shape != bak_v.shape:
        log.error("CROSS-CHECK FAIL: tarball V=%d bak V=%d", len(tar_v), len(bak_v))
        return False

    n = min(100, len(tar_v))
    max_diff = float(np.abs(tar_v[:n] - bak_v[:n]).max())
    if max_diff > 1e-6:
        log.error("CROSS-CHECK FAIL: max vertex diff %.2e (first %d verts)", max_diff, n)
        return False

    log.info("cross-check OK: V=%d, max_diff=%.2e", len(tar_v), max_diff)
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Per-sweep restore
# ─────────────────────────────────────────────────────────────────────────────

def restore_sweep(
    sweep: Path,
    dry_run: bool,
    skip_tarball_check: bool,
    log: logging.Logger,
) -> dict:
    """Restore one sweep. Returns status dict."""
    ts_now = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    shape, sweep_tag = _parse_shape_sweep(sweep)
    log.info("─── %s / %s  (sweep=%s)", shape, sweep_tag, sweep.name)

    mesh_dir = sweep / "geodesic_distance" / "embedded_mesh"
    mmp_dir = sweep / "geodesic_distance_mmp_debug"
    cache_dir = mmp_dir / "mesh_batch_cache"
    partial_dir = mmp_dir / "gt_partial"

    # ── 1. Verify bak exists for the mesh ──────────────────────────────────
    mesh_npz = mesh_dir / "geodesic_mesh_data.npz"
    bak_mesh = find_bak_file(mesh_dir, "geodesic_mesh_data.npz")
    if bak_mesh is None:
        log.error("no bak_pre_collapse found for mesh in %s — skipping", mesh_dir)
        return {"sweep": str(sweep), "status": "skip_no_bak"}

    bak_ts = find_bak_ts(mesh_dir, "geodesic_mesh_data.npz")
    log.info("bak_ts=%s  bak_mesh=%s", bak_ts, bak_mesh.name)

    # ── 2. Cross-check vs tarball ──────────────────────────────────────────
    if not skip_tarball_check:
        ok = tarball_cross_check(sweep, bak_mesh, log)
        if not ok:
            log.error("tarball cross-check failed — skipping %s/%s", shape, sweep_tag)
            return {"sweep": str(sweep), "status": "fail_tarball_check"}

    if dry_run:
        log.info("[DRY] would restore mesh + %d cache files",
                 len(list(cache_dir.glob("mesh_batch_*.npz"))) if cache_dir.exists() else 0)
        return {"sweep": str(sweep), "status": "dry_run"}

    n_restored_cache = 0
    n_restored_partial = 0

    # ── 3. Restore mesh (geodesic_mesh_data.npz) ───────────────────────────
    if mesh_npz.exists():
        dst_bak = mesh_dir / f"geodesic_mesh_data.npz.bak_post_collapse_{ts_now}"
        shutil.move(str(mesh_npz), str(dst_bak))
        log.info("renamed mesh → %s", dst_bak.name)
    shutil.copy2(str(bak_mesh), str(mesh_npz))
    log.info("restored mesh from %s", bak_mesh.name)

    # ── 4. Restore geodesic_mesh.ply (if bak exists) ──────────────────────
    ply_path = mesh_dir / "geodesic_mesh.ply"
    bak_ply = find_bak_file(mesh_dir, "geodesic_mesh.ply")
    if bak_ply is not None:
        if ply_path.exists():
            shutil.move(str(ply_path), str(mesh_dir / f"geodesic_mesh.ply.bak_post_collapse_{ts_now}"))
        shutil.copy2(str(bak_ply), str(ply_path))
        log.info("restored geodesic_mesh.ply from %s", bak_ply.name)

    # ── 5. Delete orphan_fix_v1_applied.json (no longer valid) ─────────────
    orphan_marker = mesh_dir / "orphan_fix_v1_applied.json"
    if orphan_marker.exists():
        orphan_marker.unlink()
        log.info("deleted orphan_fix_v1_applied.json")

    # ── 6. Restore mesh_batch_cache ────────────────────────────────────────
    if cache_dir.exists():
        current_cache = sorted(cache_dir.glob("mesh_batch_*.npz"))
        for cf in current_cache:
            bak_cf = find_bak_file(cache_dir, cf.name)
            if bak_cf is None:
                log.warning("no bak for cache file %s — leaving in place", cf.name)
                continue
            dst_bak = cache_dir / f"{cf.name}.bak_post_collapse_{ts_now}"
            shutil.move(str(cf), str(dst_bak))
            shutil.copy2(str(bak_cf), str(cf))
            n_restored_cache += 1
        log.info("restored %d mesh_batch_cache files", n_restored_cache)
    else:
        log.info("no mesh_batch_cache dir — skipping")

    # ── 7. Handle gt_partial: only if translated marker exists ─────────────
    translated_marker = partial_dir / "gt_partial_translated_v1.json"
    if translated_marker.exists():
        log.info("gt_partial was translated (marker found) — restoring from bak")
        current_partials = sorted(partial_dir.glob("sources_batch_*.npz"))
        for pf in current_partials:
            bak_pf = find_bak_file(partial_dir, pf.name)
            if bak_pf is None:
                log.warning("no bak for gt_partial %s — renaming to post_collapse bak", pf.name)
                shutil.move(str(pf), str(partial_dir / f"{pf.name}.bak_post_collapse_{ts_now}"))
                continue
            dst_bak = partial_dir / f"{pf.name}.bak_post_collapse_{ts_now}"
            shutil.move(str(pf), str(dst_bak))
            shutil.copy2(str(bak_pf), str(pf))
            n_restored_partial += 1
        # Remove the translated marker
        translated_marker.unlink()
        log.info("restored %d gt_partial files, removed translated marker", n_restored_partial)
    else:
        log.info("gt_partial not translated — leaving as-is")

    # ── 8. Write restore marker ────────────────────────────────────────────
    m = np.load(mesh_npz, allow_pickle=True)
    v_count = int(len(m["vertices"]))
    marker = mmp_dir / "restore_pre_collapse_applied.json"
    marker.write_text(json.dumps({
        "sweep": str(sweep),
        "shape": shape,
        "sweep_tag": sweep_tag,
        "bak_ts": bak_ts,
        "restore_ts": ts_now,
        "V_old": v_count,
        "n_restored_cache": n_restored_cache,
        "n_restored_partial": n_restored_partial,
    }, indent=2))
    log.info("wrote restore marker: V_old=%d", v_count)

    return {
        "sweep": str(sweep),
        "status": "ok",
        "V_old": v_count,
        "n_restored_cache": n_restored_cache,
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--sweep", type=Path,
                     help="Absolute path to a single sweep directory.")
    grp.add_argument("--all", action="store_true",
                     help="Process all sweeps from shapes list.")
    ap.add_argument("--shapes", nargs="+", default=None,
                    help="With --all: restrict to these shape names.")
    ap.add_argument("--dry-run", action="store_true",
                    help="Print what would happen; do not modify any files.")
    ap.add_argument("--skip-tarball-check", action="store_true",
                    help="Skip the slow tarball cross-check (just use bak files).")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("restore_pre_collapse")

    if args.sweep:
        sweeps = [args.sweep]
    else:
        sweeps = load_all_sweeps(args.shapes)
        log.info("loaded %d sweeps from shapes list", len(sweeps))

    results = []
    for sweep in sweeps:
        try:
            r = restore_sweep(sweep, args.dry_run, args.skip_tarball_check, log)
        except Exception as exc:
            log.error("EXCEPTION on %s: %s\n%s", sweep, exc, traceback.format_exc())
            r = {"sweep": str(sweep), "status": "exception", "error": str(exc)}
        results.append(r)

    n_ok = sum(1 for r in results if r["status"] == "ok")
    n_dry = sum(1 for r in results if r["status"] == "dry_run")
    n_skip = sum(1 for r in results if r["status"].startswith("skip"))
    n_fail = sum(1 for r in results if r["status"] not in ("ok", "dry_run", "skip_no_bak"))

    log.info("─── DONE: ok=%d dry=%d skip=%d fail=%d / total=%d",
             n_ok, n_dry, n_skip, n_fail, len(results))
    for r in results:
        if r["status"] not in ("ok", "dry_run"):
            log.warning("  %s → %s", Path(r["sweep"]).name, r["status"])
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

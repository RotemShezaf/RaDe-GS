#!/usr/bin/env python3
"""
Script B — Integrate FMM repair partials into a final symmetrized gt_geodesic.npz.

Reads:
  <base>/geodesic_distance_mmp_debug/gt_partial/sources_batch_*.npz   (original MMP)
  <base>/geodesic_distance_mmp_debug/repair_partial/repair_<srcgi>.npz (FMM repair)

Writes (per user Q10 — backward-compat path for downstream training):
  <base>/geodesic_distance/gt_geodesic.npz                            (REPAIRED, symmetrized)

The original unrepaired data is preserved at
  <base>/geodesic_distance_mmp_debug/gt_geodesic.npz
(left alone — generated separately by step7_merge_symmetrize_2026-05-22.py).

Pipeline:
  1. Load all original MMP partials → concat → dedup → sort by source_gaussian_indices
  2. For each source row: if a matching repair_<srcgi>.npz exists, overwrite cells where
     sentinel_mask is True with the repaired values.
  3. Apply min(D, D.T) symmetrization on the source×source sub-block.
  4. Save NPZ with new fields: was_sentinel_mask, still_unreachable_mask, repair_method,
     repair_summary (json string with counts).

Usage:
    python integrate_fmm_repair.py --base <abs_path>
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np


# ────────────────────────────────────────────────────────────────────────────
def merge_partials(partial_dir: Path, log: logging.Logger) -> dict:
    files = sorted(partial_dir.glob("sources_batch_*.npz"))
    if not files:
        raise FileNotFoundError(f"no partials in {partial_dir}")

    src_idx_list, src_pos_list, geo_list, src_g_list = [], [], [], []
    gauss_pos = closest_mi = closest_md = None
    for pf in files:
        d = np.load(pf)
        if gauss_pos is None:
            gauss_pos = d["gaussian_positions"]
            closest_mi = d["closest_mesh_indices"]
            closest_md = d["closest_mesh_distances"]
        src_idx_list.append(d["source_indices"])
        src_pos_list.append(d["source_positions"])
        geo_list.append(d["geodesic_distances"])
        src_g_list.append(d["source_gaussian_indices"])

    src_idx = np.concatenate(src_idx_list, 0)
    src_pos = np.concatenate(src_pos_list, 0)
    geo = np.concatenate(geo_list, 0)
    src_g = np.concatenate(src_g_list, 0)

    # Dedup: keep last per source_gaussian_indices
    _, uniq_first = np.unique(src_g[::-1], return_index=True)
    keep = np.sort(len(src_g) - 1 - uniq_first)
    src_idx = src_idx[keep]
    src_pos = src_pos[keep]
    geo = geo[keep]
    src_g = src_g[keep]

    # Sort canonical
    order = np.argsort(src_g)
    return {
        "src_idx": src_idx[order],
        "src_pos": src_pos[order],
        "geo": geo[order].astype(np.float64),
        "src_g": src_g[order],
        "gauss_pos": gauss_pos,
        "closest_mi": closest_mi,
        "closest_md": closest_md,
        "n_files": len(files),
    }


# ────────────────────────────────────────────────────────────────────────────
def apply_repairs(
    geo: np.ndarray,
    src_g: np.ndarray,
    repair_dir: Path,
    log: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Returns:
      was_sentinel_mask : [S, G] bool
      still_unreach_mask : [S, G] bool
      summary : dict
    `geo` is mutated in-place (sentinel cells overwritten by FMM repair values).
    """
    n_s, n_g = geo.shape
    was_sentinel = np.zeros((n_s, n_g), dtype=bool)
    still_unreach = np.zeros((n_s, n_g), dtype=bool)
    n_repaired_rows = 0
    n_missing_rows = 0
    n_cells_overwritten = 0
    n_cells_unreachable = 0

    for s_idx, gi in enumerate(src_g):
        rp = repair_dir / f"repair_{int(gi)}.npz"
        if not rp.exists():
            n_missing_rows += 1
            log.debug("  no repair file for src_g=%d (row %d)", gi, s_idx)
            continue
        r = np.load(rp)
        repaired_dist = r["repaired_distances"]
        sent_mask = r["sentinel_mask"].astype(bool)
        unr_mask = r["still_unreachable_mask"].astype(bool)

        if repaired_dist.shape[0] != n_g:
            log.error(
                "repair file %s has %d gaussians, expected %d — skipping",
                rp.name, repaired_dist.shape[0], n_g,
            )
            n_missing_rows += 1
            continue

        # Overwrite ONLY sentinel cells (per user Q4)
        geo[s_idx, sent_mask] = repaired_dist[sent_mask]
        was_sentinel[s_idx] = sent_mask
        still_unreach[s_idx] = unr_mask

        n_repaired_rows += 1
        n_cells_overwritten += int(sent_mask.sum())
        n_cells_unreachable += int(unr_mask.sum())

    summary = {
        "n_repaired_rows": n_repaired_rows,
        "n_missing_rows": n_missing_rows,
        "n_cells_overwritten": n_cells_overwritten,
        "n_cells_still_unreachable": n_cells_unreachable,
    }
    return was_sentinel, still_unreach, summary


# ────────────────────────────────────────────────────────────────────────────
def symmetrize_source_block(
    geo: np.ndarray,
    src_g: np.ndarray,
    log: logging.Logger,
) -> dict:
    """In-place min(D, D.T) on the source×source sub-block. Returns stats."""
    d_ss = geo[:, src_g]
    diff = np.abs(d_ss - d_ss.T)
    finite = np.isfinite(diff)
    if finite.any():
        max_asym = float(diff[finite].max())
        n_asym_big = int(((diff > 1e-3) & finite).sum() // 2)
    else:
        max_asym = float("inf")
        n_asym_big = 0

    d_ss_sym = np.minimum(d_ss, d_ss.T)
    for i_col, gj in enumerate(src_g):
        geo[:, gj] = d_ss_sym[:, i_col]

    return {"max_asym_before": max_asym, "n_asym_pairs_gt_1e-3_before": n_asym_big}


# ────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--partial-subdir", default="geodesic_distance_mmp_debug",
                    help="Subdir holding gt_partial/ (default mmp_debug).")
    ap.add_argument("--repair-subdir", default="geodesic_distance_mmp_debug",
                    help="Subdir holding repair_partial/.")
    ap.add_argument("--output-subdir", default="geodesic_distance",
                    help="Where to write gt_geodesic.npz (default = standard path).")
    ap.add_argument("--require-num-sources", type=int, default=32,
                    help="Abort if dedup'd source count != this. Use 0 to skip check.")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("fmm_integrate")

    partial_dir = args.base / args.partial_subdir / "gt_partial"
    repair_dir = args.base / args.repair_subdir / "repair_partial"
    out_dir = args.base / args.output_subdir
    out_path = out_dir / "gt_geodesic.npz"

    log.info("base = %s", args.base)
    log.info("partials = %s", partial_dir)
    log.info("repairs  = %s", repair_dir)
    log.info("output   = %s", out_path)

    t0 = time.time()
    log.info("[1/3] merging partials")
    merged = merge_partials(partial_dir, log)
    geo = merged["geo"]
    src_g = merged["src_g"]
    n_s, n_g = geo.shape
    log.info("  S=%d  G=%d  n_files=%d", n_s, n_g, merged["n_files"])

    if args.require_num_sources and n_s != args.require_num_sources:
        log.error("source count mismatch: got %d, require %d — abort",
                  n_s, args.require_num_sources)
        return 2

    log.info("[2/3] applying FMM repairs")
    if not repair_dir.exists():
        log.error("repair dir missing: %s", repair_dir)
        return 3
    was_sent, still_unr, repair_summary = apply_repairs(geo, src_g, repair_dir, log)
    log.info("  repaired_rows=%d  missing_rows=%d  cells_overwritten=%d  still_unreachable=%d",
             repair_summary["n_repaired_rows"],
             repair_summary["n_missing_rows"],
             repair_summary["n_cells_overwritten"],
             repair_summary["n_cells_still_unreachable"])
    if repair_summary["n_missing_rows"] > 0:
        log.warning("  %d source rows have no repair file (sentinels left untouched)",
                    repair_summary["n_missing_rows"])

    log.info("[3/3] symmetrizing source-source block")
    sym_stats = symmetrize_source_block(geo, src_g, log)
    log.info("  max_asym_before=%.4g  n_asym_pairs_gt_1e-3=%d",
             sym_stats["max_asym_before"], sym_stats["n_asym_pairs_gt_1e-3_before"])

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        gaussian_positions=merged["gauss_pos"],
        source_indices=merged["src_idx"],
        source_positions=merged["src_pos"],
        geodesic_distances=geo,
        closest_mesh_indices=merged["closest_mi"],
        closest_mesh_distances=merged["closest_md"],
        source_gaussian_indices=src_g,
        symmetrization_applied=np.array(True),
        was_sentinel_mask=was_sent,
        still_unreachable_mask=still_unr,
        repair_method=np.array("fmm_warm_start_v1", dtype="U"),
        repair_summary=np.array(json.dumps(repair_summary), dtype="U"),
        symmetrization_summary=np.array(json.dumps(sym_stats), dtype="U"),
    )
    mb = out_path.stat().st_size / 1024 / 1024
    log.info("DONE in %.1fs  wrote %s  (%.1f MB)", time.time() - t0, out_path, mb)
    return 0


if __name__ == "__main__":
    sys.exit(main())

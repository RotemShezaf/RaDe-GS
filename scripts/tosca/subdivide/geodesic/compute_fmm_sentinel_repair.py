#!/usr/bin/env python3
"""
Script A — Compute FMM warm-start repair for MMP sentinel cells.

For one shape `--base`:
  1. Load embedded mesh + per-source partial NPZs (geodesic_distance_mmp_debug/gt_partial)
  2. Detect sentinel cells per source (uniform-value cluster bug in pygeodesic MMP)
  3. Run warm-start FMM seeded from all non-sentinel MMP values
     (`distance.external.fmm.fmmdist.geodesic_distance_warm`)
  4. Save per-source repair partials at
        <base>/geodesic_distance_mmp_debug/repair_partial/repair_<srcgi>.npz

Does NOT modify any original file. Pure compute. Integration is Script B.

Usage:
  python compute_fmm_sentinel_repair.py --base <abs_path_to_sweep_dir> \
      [--max-sentinel-tol 1e-3] [--min-cluster-size 5] [--dry-run] \
      [--only-source-idx N] [--log-level INFO]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

# Resolve repo root and add to sys.path so fmmdist is importable
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from distance.external.fmm.fmmdist import (  # noqa: E402
    MAX_DISTANCE,
    geodesic_distance_warm,
)


# ────────────────────────────────────────────────────────────────────────────
# Sentinel detection
# ────────────────────────────────────────────────────────────────────────────
def detect_sentinels(
    row: np.ndarray,
    tol: float = 1e-3,
    min_cluster: int = 5,
) -> np.ndarray:
    """
    Per-source sentinel detection (Q7 strict rule):
      cells where |d - max(d)| < tol AND count_at_max >= min_cluster.

    `row` is 1D (n_gaussians,).
    Returns bool mask (n_gaussians,) — True where cell is a sentinel.
    """
    finite = np.isfinite(row)
    if not finite.any():
        return np.zeros_like(row, dtype=bool)
    dmax = row[finite].max()
    cand = (np.abs(row - dmax) < tol) & finite
    if cand.sum() < min_cluster:
        return np.zeros_like(row, dtype=bool)
    return cand


# ────────────────────────────────────────────────────────────────────────────
# Core per-source FMM repair
# ────────────────────────────────────────────────────────────────────────────
def repair_one_source(
    vertices: np.ndarray,           # (V, 3) float64
    faces: np.ndarray,              # (T, 3) int32
    gvi: np.ndarray,                # (G,) int32 — gaussian → mesh vertex index
    geo_row: np.ndarray,            # (G,) float64 — MMP distances for this source
    sentinel_mask: np.ndarray,      # (G,) bool
    source_gauss_idx: int,
    log: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """
    Returns:
      repaired_row : (G,) float64 — original values everywhere; FMM values at sentinels;
                                   np.inf at still-unreachable sentinels.
      still_unreachable_mask : (G,) bool — True for sentinels FMM could not reach.
      stats : dict
    """
    n_g = geo_row.shape[0]
    n_v = vertices.shape[0]
    repaired = geo_row.astype(np.float64, copy=True)
    still_unreachable = np.zeros(n_g, dtype=bool)

    n_sentinel = int(sentinel_mask.sum())
    stats = {
        "n_sentinel": n_sentinel,
        "n_unreachable": 0,
        "n_nonsent_changed": 0,
        "max_nonsent_delta": 0.0,
    }
    if n_sentinel == 0:
        return repaired, still_unreachable, stats

    non_sent_g = np.where(~sentinel_mask)[0]
    sent_g = np.where(sentinel_mask)[0]

    # Build per-mesh-vertex init array.
    # For each non-sentinel gaussian g: init[gvi[g]] = geo_row[g] (min if duplicate).
    init = np.full(n_v, MAX_DISTANCE, dtype=np.float64)
    nonsent_mvi = gvi[non_sent_g]
    nonsent_vals = geo_row[non_sent_g].astype(np.float64)

    # In-place min via np.minimum.at (handles duplicates safely)
    np.minimum.at(init, nonsent_mvi, nonsent_vals)

    # Source vertex itself must be 0 (MMP gives 0 at source gaussian — verify)
    src_mvi = int(gvi[source_gauss_idx])
    if init[src_mvi] > 1e-6:
        log.warning(
            "source gaussian %d (mesh v %d) had nonzero init %g; pinning to 0",
            source_gauss_idx, src_mvi, init[src_mvi],
        )
    init[src_mvi] = 0.0

    n_seeded = int((init < MAX_DISTANCE).sum())
    log.info(
        "  FMM input: V=%d, T=%d, sentinels=%d, seeded_mesh_verts=%d (%.2f%%)",
        n_v, faces.shape[0], n_sentinel, n_seeded, 100 * n_seeded / n_v,
    )

    # Run warm-start FMM
    t0 = time.time()
    # geodesic_distance_warm expects (V, T) layout with vertices float64 and faces int32.
    # Make sure faces is int32 contiguous.
    faces_i32 = np.ascontiguousarray(faces, dtype=np.int32)
    verts_f64 = np.ascontiguousarray(vertices, dtype=np.float64)
    result = geodesic_distance_warm(verts_f64, faces_i32, init)
    t1 = time.time()
    log.info("  FMM done in %.1fs (mesh result dtype=%s shape=%s)",
             t1 - t0, result.dtype, result.shape)

    # Extract values for sentinel gaussians
    sent_mvi = gvi[sent_g]
    fmm_vals = result[sent_mvi]
    unreachable_sent = fmm_vals >= MAX_DISTANCE - 1.0
    n_unreachable = int(unreachable_sent.sum())
    fmm_vals_clean = np.where(unreachable_sent, np.inf, fmm_vals)

    repaired[sent_g] = fmm_vals_clean
    still_unreachable[sent_g] = unreachable_sent

    # Sanity: compare FMM with original on non-sentinel cells (per Q6).
    # We seeded those with exact MMP, but FMM may have overwritten if it found
    # shorter paths (means MMP slightly off). Log but don't alter (per Q4: keep originals).
    nonsent_fmm = result[nonsent_mvi]
    nonsent_mmp = geo_row[non_sent_g]
    finite_both = np.isfinite(nonsent_fmm) & np.isfinite(nonsent_mmp)
    if finite_both.any():
        delta = np.abs(nonsent_fmm[finite_both] - nonsent_mmp[finite_both])
        # Cells where FMM reduced the value beyond numerical noise
        n_changed = int((delta > 1e-3).sum())
        stats["n_nonsent_changed"] = n_changed
        stats["max_nonsent_delta"] = float(delta.max())
        if n_changed > 0:
            log.info(
                "  non-sentinel FMM vs MMP: %d cells differ by >1e-3 (max delta %.4g)",
                n_changed, delta.max(),
            )

    stats["n_unreachable"] = n_unreachable
    if n_unreachable > 0:
        log.warning(
            "  %d/%d sentinel cells STILL unreachable after FMM (set to inf)",
            n_unreachable, n_sentinel,
        )
    return repaired, still_unreachable, stats


# ────────────────────────────────────────────────────────────────────────────
# Per-shape driver
# ────────────────────────────────────────────────────────────────────────────
def repair_shape(
    base: Path,
    tol: float,
    min_cluster: int,
    only_source_idx: int | None,
    dry_run: bool,
    log: logging.Logger,
) -> dict:
    mesh_npz = base / "geodesic_distance" / "embedded_mesh" / "geodesic_mesh_data.npz"
    partial_dir = base / "geodesic_distance_mmp_debug" / "gt_partial"
    out_dir = base / "geodesic_distance_mmp_debug" / "repair_partial"

    if not mesh_npz.exists():
        raise FileNotFoundError(f"mesh data missing: {mesh_npz}")
    if not partial_dir.exists():
        raise FileNotFoundError(f"partial dir missing: {partial_dir}")

    log.info("loading mesh: %s", mesh_npz)
    m = np.load(mesh_npz, allow_pickle=True)
    vertices = np.ascontiguousarray(m["vertices"], dtype=np.float64)
    faces = np.ascontiguousarray(m["faces"], dtype=np.int32)
    gvi = np.asarray(m["gaussian_vertex_indices"], dtype=np.int64)
    main_mask = np.asarray(m["main_component_vertex_mask"], dtype=bool)
    n_v = vertices.shape[0]
    n_t = faces.shape[0]
    n_g = gvi.shape[0]
    log.info("  mesh: V=%d T=%d gaussians=%d main_component_verts=%d",
             n_v, n_t, n_g, int(main_mask.sum()))

    # Sanity: gvi values in range and no negative
    if (gvi < 0).any():
        n_neg = int((gvi < 0).sum())
        log.warning("gvi has %d negative entries (disconnected gaussians)", n_neg)
    if (gvi >= n_v).any():
        raise ValueError(f"gvi has out-of-range indices (>= V={n_v})")

    # Sanity (Q2/Q3): per user, projection should be 1:1 per mesh vertex.
    # If duplicates exist, log and continue (we use min via np.minimum.at, safe).
    unique_mvi = np.unique(gvi[gvi >= 0])
    n_dup = int((gvi >= 0).sum()) - unique_mvi.shape[0]
    if n_dup > 0:
        log.warning(
            "gvi has %d duplicates (multiple gaussians → same mesh vert). Using MIN seed.",
            n_dup,
        )
    else:
        log.info("  gvi: no duplicates ✓ (1:1 projection)")

    # Enumerate partial files
    partial_files = sorted(partial_dir.glob("sources_batch_*.npz"))
    log.info("  partial files: %d", len(partial_files))
    if not partial_files:
        return {"base": str(base), "n_sources": 0, "error": "no partial files"}

    out_dir.mkdir(parents=True, exist_ok=True)

    total_stats: list[dict] = []
    for i, pf in enumerate(partial_files):
        d = np.load(pf, allow_pickle=True)
        src_gauss = np.asarray(d["source_gaussian_indices"], dtype=np.int64)
        geo = np.asarray(d["geodesic_distances"], dtype=np.float64)  # (S, G)
        if src_gauss.shape[0] != 1 or geo.shape[0] != 1:
            log.error(
                "expected S=1 per partial file, got S=%d in %s — skipping",
                src_gauss.shape[0], pf.name,
            )
            continue
        srcgi = int(src_gauss[0])
        row = geo[0]
        if only_source_idx is not None and srcgi != only_source_idx:
            continue

        sent_mask = detect_sentinels(row, tol=tol, min_cluster=min_cluster)
        n_sent = int(sent_mask.sum())
        if n_sent == 0:
            log.info("[%d/%d] src=%d  no sentinels detected — skip",
                     i + 1, len(partial_files), srcgi)
            continue

        log.info(
            "[%d/%d] src=%d (gauss idx) sentinels=%d  (file=%s)",
            i + 1, len(partial_files), srcgi, n_sent, pf.name,
        )
        if dry_run:
            continue

        repaired_row, still_unr, stats = repair_one_source(
            vertices=vertices,
            faces=faces,
            gvi=gvi,
            geo_row=row,
            sentinel_mask=sent_mask,
            source_gauss_idx=srcgi,
            log=log,
        )
        stats["src_gauss_idx"] = srcgi
        stats["src_file"] = pf.name
        total_stats.append(stats)

        out_path = out_dir / f"repair_{srcgi}.npz"
        np.savez_compressed(
            out_path,
            source_gaussian_index=np.int64(srcgi),
            repaired_distances=repaired_row.astype(np.float64),
            sentinel_mask=sent_mask,
            still_unreachable_mask=still_unr,
            repair_method=np.array("fmm_warm_start_v1", dtype="U"),
        )
        log.info("  saved %s", out_path.name)

    summary = {
        "base": str(base),
        "n_sources": len(total_stats),
        "stats": total_stats,
    }
    return summary


# ────────────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", required=True, type=Path,
                    help="Absolute path to sweep dir (parent of geodesic_distance_mmp_debug/).")
    ap.add_argument("--max-sentinel-tol", type=float, default=1e-3,
                    help="Tolerance for |d - max(d)| sentinel detection.")
    ap.add_argument("--min-cluster-size", type=int, default=5,
                    help="Minimum count_at_max to flag as sentinel cluster.")
    ap.add_argument("--only-source-idx", type=int, default=None,
                    help="If set, repair only this source gaussian index (debug).")
    ap.add_argument("--dry-run", action="store_true",
                    help="Detect sentinels per source; do NOT run FMM or save.")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("fmm_repair")

    t0 = time.time()
    summary = repair_shape(
        base=args.base,
        tol=args.max_sentinel_tol,
        min_cluster=args.min_cluster_size,
        only_source_idx=args.only_source_idx,
        dry_run=args.dry_run,
        log=log,
    )
    log.info("DONE in %.1fs  repaired_sources=%d",
             time.time() - t0, summary.get("n_sources", 0))
    return 0


if __name__ == "__main__":
    sys.exit(main())

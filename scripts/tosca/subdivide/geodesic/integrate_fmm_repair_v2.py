#!/usr/bin/env python3
"""
Script B v2 — Integrate sparse local-patch FMM repair into final
              symmetrized gt_geodesic.npz.

Reads:
  <base>/geodesic_distance/embedded_mesh/geodesic_mesh_data.npz       (gvi)
  <base>/geodesic_distance_mmp_debug/mesh_batch_cache/mesh_batch_<sv>_<sv>.npz
                                                                      (raw dmesh per source)
  <base>/geodesic_distance_mmp_debug/gt_partial/sources_batch_*.npz   (for gauss_pos,
                                                                       cmi, cmd, source_g_idx)
  <base>/geodesic_distance_mmp_debug/repair_partial/repair_<sv>.npz   (sparse overlay)

Writes:
  <base>/geodesic_distance/gt_geodesic.npz                            (REPAIRED, symmetrized)
  (backup of any existing file → gt_geodesic.npz.pre_repair_<TS>.bak)

For each source:
  dmesh_repaired = dmesh.copy()
  dmesh_repaired[repaired_vert_indices] = repaired_distances        # sparse overlay
  dgauss = dmesh_repaired[gvi]                                       # direct lookup
  # NO inf→2*max substitution; cells stay inf for the rare unfixable singletons.

Symmetrization: min(D, D.T) on source×source sub-block.

Usage:
    python integrate_fmm_repair_v2.py --base <abs_path>
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shutil
import sys
import time
from pathlib import Path

import numpy as np

REPAIR_METHOD_TAG = "local_patch_fmm_v1"


# ────────────────────────────────────────────────────────────────────────────
def load_mesh_gvi(base: Path, log: logging.Logger) -> np.ndarray:
    mesh_npz = base / "geodesic_distance" / "embedded_mesh" / "geodesic_mesh_data.npz"
    d = np.load(mesh_npz, allow_pickle=True)
    gvi = np.asarray(d["gaussian_vertex_indices"], dtype=np.int64)
    log.info("mesh: gvi shape=%s  range=[%d,%d]", gvi.shape, int(gvi.min()), int(gvi.max()))
    return gvi


def enumerate_sources(cache_dir: Path) -> list[int]:
    """Return sorted list of source mesh-vert indices from cache filenames."""
    files = sorted(cache_dir.glob("mesh_batch_*.npz"))
    src_vs = []
    for f in files:
        parts = f.stem.split("_")
        try:
            a = int(parts[-2]); b = int(parts[-1])
            if a == b:
                src_vs.append(a)
        except (ValueError, IndexError):
            continue
    return src_vs


def load_partial_meta(partial_dir: Path, log: logging.Logger) -> dict:
    """Load static metadata (gauss_pos, cmi, cmd) from one gt_partial file,
    and build src_v -> source_gaussian_index mapping from all files.

    IMPORTANT: The mesh may have been remapped (vertex collapse) after the
    gt_partial files were written. In that case d["source_indices"] contains
    OLD (pre-collapse) vertex IDs while the cache filenames use NEW IDs.
    We therefore derive the new source vertex from the batch FILENAME
    (sources_batch_<b>_<start>_<end>.npz → vertices [start, end)) rather than
    from the stale source_indices content.
    """
    files = sorted(partial_dir.glob("sources_batch_*.npz"))
    if not files:
        raise FileNotFoundError(f"no partials in {partial_dir}")
    d0 = np.load(files[0])
    meta = {
        "gauss_pos": d0["gaussian_positions"],
        "closest_mi": d0["closest_mesh_indices"],
        "closest_md": d0["closest_mesh_distances"],
    }
    src_v_to_g: dict[int, int] = {}
    src_g_to_pos: dict[int, np.ndarray] = {}
    for pf in files:
        d = np.load(pf)
        src_g = np.asarray(d["source_gaussian_indices"]).reshape(-1)  # gauss idx
        src_pos = np.asarray(d["source_positions"])
        # Parse new mesh-vertex range from filename (sources_batch_<b>_<start>_<end>.npz)
        parts = pf.stem.split("_")
        try:
            fn_start, fn_end = int(parts[-2]), int(parts[-1])
            new_src_vs = list(range(fn_start, fn_end))
        except (ValueError, IndexError):
            # Fallback to content if filename can't be parsed
            new_src_vs = np.asarray(d["source_indices"]).reshape(-1).tolist()
        for v, g, p in zip(new_src_vs, src_g.tolist(), src_pos):
            src_v_to_g[int(v)] = int(g)
            src_g_to_pos[int(g)] = p
    log.info("partials: %d files  unique sources=%d (by mesh-vert)",
             len(files), len(src_v_to_g))
    meta["src_v_to_g"] = src_v_to_g
    meta["src_g_to_pos"] = src_g_to_pos
    return meta


def _load_partial_dists(partial_dir: Path) -> dict[int, np.ndarray]:
    """Load per-source Gaussian distances from gt_partial files (fallback for missing cache)."""
    result: dict[int, np.ndarray] = {}
    for pf in sorted(partial_dir.glob("sources_batch_*.npz")):
        d = np.load(pf)
        parts = pf.stem.split("_")
        try:
            fn_start, fn_end = int(parts[-2]), int(parts[-1])
        except (ValueError, IndexError):
            continue
        geo_arr = np.asarray(d["geodesic_distances"])  # (n_in_batch, G)
        for offset, sv in enumerate(range(fn_start, fn_end)):
            result[sv] = geo_arr[offset]
    return result


def assemble_geodesic(
    base: Path,
    gvi: np.ndarray,
    meta: dict,
    cache_dir: Path,
    repair_dir: Path,
    partial_dir: Path,
    log: logging.Logger,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Returns geo (S,G), src_idx (S,), src_pos (S,3), src_g (S,), was_repaired (S,G), summary.

    For sources with a cache file: load raw dmesh, apply repair overlay, project to Gaussians.
    For sources without a cache file (not individually cached): fall back to the Gaussian
    distances stored in gt_partial directly (these sources had no inf values).
    """
    cache_src_vs = set(enumerate_sources(cache_dir))
    # All known sources come from the partial metadata (filename-derived)
    all_src_vs = sorted(meta["src_v_to_g"].keys())
    # Pre-load gt_partial dists for fallback (only loaded if any source has no cache)
    partial_dists: dict[int, np.ndarray] = {}
    no_cache_src_vs = [v for v in all_src_vs if v not in cache_src_vs]
    if no_cache_src_vs:
        log.info("%d sources have no cache file — loading gt_partial distances as fallback",
                 len(no_cache_src_vs))
        partial_dists = _load_partial_dists(partial_dir)

    src_vs = all_src_vs
    S = len(src_vs)
    G = len(meta["gauss_pos"])
    log.info("assembling S=%d sources, G=%d gaussians", S, G)

    geo = np.empty((S, G), dtype=np.float64)
    was_repaired = np.zeros((S, G), dtype=bool)
    src_g = np.empty(S, dtype=np.int64)
    src_idx = np.empty(S, dtype=np.int64)
    src_pos = np.empty((S, 3), dtype=np.float64)

    n_inf_remaining = 0
    n_cells_overlaid = 0
    n_missing_repair = 0
    n_partial_fallback = 0

    for i, sv in enumerate(src_vs):
        cache_f = cache_dir / f"mesh_batch_{sv}_{sv}.npz"
        repair_f = repair_dir / f"repair_{sv}.npz"

        if cache_f.exists():
            # Full pipeline: load raw dmesh, apply repair overlay, project to Gaussians
            c = np.load(cache_f)
            dmesh = c["distances"][0].astype(np.float64)

            if repair_f.exists():
                r = np.load(repair_f, allow_pickle=True)
                vi = np.asarray(r["repaired_vert_indices"], dtype=np.int64)
                vd = np.asarray(r["repaired_distances"], dtype=np.float64)
                dmesh[vi] = vd
                n_cells_overlaid += vi.shape[0]
            else:
                n_missing_repair += 1
                log.warning("no repair file for src_v=%d", sv)

            dgauss = dmesh[gvi]
            if repair_f.exists():
                repaired_vert_set = np.zeros(len(dmesh), dtype=bool)
                repaired_vert_set[vi] = True
                was_repaired[i] = repaired_vert_set[gvi]
        else:
            # Fallback: source was not individually cached (no inf vertices)
            if sv not in partial_dists:
                log.error("src_v=%d has no cache and no gt_partial entry — filling inf", sv)
                dgauss = np.full(G, np.inf)
            else:
                dgauss = partial_dists[sv]
            n_partial_fallback += 1

        n_inf_remaining += int(np.isinf(dgauss).sum())
        geo[i] = dgauss
        gi = meta["src_v_to_g"][int(sv)]
        src_g[i] = gi
        src_idx[i] = sv
        src_pos[i] = meta["src_g_to_pos"][gi]

    log.info(
        "assembly done. cells_overlaid=%d  missing_repair=%d  partial_fallback=%d  remaining_inf_cells=%d",
        n_cells_overlaid, n_missing_repair, n_partial_fallback, n_inf_remaining,
    )
    summary = {
        "n_sources": S,
        "n_gaussians": G,
        "n_cells_overlaid": n_cells_overlaid,
        "n_missing_repair_files": n_missing_repair,
        "n_partial_fallback": n_partial_fallback,
        "n_inf_cells_remaining": n_inf_remaining,
        "repair_method": REPAIR_METHOD_TAG,
    }
    return geo, src_idx, src_pos, src_g, was_repaired, summary


def symmetrize(geo: np.ndarray, src_g: np.ndarray, log: logging.Logger) -> dict:
    d_ss = geo[:, src_g]
    diff = np.abs(d_ss - d_ss.T)
    finite = np.isfinite(diff)
    max_asym = float(diff[finite].max()) if finite.any() else float("inf")
    n_big = int(((diff > 1e-3) & finite).sum() // 2) if finite.any() else 0
    sym = np.minimum(d_ss, d_ss.T)
    for i_col, gj in enumerate(src_g):
        geo[:, gj] = sym[:, i_col]
    log.info("symmetrize: max_asym_before=%.4g  n_asym_pairs_gt_1e-3=%d", max_asym, n_big)
    return {"max_asym_before": max_asym, "n_asym_pairs_gt_1e-3_before": n_big}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--require-num-sources", type=int, default=32,
                    help="Abort if assembled source count != this. 0 to skip.")
    ap.add_argument("--log-level", default="INFO")
    args = ap.parse_args()

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    log = logging.getLogger("fmm_integrate_v2")

    base: Path = args.base
    cache_dir = base / "geodesic_distance_mmp_debug" / "mesh_batch_cache"
    partial_dir = base / "geodesic_distance_mmp_debug" / "gt_partial"
    repair_dir = base / "geodesic_distance_mmp_debug" / "repair_partial"
    out_dir = base / "geodesic_distance"
    out_path = out_dir / "gt_geodesic.npz"

    log.info("base=%s", base)
    for d in (cache_dir, partial_dir, repair_dir):
        if not d.exists():
            log.error("missing dir: %s", d)
            return 2

    # Backup existing output
    if out_path.exists():
        ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        bak = out_path.with_suffix(f".npz.pre_repair_{ts}.bak")
        log.info("backup: %s -> %s", out_path, bak)
        shutil.copy2(out_path, bak)

    t0 = time.time()
    log.info("[1/3] loading mesh + partial metadata")
    gvi = load_mesh_gvi(base, log)
    meta = load_partial_meta(partial_dir, log)

    log.info("[2/3] assembling geodesic with repair overlay")
    geo, src_idx, src_pos, src_g, was_rep, summary = assemble_geodesic(
        base, gvi, meta, cache_dir, repair_dir, partial_dir, log,
    )
    if args.require_num_sources and geo.shape[0] != args.require_num_sources:
        log.error("source count mismatch: got %d, require %d — abort",
                  geo.shape[0], args.require_num_sources)
        return 3

    log.info("[3/3] symmetrizing")
    sym_stats = symmetrize(geo, src_g, log)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        gaussian_positions=meta["gauss_pos"],
        source_indices=src_idx,
        source_positions=src_pos,
        geodesic_distances=geo,
        closest_mesh_indices=meta["closest_mi"],
        closest_mesh_distances=meta["closest_md"],
        source_gaussian_indices=src_g,
        symmetrization_applied=np.array(True),
        was_repaired_mask=was_rep,
        repair_method=np.array(REPAIR_METHOD_TAG, dtype="U"),
        repair_summary=np.array(json.dumps(summary), dtype="U"),
        symmetrization_summary=np.array(json.dumps(sym_stats), dtype="U"),
    )
    mb = out_path.stat().st_size / 1024 / 1024
    log.info("DONE in %.1fs  wrote %s  (%.1f MB)", time.time() - t0, out_path, mb)
    log.info("summary: %s", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())

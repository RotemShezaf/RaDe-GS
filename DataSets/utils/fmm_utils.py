"""Global first-order FMM solutions for the correction formulation u = u_FMM + h * u_C.

plan_haber_h_embedding_correction_2026-12-01 (Eldad Haber's Question 2). The solver is
the repo FMM (`distance/external/fmm`, Kimmel-Sethian with obtuse-angle splitting) — the
same one used for the classical FMM baseline in the reports.

`compute_fmm_rows` solves from given source vertices; `load_or_compute_fmm_dvert` adds a
per-level cache `fmm_dvert.npz` next to `gt_geodesic.npz` (one row per stored source,
float64), used by patch generation.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Sequence

import numpy as np

FMM_CACHE_NAME = "fmm_dvert.npz"


def compute_fmm_rows(positions: np.ndarray, faces: np.ndarray,
                     source_vertices: Sequence[int]) -> np.ndarray:
    """(len(source_vertices), V) float64 FMM distances, one single-source solve per row."""
    import distance.external.fmm.fmmdist as fmm
    v = np.ascontiguousarray(positions, dtype=np.float64)
    f = np.ascontiguousarray(faces).astype("int32")
    out = np.empty((len(source_vertices), v.shape[0]), dtype=np.float64)
    for i, s in enumerate(source_vertices):
        out[i] = np.asarray(
            fmm.geodesic_distance(v, f, np.array([int(s)], dtype=np.int32)), dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError("FMM returned non-finite distances "
                         f"({int((~np.isfinite(out)).sum())} values)")
    return out


def load_or_compute_fmm_dvert(level_dir, positions: np.ndarray, faces: np.ndarray,
                              source_vertices: np.ndarray, verbose: bool = True) -> np.ndarray:
    """FMM matrix (S, V) for the S stored sources of a mesh level, cached on disk.

    The cache is trusted only if its source list and vertex count match; otherwise it is
    recomputed. The write is atomic (tmp file + rename).
    """
    level_dir = Path(level_dir)
    src = np.asarray(source_vertices, dtype=np.int64)
    V = int(np.asarray(positions).shape[0])
    cache = level_dir / FMM_CACHE_NAME
    if cache.exists():
        z = np.load(cache)
        if (z["dvert_fmm"].shape == (len(src), V)
                and np.array_equal(z["source_vertex_indices"], src)):
            return z["dvert_fmm"].astype(np.float64)
        if verbose:
            print(f"  [fmm] stale cache {cache} (shape/sources differ) -> recomputing")
    if verbose:
        print(f"  [fmm] computing global FMM for {len(src)} sources x {V:,} vertices ...")
    D = compute_fmm_rows(positions, faces, src)
    import socket
    tmp = level_dir / f".{FMM_CACHE_NAME}.{socket.gethostname()}.{os.getpid()}.tmp.npz"
    np.savez(tmp, dvert_fmm=D, source_vertex_indices=src)
    os.replace(tmp, cache)
    return D

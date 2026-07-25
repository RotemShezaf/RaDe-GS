"""Geodesic ground-truth for the multi-level mesh hierarchy.

Strategy (enabled by the nesting invariant from ``mesh_levels_lib``):

* Pick ``n_sources`` source vertices by **farthest-point sampling on the
  lowest-resolution level** (the coarsest mesh). Because every coarse vertex is
  a strict subset vertex of level 0, each source is an exact vertex of *every*
  level.
* Compute exact geodesic distances from those sources to **all level-0
  vertices** once (VTP by default).
* **Transfer to every level by index subsetting**: ``dvert_Lk = D0[:, to_level0_Lk]``
  — no barycentric interpolation, no transfer error.

The expensive VTP call is isolated in :func:`compute_geodesic`; all the
sampling / transfer / index-translation logic is pure and unit-tested without
running VTP.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from GenerateData.tosca_mesh.mesh_validation import load_saved_levels


# ---------------------------------------------------------------------------
#  Source sampling
# ---------------------------------------------------------------------------

def farthest_point_sample(points: np.ndarray, n: int, seed: int = 0,
                          init_points: np.ndarray = None) -> np.ndarray:
    """Deterministic Euclidean farthest-point sampling. Returns ``(n,)`` indices.

    When ``init_points`` is given (e.g. already-selected/"done" source positions),
    sampling is seeded from them — each new point maximizes distance to
    ``init_points`` ∪ already-picked — so a resumed batch spreads across
    done ∪ remaining instead of clustering. (Matches the Gaussian pipeline's
    FPS-with-protected-done-seeding behavior.)
    """
    pts = np.asarray(points, np.float64)
    N = len(pts)
    n = int(min(n, N))
    if n <= 0:
        return np.empty(0, dtype=np.int64)
    if init_points is not None and len(init_points) > 0:
        ip = np.asarray(init_points, np.float64)
        d2 = ((pts[:, None, :] - ip[None, :, :]) ** 2).sum(-1).min(axis=1)
        sel = []
    else:
        rng = np.random.default_rng(seed)
        start = int(rng.integers(N))
        sel = [start]
        d2 = np.sum((pts - pts[start]) ** 2, axis=1)
    while len(sel) < n:
        nxt = int(np.argmax(d2))
        sel.append(nxt)
        d2 = np.minimum(d2, np.sum((pts - pts[nxt]) ** 2, axis=1))
    return np.asarray(sel, dtype=np.int64)


def select_sources(levels: List[Dict], n_sources: int, seed: int = 0
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """FPS on the lowest-res level. Returns ``(local_idx, level0_idx)``."""
    low = levels[-1]
    loc = farthest_point_sample(low["V"], n_sources, seed)
    src0 = np.asarray(low["to_level0"], np.int64)[loc]
    return loc, src0


# ---------------------------------------------------------------------------
#  Geodesic computation (the heavy step)  +  transfer
# ---------------------------------------------------------------------------

def compute_geodesic(V0: np.ndarray, F0: np.ndarray, source_level0_indices: np.ndarray,
                     method: str = "vtp", verbose: bool = True) -> np.ndarray:
    """Distance from each source to every level-0 vertex. Shape ``(n_sources, V0)``.

    ``method`` ∈ {``vtp`` (exact, default), ``fmm`` (approx), ``gdist`` (exact)}.
    Imports the compiled geodesic backends lazily.
    """
    from distance.dist import (
        exact_geodesic_via_vtp_vertex_distance,
        geodesic_via_fmm_vertex_distance,
        exact_geodesic_via_gdist_vertex_distance,
    )
    fns = {
        "vtp": exact_geodesic_via_vtp_vertex_distance,
        "fmm": geodesic_via_fmm_vertex_distance,
        "gdist": exact_geodesic_via_gdist_vertex_distance,
    }
    if method not in fns:
        raise ValueError(f"Unknown geodesic method {method!r}; choose {list(fns)}")
    src = np.asarray(source_level0_indices, np.int64)
    if verbose:
        print(f"[geodesic] {method} on V0={len(V0):,} F0={len(F0):,} "
              f"from {len(src)} sources (sources_are_disjoint=True)")
    D = fns[method](np.asarray(V0, np.float64), np.asarray(F0, np.int64), src, True)
    return np.asarray(D, np.float64)


def local_source_indices(to_level0: np.ndarray, source_level0_indices: np.ndarray,
                         n_level0: int) -> np.ndarray:
    """Map level-0 source indices to a level's local indexing (requires nesting)."""
    inv = -np.ones(int(n_level0), np.int64)
    to_level0 = np.asarray(to_level0, np.int64)
    inv[to_level0] = np.arange(len(to_level0))
    loc = inv[np.asarray(source_level0_indices, np.int64)]
    if (loc < 0).any():
        raise ValueError("A source is not present in this level — nesting broken.")
    return loc


def build_level_geodesic(levels: List[Dict], D0: np.ndarray,
                         source_level0_indices: np.ndarray,
                         source_positions: np.ndarray) -> List[Dict]:
    """Restrict level-0 distances to every level by index subsetting."""
    n0 = len(levels[0]["V"])
    src0 = np.asarray(source_level0_indices, np.int64)
    records: List[Dict] = []
    for lv in levels:
        to0 = np.asarray(lv["to_level0"], np.int64)
        records.append({
            "level": lv["level"],
            "dvert": D0[:, to0].astype(np.float32),
            "source_vertex_indices": local_source_indices(to0, src0, n0),
            "source_positions": np.asarray(source_positions, np.float64),
            "source_level0_indices": src0,
        })
    return records


# ---------------------------------------------------------------------------
#  Light validation + saving
# ---------------------------------------------------------------------------

def quick_validate_record(record: Dict, V: np.ndarray, atol: float = 1e-5) -> Dict:
    """Cheap sanity checks for one level's geodesic record."""
    dvert = record["dvert"]
    src_loc = record["source_vertex_indices"]
    out = {"level": record["level"], "n_sources": int(dvert.shape[0]),
           "n_verts": int(dvert.shape[1])}
    finite = np.isfinite(dvert)
    out["frac_inf"] = float((~finite).mean())
    out["min"] = float(np.nanmin(np.where(finite, dvert, np.nan)))
    out["max"] = float(np.nanmax(np.where(finite, dvert, np.nan)))
    out["nonneg_ok"] = bool(np.all(dvert[finite] >= -atol))
    # source self-distance ≈ 0
    self_d = dvert[np.arange(len(src_loc)), src_loc]
    out["self_dist_max"] = float(np.max(np.abs(self_d)))
    out["self_zero_ok"] = bool(out["self_dist_max"] <= 1e-4)
    # Euclidean lower bound: geodesic >= straight-line distance
    V = np.asarray(V, np.float64)
    eucl = np.linalg.norm(V[None, :, :] - V[src_loc][:, None, :], axis=2) \
        if len(V) <= 4000 else None
    if eucl is not None:
        slack = dvert - eucl
        out["euclid_lb_ok"] = bool(np.all(slack[finite] >= -1e-3))
        out["euclid_min_slack"] = float(np.min(slack[finite]))
    out["ok"] = bool(out["nonneg_ok"] and out["self_zero_ok"]
                     and out.get("euclid_lb_ok", True))
    return out


def save_geodesic(level_dir, record: Dict) -> Path:
    level_dir = Path(level_dir)
    out = level_dir / "gt_geodesic.npz"
    payload = dict(
        dvert=np.asarray(record["dvert"], np.float32),
        source_vertex_indices=np.asarray(record["source_vertex_indices"], np.int64),
        source_positions=np.asarray(record["source_positions"], np.float64),
        source_level0_indices=np.asarray(record["source_level0_indices"], np.int64),
    )
    if record.get("all_source_level0_indices") is not None:
        # The full FPS pool (num_sources) — lets a later run resume the rest.
        payload["all_source_level0_indices"] = np.asarray(
            record["all_source_level0_indices"], np.int64)
    np.savez_compressed(out, **payload)
    return out


def _load_level_geo(level_dir) -> Dict:
    """Load an existing per-level gt_geodesic.npz (or None)."""
    p = Path(level_dir) / "gt_geodesic.npz"
    if not p.exists():
        return None
    z = np.load(p)
    out = {"dvert": z["dvert"], "source_level0_indices": z["source_level0_indices"]}
    if "source_vertex_indices" in z.files:
        out["source_vertex_indices"] = z["source_vertex_indices"]
    return out


def barycentric_transfer(D0: np.ndarray, face_vertices: np.ndarray,
                         bary_weights: np.ndarray) -> np.ndarray:
    """Transfer per-source L0 distances ``D0 (S, V0)`` to a level's vertices via
    barycentric interpolation over each vertex's closest L0 triangle.
    ``face_vertices (Vk,3)`` = L0 vertex indices, ``bary_weights (Vk,3)``.
    Returns ``(S, Vk)``."""
    fv = np.asarray(face_vertices, np.int64)
    bw = np.asarray(bary_weights, np.float64)
    return (bw[:, 0][None, :] * D0[:, fv[:, 0]]
            + bw[:, 1][None, :] * D0[:, fv[:, 1]]
            + bw[:, 2][None, :] * D0[:, fv[:, 2]])


def level_bary_map(V_level: np.ndarray, V0: np.ndarray, F0: np.ndarray,
                   cache_path=None, verbose: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Closest-L0-triangle barycentric coords for each level vertex (cached)."""
    if cache_path is not None and Path(cache_path).exists():
        z = np.load(cache_path)
        return z["face_vertices"], z["bary_weights"]
    # CGAL AABB-tree closest-face projection (exact; the project-standard
    # barycentric projection — see GenerateData/CLAUDE.md).
    from GenerateData.utils.compute_gaussian_geodesic_distances_helper import (
        find_closest_mesh_faces_barycentric_cgal,
    )
    fv, bw = find_closest_mesh_faces_barycentric_cgal(
        np.asarray(V_level, np.float64), np.asarray(V0, np.float64),
        np.asarray(F0, np.int64))
    fv = np.asarray(fv, np.int64)
    bw = np.asarray(bw, np.float64)
    if cache_path is not None:
        np.savez_compressed(cache_path, face_vertices=fv, bary_weights=bw)
    return fv, bw


def compute_and_save(shape_dir, *, num_sources: int = 64, current_sources: int = 32,
                     method: str = "vtp", seed: int = 0, save_level0: bool = False,
                     validate: bool = True, strict_pinned: bool = True,
                     verbose: bool = True) -> Dict:
    """Resumable geodesic GT (quadric/barycentric model).

    The ``num_sources`` (64) source vertices are the FPS pool PINNED exact in
    every level (from ``sources.npz``). Each call computes ``current_sources``
    new sources (FPS-subselected from the not-yet-done pool), runs exact VTP on
    L0, and transfers to each level by BARYCENTRIC interpolation of the vertex's
    closest L0 triangle — except the pinned source vertices, whose geodesic is
    set EXACT. Merges with previously-computed sources; re-run to resume.
    """
    shape_dir = Path(shape_dir)
    levels = load_saved_levels(shape_dir)
    V0, F0 = levels[0]["V"], levels[0]["F"]
    manifest = json.loads((shape_dir / "manifest.json").read_text())
    level_to_dir = {rec["level"]: rec["dir"] for rec in manifest["levels"]}

    sz = np.load(shape_dir / "sources.npz")
    pool_l0 = sz["source_l0_indices"].astype(np.int64)   # (P,) L0 vertex indices
    pool_pos = sz["source_positions"].astype(np.float64)  # (P,3)
    pool_of = {int(s): p for p, s in enumerate(pool_l0)}

    finest = next(lv for lv in levels if lv["level"] != 0)
    existing = _load_level_geo(shape_dir / level_to_dir[finest["level"]])
    done_l0 = (existing["source_level0_indices"].astype(np.int64)
               if existing is not None else np.empty(0, np.int64))
    done_set = set(int(x) for x in done_l0)
    rem_mask = np.array([int(s) not in done_set for s in pool_l0], dtype=bool)
    rem_l0, rem_pos = pool_l0[rem_mask], pool_pos[rem_mask]
    if verbose:
        print(f"[geodesic] {shape_dir.name}: pool={len(pool_l0)} done={len(done_l0)} "
              f"remaining={len(rem_l0)}")
    if len(rem_l0) == 0:
        print(f"[geodesic] {shape_dir.name}: all {len(pool_l0)} sources already computed.")
        return {"shape": shape_dir.name, "computed_total": int(len(done_l0)),
                "pool": int(len(pool_l0)), "ok": True}

    if current_sources is None or current_sources >= len(rem_l0):
        cur_l0 = rem_l0
    else:
        # FPS-subselect current_sources from the REMAINING pinned pool only — so
        # the chosen sources are ALWAYS a subset of the pinned pool (sources.npz),
        # deterministic for a fixed seed, and disjoint from already-done sources.
        idx = farthest_point_sample(rem_pos, current_sources, seed=seed,
                                    init_points=(V0[done_l0] if len(done_l0) else None))
        cur_l0 = rem_l0[idx]
    cur_pool = np.array([pool_of[int(s)] for s in cur_l0], np.int64)  # pool positions

    # --- PINNED-SOURCE GUARANTEE (strict_pinned) ---------------------------------
    # Every chosen "current" source must be an EXACT pinned pool source: (1) its L0
    # index is in the pool (sources.npz source_l0_indices), and (2) its L0 vertex
    # position equals the pinned source position. Abort the shape if violated so a
    # wrong run never saves GT. Per-level position is re-checked in the loop below.
    if strict_pinned:
        pool_set = set(int(s) for s in pool_l0)
        not_pinned = [int(s) for s in cur_l0 if int(s) not in pool_set]
        if not_pinned:
            raise RuntimeError(f"{shape_dir.name}: {len(not_pinned)} chosen source(s) "
                               f"NOT in pinned pool (sources.npz): {not_pinned[:8]}")
        e0 = float(np.abs(V0[cur_l0] - pool_pos[cur_pool]).max())
        if e0 > 1e-6:
            raise RuntimeError(f"{shape_dir.name}: chosen L0 source position != pinned "
                               f"position (max err {e0:.2e} > 1e-6)")
        if verbose:
            print(f"[geodesic] {shape_dir.name}: pinned-source check OK "
                  f"({len(cur_l0)} chosen ⊆ {len(pool_l0)} pinned, L0 pos err {e0:.1e})")
    if verbose:
        print(f"[geodesic] {shape_dir.name}: computing {len(cur_l0)} new sources "
              f"({method}) on L0 V={len(V0):,}")

    D0_cur = compute_geodesic(V0, F0, cur_l0, method=method, verbose=verbose)  # (cur, V0)

    val = []
    for lv in levels:
        if lv["level"] == 0 and not save_level0:
            continue
        ld = shape_dir / level_to_dir[lv["level"]]
        sl = np.asarray(lv["source_local"], np.int64)   # (P,) local vertex of each pinned source
        if lv["level"] == 0:
            # L0 is the VTP mesh itself → geodesic AT its vertices is EXACT (no transfer)
            new_dvert = D0_cur.astype(np.float32)
            src_local_cur = cur_l0.astype(np.int64)
        else:
            # BARYCENTRIC transfer: levels are resampled (not an L0 subset; ω>0 moves
            # non-source verts), so interpolate D0 over each vertex's closest L0
            # triangle (near-exact). The pinned source vertices are EXACT, so override.
            fv, bw = level_bary_map(lv["V"], V0, F0, ld / "bary_map.npz", verbose=verbose)
            new_dvert = barycentric_transfer(D0_cur, fv, bw)
            if len(sl) == len(pool_l0):                  # exact override at pinned sources
                new_dvert[:, sl] = D0_cur[:, pool_l0]
            new_dvert = new_dvert.astype(np.float32)
            src_local_cur = sl[cur_pool] if len(sl) == len(pool_l0) else np.zeros(len(cur_l0), np.int64)

        # Per-level pinned-source guarantee: the chosen sources' recorded local
        # vertex (from source_map.npz) must sit EXACTLY on the pinned position.
        if strict_pinned:
            if lv["level"] != 0 and len(sl) != len(pool_l0):
                raise RuntimeError(f"{shape_dir.name} L{lv['level']}: source_map has "
                                   f"{len(sl)} sources != pinned pool {len(pool_l0)}")
            el = float(np.abs(lv["V"][src_local_cur] - pool_pos[cur_pool]).max())
            if el > 1e-6:
                raise RuntimeError(f"{shape_dir.name} L{lv['level']}: chosen source "
                                   f"vertex (source_map) != pinned position "
                                   f"(max err {el:.2e} > 1e-6)")

        prev = _load_level_geo(ld)
        if prev is not None:
            all_dvert = np.vstack([prev["dvert"], new_dvert])
            all_l0 = np.concatenate([prev["source_level0_indices"].astype(np.int64), cur_l0])
            all_svi = np.concatenate([prev["source_vertex_indices"].astype(np.int64), src_local_cur])
        else:
            all_dvert, all_l0, all_svi = new_dvert, cur_l0, src_local_cur
        rec = {"level": lv["level"], "dvert": all_dvert,
               "source_vertex_indices": all_svi,
               "source_positions": pool_pos[[pool_of[int(s)] for s in all_l0]],
               "source_level0_indices": all_l0,
               "all_source_level0_indices": pool_l0}
        save_geodesic(ld, rec)
        if validate:
            vr = quick_validate_record(rec, lv["V"])
            val.append(vr)
            if verbose:
                print(f"[geodesic] {shape_dir.name} L{vr['level']}: srcs={all_dvert.shape[0]} "
                      f"verts={vr['n_verts']:,} self0={vr['self_zero_ok']} "
                      f"inf={vr['frac_inf']*100:.2f}% ok={vr['ok']}")

    n_total = len(done_l0) + len(cur_l0)
    summary = {"shape": shape_dir.name, "method": method, "pool": int(len(pool_l0)),
               "transfer": "barycentric", "computed_now": int(len(cur_l0)),
               "computed_total": int(n_total), "levels": val,
               "ok": bool(all(v["ok"] for v in val)) if val else True}
    (shape_dir / "geodesic_validation.json").write_text(json.dumps(summary, indent=2))
    if verbose:
        print(f"[geodesic] {shape_dir.name}: computed {len(cur_l0)} now, "
              f"{n_total}/{len(pool_l0)} total.")
    return summary

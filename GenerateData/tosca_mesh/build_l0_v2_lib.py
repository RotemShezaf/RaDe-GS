"""build_l0_v2_lib — cascade_ladder_rf_v2 mesh-vertex builder
(plan_cascade_ladder_rf_v2_2026-07-08).

Differences vs the cascade_ladder_rf builder (decimate_l0_lib.rebuild_shape):

  1. **Isotropic-remesh L0 after butterfly** (`remesh_l0_isotropic`) to remove L0
     slivers before decimation. Densify budget scales with size (≤2M +15–20 %,
     >2M +5–7 %). Pre-remesh L0 saved as `mesh.orig.ply`.
  2. **No source locking** during subset-QEM decimation (cleaner meshes).
  3. **FPS the 64 sources on the COARSEST saved level** AFTER decimation — because
     each level is an exact subset of the finer one, those vertices are automatically
     present in every level and in L0 (no pinning needed).
  4. **Full halving ladder** — every level ≈ ½ the previous, saved from L0 down to
     3400. Core USED levels = `{217600..3400}` (`level_1..7`); the finer extras
     (>217600, exact ×2 multiples of 217600, < |L0|) are saved as `level_ex*`,
     tagged `used:false`, and omitted from the training selectors.
  5. **Geodesic computed AFTER decimation** — a fresh staged VTP (16 then the rest of
     64) from the coarsest-level FPS sources; a **preliminary D0** (barycentric
     transfer of the existing L0 D0 onto the remeshed L0, free) drives the
     shortcut-cleanup during the decimation pass.

Reuses the low-level primitives from `mesh_levels_lib`, `mesh_geodesic_lib` and the
cleanup from `decimate_l0_lib`. Writes per level: mesh.ply, normals.npz, source_map.npz,
gt_geodesic.npz, bary_map.npz + manifest_decl0_v2.json.
"""
from __future__ import annotations
import json, shutil, time
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

from GenerateData.tosca_mesh.mesh_levels_lib import (
    load_mesh, save_mesh, decimate_subset_qem, remesh_l0_isotropic,
)
from GenerateData.tosca_mesh.mesh_geodesic_lib import (
    farthest_point_sample, compute_geodesic, barycentric_transfer, level_bary_map,
    save_geodesic, quick_validate_record,
)
from GenerateData.tosca_mesh.project_levels_onto_L0 import (
    geometric_vertex_normals, topology_report, L0Projector,
)
from GenerateData.tosca_mesh.decimate_l0_lib import (
    detect_bad_vertices, delete_and_fill_with_L0, boundary_vertex_mask,
    new_boundary_fraction, undirected_edges, shortcut_edge_ratio, min_angles_deg,
    _find_l0_dir,
)

CORE_TARGETS: Tuple[int, ...] = (217_600, 108_800, 54_400, 27_200, 13_600, 6_800, 3_400)
L1_ANCHOR = 217_600


def load_augmentation_l0(shape: str, processed_root: str = "TrainData/TOSCA/processed",
                         *, target: int = 2_000_000, omega: float = 0.4,
                         verbose: bool = True) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """Build the L0 for an AUGMENTATION shape: load its low-res PLY, keep the largest
    component, butterfly-subdivide (no pinning) to ~``target`` verts. Returns
    ``(V0, F0, stats)``. Quality (comp/manifold/self-intersect) is screened upstream by
    select_augmentation; we still keep the top component defensively."""
    import glob, trimesh
    from GenerateData.tosca_mesh.mesh_levels_lib import (
        butterfly_to_target, keep_top_k_components,
    )
    plys = sorted(glob.glob(f"{processed_root}/{shape}/mesh_low_res_*.ply"))
    if not plys:
        raise FileNotFoundError(f"no mesh_low_res_*.ply for {shape} under {processed_root}")
    m = trimesh.load(plys[0], process=False)
    V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
    V, F, _ = keep_top_k_components(V, F, 1)
    # drop debris-induced degenerate / duplicate faces (matches the relaxed good-low-res gate)
    cm = trimesh.Trimesh(V, F, process=False)
    cm.update_faces(cm.nondegenerate_faces()); cm.update_faces(cm.unique_faces())
    V = np.asarray(cm.vertices, np.float64); F = np.asarray(cm.faces, np.int64)
    V, F, _ = keep_top_k_components(V, F, 1)
    V0, F0, st = butterfly_to_target(V, F, target=target, omega=omega, verbose=verbose)
    st["low_res_ply"] = plys[0]
    return V0, F0, st


# --------------------------------------------------------------------------- #
#  Target ladder: full ×2 halving, core exact + finer extras                   #
# --------------------------------------------------------------------------- #
def build_halving_targets(l0_n: int, core=CORE_TARGETS, l1=L1_ANCHOR) -> List[Dict]:
    """Finest→coarsest list of level targets, each ≈ ½ the previous.

    Extras (finer than the core) are exact ×2 multiples of ``l1`` (217600) that are
    strictly below ``l0_n`` — so the core levels stay EXACTLY ``core`` and every
    consecutive ratio is ~2. Returns dicts ``{count, used}`` (used=False for extras)."""
    extras = []
    m = 1
    while l1 * (2 ** m) < l0_n:
        extras.append(l1 * (2 ** m)); m += 1
    extras = sorted(extras, reverse=True)          # finest extra first
    out = [{"count": int(c), "used": False} for c in extras]
    out += [{"count": int(c), "used": True} for c in core]
    return out


# --------------------------------------------------------------------------- #
#  One decimation step (no source lock) + optional shortcut cleanup            #
# --------------------------------------------------------------------------- #
def _decimate_step(src_V, src_F, src_to0, target, V0, F0, D0_prelim, l0_boundary_mask,
                   *, cleanup: bool, ratio_floor: float, ratio_mult: float,
                   guard_ratio: float, edge_flip: bool, verbose: bool) -> Dict:
    """Decimate ``src`` -> ``target`` verts (exact L0 subset), NO locked sources, then
    optional D0-driven shortcut cleanup (delete welded verts + guarded L0 fill).
    ``D0_prelim`` is the (S,|V0|) preliminary geodesic used ONLY for shortcut detection."""
    from scipy.spatial import cKDTree
    if target >= len(src_V):
        Vd, Fd, to0 = src_V.copy(), src_F.copy(), np.asarray(src_to0, np.int64).copy()
    else:
        Vd, Fd, to0_src = decimate_subset_qem(
            src_V, src_F, target, np.empty(0, np.int64), edge_flip=edge_flip,
            verbose=verbose)
        to0 = np.asarray(src_to0, np.int64)[to0_src]      # compose parent->L0

    fill_report = {"deleted": 0, "holes_filled": 0, "holes_unfilled_neck": 0, "verts_added": 0}
    if cleanup and D0_prelim is not None:
        for _it in range(8):
            bad_idx, _ = detect_bad_vertices(Vd, Fd, to0, D0_prelim, np.zeros(len(Vd), bool),
                                             ratio_mult=ratio_mult, ratio_floor=ratio_floor)
            if len(bad_idx) == 0:
                break
            Vd, Fd, to0, fr = delete_and_fill_with_L0(
                Vd, Fd, to0, V0, F0, D0_prelim, np.zeros(len(Vd), bool), bad_idx,
                guard_ratio=guard_ratio, verbose=verbose)
            for k in fill_report:
                fill_report[k] += fr[k]
        if fill_report["deleted"] > 0:
            import trimesh as _tm
            _m = _tm.Trimesh(Vd, Fd, process=False)
            _m.update_faces(_m.unique_faces()); _m.update_faces(_m.nondegenerate_faces())
            _tm.repair.fix_winding(_m)
            Fd = np.asarray(_m.faces, np.int64)
    return {"V": Vd, "F": Fd, "to0": to0, "fill": fill_report}


# --------------------------------------------------------------------------- #
#  Build one shape end-to-end                                                  #
# --------------------------------------------------------------------------- #
def build_shape_v2(shape: str, in_root, out_root, *, remesh: bool = True,
                   densify_small: float = 0.175, densify_large: float = 0.06,
                   densify_cutoff: int = 2_000_000, remesh_iters: int = 3,
                   num_sources: int = 64, current_sources: int = 16, seed: int = 0,
                   method: str = "vtp", transfer: str = "bary", cleanup: bool = False,
                   ratio_floor: float = 20.0, ratio_mult: float = 8.0,
                   guard_ratio: float = 20.0, max_boundary_frac: float = 0.04,
                   edge_flip: bool = True, save_ladder: bool = True,
                   l0_V=None, l0_F=None, l0_D0=None, verbose: bool = True) -> Dict:
    """cascade_ladder_rf_v2 build. If ``l0_V/l0_F`` are given they are used as the
    (already-built) L0 (for augmentation/low_only shapes); otherwise the existing
    butterfly L0 under ``in_root/shape`` is loaded. ``l0_D0`` is the existing L0
    geodesic used to seed the preliminary cleanup D0 (None ⇒ skip shortcut cleanup)."""
    from scipy.spatial import cKDTree
    in_root, out_root = Path(in_root), Path(out_root)
    sin, sout = in_root / shape, out_root / shape
    sout.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    # ---- L0 (load existing butterfly, or take a provided pre-built L0) ----
    if l0_V is None:
        l0_dir = _find_l0_dir(sin)
        V0b, F0b = load_mesh(l0_dir / "mesh.ply")
        # only the cleanup path needs the existing L0 geodesic (preliminary D0). With
        # cleanup off (default) skip the ~1.8GB load — geodesic is recomputed fresh below.
        D0b = np.load(l0_dir / "gt_geodesic.npz")["dvert"].astype(np.float64) if cleanup else None
        src_pos_b = None
    else:
        V0b, F0b = np.asarray(l0_V, np.float64), np.asarray(l0_F, np.int64)
        D0b = None if l0_D0 is None else np.asarray(l0_D0, np.float64)
        src_pos_b = None
    if verbose:
        print(f"[v2] {shape}: butterfly L0 V={len(V0b):,}", flush=True)

    # ---- isotropic remesh L0 (no source pin) ----
    remesh_stats = None
    if remesh:
        dfrac = densify_small if len(V0b) <= densify_cutoff else densify_large
        V0, F0, remesh_stats = remesh_l0_isotropic(V0b, F0b, densify_frac=dfrac,
                                                    iters=remesh_iters, verbose=verbose)
    else:
        V0, F0 = V0b, F0b

    # preliminary cleanup D0: barycentric-transfer the existing butterfly D0 onto the
    # remeshed L0 (remesh keeps verts on-surface ⇒ near-exact). Only for shortcut detection.
    D0_prelim = None
    if cleanup and D0b is not None:
        fvp, bwp = level_bary_map(V0, V0b, F0b, cache_path=None, verbose=False)
        D0_prelim = barycentric_transfer(D0b, fvp, bwp).astype(np.float64)
        if verbose:
            print(f"[v2] {shape}: preliminary cleanup-D0 transferred ({D0_prelim.shape})", flush=True)

    l0_vtree = cKDTree(V0)
    l0_bmask = boundary_vertex_mask(F0, len(V0))
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))

    # ---- save the remeshed L0 as level_0; back up the butterfly L0 ----
    l0_out = sout / f"level_0_v{len(V0)}"
    for stale in sout.glob("level_0_v*"):
        if stale != l0_out and stale.is_dir():
            shutil.rmtree(stale, ignore_errors=True)
    l0_out.mkdir(parents=True, exist_ok=True)
    save_mesh(l0_out / "mesh.ply", V0, F0, normals=geometric_vertex_normals(V0, F0))
    if remesh:
        save_mesh(l0_out / "mesh.orig.ply", V0b, F0b)   # the pre-remesh butterfly L0

    # ---- full halving ladder (cascade, no lock) ----
    targets = build_halving_targets(len(V0))
    if verbose:
        print(f"[v2] {shape}: {len(targets)} levels "
              f"{[t['count'] for t in targets]} (used={[t['count'] for t in targets if t['used']]})",
              flush=True)
    cas_V, cas_F, cas_to0 = V0, F0, np.arange(len(V0), dtype=np.int64)
    level_meshes: List[Dict] = []
    for t in targets:
        st = _decimate_step(cas_V, cas_F, cas_to0, t["count"], V0, F0, D0_prelim, l0_bmask,
                            cleanup=cleanup, ratio_floor=ratio_floor, ratio_mult=ratio_mult,
                            guard_ratio=guard_ratio, edge_flip=edge_flip, verbose=verbose)
        cas_V, cas_F, cas_to0 = st["V"], st["F"], st["to0"]
        level_meshes.append({"count": t["count"], "used": t["used"], "V": st["V"],
                             "F": st["F"], "to0": st["to0"], "fill": st["fill"]})
        if verbose:
            print(f"[v2] {shape}: level tgt={t['count']} -> V={len(st['V']):,} "
                  f"used={t['used']} deleted={st['fill']['deleted']}", flush=True)

    # ---- FPS sources on the COARSEST level (subset ⇒ in every level + L0) ----
    coarse = level_meshes[-1]
    fps_local = farthest_point_sample(coarse["V"], num_sources, seed=seed)
    src_l0 = np.asarray(coarse["to0"], np.int64)[fps_local]      # L0 vertex indices
    src_pos = V0[src_l0]
    if verbose:
        print(f"[v2] {shape}: FPS {len(src_l0)} sources on coarsest (V={len(coarse['V'])})", flush=True)

    # ---- staged VTP on L0 from those sources (FPS order ⇒ first n are well-spread) ----
    n_first = min(current_sources, num_sources)
    D0 = np.empty((num_sources, len(V0)), np.float32)
    D0[:n_first] = compute_geodesic(V0, F0, src_l0[:n_first], method=method, verbose=verbose)
    if n_first < num_sources:
        D0[n_first:] = compute_geodesic(V0, F0, src_l0[n_first:], method=method, verbose=verbose)
    # persist L0 geodesic (save_level0)
    save_geodesic(l0_out, {"level": 0, "dvert": D0,
                           "source_vertex_indices": src_l0.astype(np.int64),
                           "source_positions": src_pos, "source_level0_indices": src_l0,
                           "all_source_level0_indices": src_l0})

    # ---- write levels + transfer geodesic ----
    # ONE CGAL tree for all barycentric transfers (was rebuilt per level -> ~10x slower).
    projector = L0Projector(V0, F0, verbose=False) if transfer == "bary" else None
    manifest_levels, all_stats = [], []
    core_idx = 0
    for lm in level_meshes:
        Vl, Fl, to0 = lm["V"], lm["F"], np.asarray(lm["to0"], np.int64)
        inv = -np.ones(len(V0), np.int64); inv[to0] = np.arange(len(to0))
        src_local = inv[src_l0]
        if (src_local < 0).any():
            raise RuntimeError(f"{shape}: {(src_local < 0).sum()} sources missing from a level "
                               f"(subset property violated!)")
        if transfer == "index":
            dvert = D0[:, to0].astype(np.float32)
            fv = to0[:, None].repeat(3, 1); bw = np.zeros((len(Vl), 3)); bw[:, 0] = 1.0
        else:                                            # barycentric (default)
            fv, bw, _ = projector.project_bary(Vl)        # reuse the single CGAL tree
            dvert = barycentric_transfer(D0.astype(np.float64), fv, bw)
            dvert[:, src_local] = D0[:, src_l0]          # exact override at sources
            dvert = dvert.astype(np.float32)

        if lm["used"]:
            core_idx += 1
            ld = sout / f"level_{core_idx}_v{len(Vl)}"
        else:
            ld = sout / f"level_ex{len([m for m in manifest_levels if not m['used']]) + 1}_v{len(Vl)}"
        for stale in sout.glob(f"{ld.name.split('_v')[0]}_v*"):
            if stale != ld:
                shutil.rmtree(stale, ignore_errors=True)
        ld.mkdir(parents=True, exist_ok=True)
        save_mesh(ld / "mesh.ply", Vl, Fl, normals=geometric_vertex_normals(Vl, Fl))
        np.savez_compressed(ld / "source_map.npz", source_local=src_local.astype(np.int64))
        np.savez_compressed(ld / "bary_map.npz", face_vertices=fv.astype(np.int64),
                            bary_weights=bw.astype(np.float64))
        rec = {"level": core_idx if lm["used"] else -1, "dvert": dvert,
               "source_vertex_indices": src_local.astype(np.int64),
               "source_positions": src_pos, "source_level0_indices": src_l0,
               "all_source_level0_indices": src_l0}
        save_geodesic(ld, rec)
        vr = quick_validate_record(rec, Vl)

        edges = undirected_edges(Fl)
        ratio = shortcut_edge_ratio(Vl, edges, to0, D0.astype(np.float64))
        ang = min_angles_deg(Vl, Fl)
        st = {"dir": ld.name, "count": lm["count"], "used": bool(lm["used"]),
              "V": int(len(Vl)), "F": int(len(Fl)),
              "shortcut_edges_gt20": int((ratio > 20).sum()),
              "shortcut_edges_gt8": int((ratio > 8).sum()),
              "new_boundary_frac": float(new_boundary_fraction(Fl, to0, l0_bmask)),
              "frac_below_10deg": float((ang < 10).mean()), "min_angle": float(ang.min()),
              "onL0_max_pct": float(l0_vtree.query(Vl, k=1)[0].max() / diag * 100),
              "fill": lm["fill"], "geo_ok": bool(vr["ok"]),
              "frac_inf": float(vr["frac_inf"]), **topology_report(Vl, Fl)}
        all_stats.append(st)
        manifest_levels.append(st)

    total_sc = sum(s["shortcut_edges_gt20"] for s in all_stats)
    max_bnd = max((s["new_boundary_frac"] for s in all_stats), default=0.0)
    manifest = {
        "shape": shape, "builder": "cascade_ladder_rf_v2", "remesh": bool(remesh),
        "remesh_stats": remesh_stats, "transfer": transfer, "cleanup": bool(cleanup),
        "num_sources": int(num_sources), "current_sources": int(current_sources),
        "l0_dir": l0_out.name, "l0_verts": int(len(V0)),
        "n_levels": len(all_stats), "n_used": sum(1 for s in all_stats if s["used"]),
        "targets": [t["count"] for t in targets],
        "source_level0_indices": src_l0.tolist(),
        "level_stats": all_stats, "total_shortcut_gt20": int(total_sc),
        "max_new_boundary_frac": float(max_bnd),
        "ok": bool(total_sc == 0 and max_bnd <= max_boundary_frac
                   and all(s["geo_ok"] for s in all_stats)),
        "build_s": round(time.time() - t0, 1)}
    (sout / "manifest_decl0_v2.json").write_text(json.dumps(manifest, indent=1, default=float))
    if verbose:
        print(f"[v2] {shape}: DONE {len(all_stats)} levels ({manifest['n_used']} used) in "
              f"{manifest['build_s']}s sc>20={total_sc} maxNewBnd={max_bnd*100:.2f}% "
              f"ok={manifest['ok']}", flush=True)
    return manifest

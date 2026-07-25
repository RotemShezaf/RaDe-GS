"""build_l0_v2_parallel — source-parallel geodesic for the cascade_ladder_rf_v2 builder.

Splits the ONE expensive step of ``build_l0_v2_lib.build_shape_v2`` — the 64-source
VTP on the ~2.3M-vertex L0 — across many cluster jobs instead of running it serially
in one process (VTP computes each source independently, ~180 s/source, so 64 serial =
~3.2 h/shape). Everything else mirrors ``build_shape_v2`` exactly, so the output is
byte-equivalent to what the serial builder would have produced.

Three stages (each a CLI subcommand in scripts/tosca/subdivide_mesh/build_l0_v2_parallel.py):

  stage    : reuse the already-saved remeshed L0 (level_0_v*/mesh.ply) -> full halving
             ladder (no lock) -> FPS 64 sources on the coarsest level -> write every
             level mesh (mesh.ply/normals/source_map/to0.npy) + `_geo_pending.npz`
             (src_l0 + level metadata). NO VTP. Fast (~decimation only).
  vtp_chunk: load L0 + `_geo_pending.npz`, VTP for src_l0[start:end], save the D0 rows to
             `_d0_parts/part_<start>_<end>.npy`. One job per chunk, fanned across nodes.
  finalize : assemble D0 from `_d0_parts/`, save the L0 geodesic, barycentric/index
             transfer to every level (+ exact source override), per-level stats, and the
             manifest_decl0_v2.json (schema-identical, `geo_parallel: true`).
"""
from __future__ import annotations
import json, shutil, time
from pathlib import Path
from typing import Dict, List
import numpy as np

from GenerateData.tosca_mesh.mesh_levels_lib import load_mesh, save_mesh
from GenerateData.tosca_mesh.mesh_geodesic_lib import (
    farthest_point_sample, compute_geodesic, barycentric_transfer, save_geodesic,
    quick_validate_record,
)
from GenerateData.tosca_mesh.project_levels_onto_L0 import (
    geometric_vertex_normals, topology_report, L0Projector,
)
from GenerateData.tosca_mesh.decimate_l0_lib import (
    boundary_vertex_mask, new_boundary_fraction, undirected_edges,
    shortcut_edge_ratio, min_angles_deg,
)
from GenerateData.tosca_mesh.build_l0_v2_lib import build_halving_targets, _decimate_step

CORE_TARGETS = (217_600, 108_800, 54_400, 27_200, 13_600, 6_800, 3_400)


def _find_l0(sout: Path) -> Path:
    ds = sorted(sout.glob("level_0_v*"))
    if not ds:
        raise FileNotFoundError(f"no level_0_v* under {sout} (build the L0 first)")
    # pick the largest-count level_0 (the finer, freshly-remeshed one)
    return max(ds, key=lambda d: int(d.name.split("_v")[1]))


def _level_dir_name(sout: Path, used: bool, core_idx: int, n_ex: int, n_verts: int) -> Path:
    return sout / (f"level_{core_idx}_v{n_verts}" if used else f"level_ex{n_ex}_v{n_verts}")


# --------------------------------------------------------------------------- #
def stage(shape: str, out_root, *, num_sources: int = 64, seed: int = 0,
          transfer: str = "bary", edge_flip: bool = True, verbose: bool = True) -> Dict:
    """Build the ladder + FPS sources from the already-saved remeshed L0. No VTP."""
    sout = Path(out_root) / shape
    t0 = time.time()
    l0_dir = _find_l0(sout)
    V0, F0 = load_mesh(l0_dir / "mesh.ply")
    if verbose:
        print(f"[stage] {shape}: reuse L0 {l0_dir.name} V={len(V0):,}", flush=True)

    # clear stale non-L0 level dirs (old build leftovers) so nothing lingers
    for d in sout.glob("level_*"):
        if d.is_dir() and d != l0_dir and d.name.startswith(("level_1", "level_2", "level_3",
                "level_4", "level_5", "level_6", "level_7", "level_ex")):
            shutil.rmtree(d, ignore_errors=True)
    (sout / "_d0_parts").mkdir(exist_ok=True)
    for p in (sout / "_d0_parts").glob("*.npy"):
        p.unlink()

    l0_bmask = boundary_vertex_mask(F0, len(V0))

    # ---- full halving ladder (cascade, no lock, cleanup off) ----
    targets = build_halving_targets(len(V0), core=CORE_TARGETS)
    if verbose:
        print(f"[stage] {shape}: {len(targets)} levels "
              f"{[t['count'] for t in targets]} used={[t['count'] for t in targets if t['used']]}",
              flush=True)
    cas_V, cas_F, cas_to0 = V0, F0, np.arange(len(V0), dtype=np.int64)
    level_meshes: List[Dict] = []
    for t in targets:
        st = _decimate_step(cas_V, cas_F, cas_to0, t["count"], V0, F0, None, l0_bmask,
                            cleanup=False, ratio_floor=20.0, ratio_mult=8.0,
                            guard_ratio=20.0, edge_flip=edge_flip, verbose=verbose)
        cas_V, cas_F, cas_to0 = st["V"], st["F"], st["to0"]
        level_meshes.append({"count": t["count"], "used": t["used"], "V": st["V"],
                             "F": st["F"], "to0": st["to0"], "fill": st["fill"]})
        if verbose:
            print(f"[stage] {shape}: tgt={t['count']} -> V={len(st['V']):,} used={t['used']}",
                  flush=True)

    # ---- FPS sources on the coarsest level (subset => in every level + L0) ----
    coarse = level_meshes[-1]
    fps_local = farthest_point_sample(coarse["V"], num_sources, seed=seed)
    src_l0 = np.asarray(coarse["to0"], np.int64)[fps_local]
    src_pos = V0[src_l0]
    if verbose:
        print(f"[stage] {shape}: FPS {len(src_l0)} sources on coarsest (V={len(coarse['V'])})",
              flush=True)

    # ---- write each level mesh + to0 + source_map (+ bary_map for bary transfer) ----
    projector = L0Projector(V0, F0, verbose=False) if transfer == "bary" else None
    level_meta, core_idx, n_ex = [], 0, 0
    for lm in level_meshes:
        Vl, Fl, to0 = lm["V"], lm["F"], np.asarray(lm["to0"], np.int64)
        inv = -np.ones(len(V0), np.int64); inv[to0] = np.arange(len(to0))
        src_local = inv[src_l0]
        if (src_local < 0).any():
            raise RuntimeError(f"{shape}: {(src_local < 0).sum()} sources missing from a level "
                               f"(subset property violated!)")
        if lm["used"]:
            core_idx += 1; ld = _level_dir_name(sout, True, core_idx, 0, len(Vl))
        else:
            n_ex += 1; ld = _level_dir_name(sout, False, 0, n_ex, len(Vl))
        for stale in sout.glob(f"{ld.name.split('_v')[0]}_v*"):
            if stale != ld and stale.is_dir():
                shutil.rmtree(stale, ignore_errors=True)
        ld.mkdir(parents=True, exist_ok=True)
        save_mesh(ld / "mesh.ply", Vl, Fl, normals=geometric_vertex_normals(Vl, Fl))
        np.save(ld / "to0.npy", to0.astype(np.int64))
        np.savez_compressed(ld / "source_map.npz", source_local=src_local.astype(np.int64))
        # ALWAYS write bary_map.npz (matches build_shape_v2): for index transfer this is
        # the trivial self-map fv=to0.repeat(3), bw=[1,0,0]; the validator reads it.
        if transfer == "bary":
            fv, bw, _ = projector.project_bary(Vl)
        else:
            fv = to0[:, None].repeat(3, 1)
            bw = np.zeros((len(Vl), 3)); bw[:, 0] = 1.0
        np.savez_compressed(ld / "bary_map.npz", face_vertices=fv.astype(np.int64),
                            bary_weights=bw.astype(np.float64))
        level_meta.append({"dir": ld.name, "count": int(lm["count"]), "used": bool(lm["used"]),
                           "V": int(len(Vl)), "F": int(len(Fl)),
                           "fill": lm["fill"]})

    # sliver-in from mesh.orig.ply if present (for the manifest remesh_stats)
    n_in = None
    if (l0_dir / "mesh.orig.ply").exists():
        Vb, _ = load_mesh(l0_dir / "mesh.orig.ply"); n_in = int(len(Vb))
    pending = {
        "shape": shape, "l0_dir": l0_dir.name, "l0_verts": int(len(V0)),
        "num_sources": int(num_sources), "seed": int(seed), "transfer": transfer,
        "src_l0": src_l0.astype(np.int64).tolist(),
        "targets": [t["count"] for t in targets],
        "levels": level_meta, "n_verts_in": n_in, "stage_s": round(time.time() - t0, 1),
    }
    (sout / "_geo_pending.json").write_text(json.dumps(pending, indent=1))
    if verbose:
        print(f"[stage] {shape}: DONE {len(level_meta)} levels, {len(src_l0)} sources, "
              f"{pending['stage_s']}s", flush=True)
    return pending


# --------------------------------------------------------------------------- #
def vtp_chunk(shape: str, out_root, start: int, end: int, *, method: str = "vtp",
              verbose: bool = True) -> Path:
    """VTP for sources src_l0[start:end] on the L0; save rows to _d0_parts/."""
    sout = Path(out_root) / shape
    pending = json.loads((sout / "_geo_pending.json").read_text())
    src_l0 = np.asarray(pending["src_l0"], np.int64)
    start, end = int(start), int(min(end, len(src_l0)))
    l0_dir = sout / pending["l0_dir"]
    V0, F0 = load_mesh(l0_dir / "mesh.ply")
    if verbose:
        print(f"[vtp_chunk] {shape}: sources [{start}:{end}] of {len(src_l0)} "
              f"on V0={len(V0):,}", flush=True)
    D = compute_geodesic(V0, F0, src_l0[start:end], method=method, verbose=verbose)
    out = sout / "_d0_parts" / f"part_{start:04d}_{end:04d}.npy"
    np.save(out, D.astype(np.float32))
    if verbose:
        print(f"[vtp_chunk] {shape}: saved {out.name} shape={D.shape}", flush=True)
    return out


# --------------------------------------------------------------------------- #
def finalize(shape: str, out_root, *, method: str = "vtp",
             max_boundary_frac: float = 0.04, verbose: bool = True) -> Dict:
    """Assemble D0 from parts, transfer to every level, write manifest."""
    from scipy.spatial import cKDTree
    sout = Path(out_root) / shape
    t0 = time.time()
    pending = json.loads((sout / "_geo_pending.json").read_text())
    src_l0 = np.asarray(pending["src_l0"], np.int64)
    num_sources = pending["num_sources"]; transfer = pending["transfer"]
    l0_dir = sout / pending["l0_dir"]
    V0, F0 = load_mesh(l0_dir / "mesh.ply")

    # ---- assemble D0 (num_sources, |V0|) from the parts, verify full coverage ----
    D0 = np.full((num_sources, len(V0)), np.nan, np.float32)
    covered = np.zeros(num_sources, bool)
    for p in sorted((sout / "_d0_parts").glob("part_*.npy")):
        a, b = (int(x) for x in p.stem.split("_")[1:3])
        rows = np.load(p)
        if rows.shape != (b - a, len(V0)):
            raise RuntimeError(f"{shape}: part {p.name} shape {rows.shape} != {(b-a, len(V0))}")
        D0[a:b] = rows; covered[a:b] = True
    if not covered.all():
        miss = np.where(~covered)[0]
        raise RuntimeError(f"{shape}: {len(miss)} source rows missing from _d0_parts: {miss[:10]}")
    if verbose:
        print(f"[finalize] {shape}: D0 assembled {D0.shape}, finite={np.isfinite(D0).mean():.6f}",
              flush=True)

    src_pos = V0[src_l0]
    save_geodesic(l0_dir, {"level": 0, "dvert": D0,
                           "source_vertex_indices": src_l0.astype(np.int64),
                           "source_positions": src_pos, "source_level0_indices": src_l0,
                           "all_source_level0_indices": src_l0})

    l0_vtree = cKDTree(V0)
    l0_bmask = boundary_vertex_mask(F0, len(V0))
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    D0d = D0.astype(np.float64)

    all_stats = []
    for lm in pending["levels"]:
        ld = sout / lm["dir"]
        Vl, Fl = load_mesh(ld / "mesh.ply")
        if (ld / "to0.npy").exists():
            to0 = np.load(ld / "to0.npy").astype(np.int64)
        else:                                   # recover from the bary_map self-map
            to0 = np.load(ld / "bary_map.npz")["face_vertices"][:, 0].astype(np.int64)
        src_local = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)
        if transfer == "index":
            dvert = D0[:, to0].astype(np.float32)
        else:
            bm = np.load(ld / "bary_map.npz")
            fv, bw = bm["face_vertices"], bm["bary_weights"]
            dvert = barycentric_transfer(D0d, fv, bw)
            dvert[:, src_local] = D0[:, src_l0]
            dvert = dvert.astype(np.float32)
        rec = {"level": (lm["dir"].split("_")[1] if lm["used"] else -1),
               "dvert": dvert, "source_vertex_indices": src_local,
               "source_positions": src_pos, "source_level0_indices": src_l0,
               "all_source_level0_indices": src_l0}
        # level index in the manifest (int for used, -1 for extras)
        rec["level"] = int(lm["dir"].split("level_")[1].split("_")[0]) if lm["used"] else -1
        save_geodesic(ld, rec)
        vr = quick_validate_record(rec, Vl)

        edges = undirected_edges(Fl)
        ratio = shortcut_edge_ratio(Vl, edges, to0, D0d)
        ang = min_angles_deg(Vl, Fl)
        st = {"dir": lm["dir"], "count": lm["count"], "used": bool(lm["used"]),
              "V": int(len(Vl)), "F": int(len(Fl)),
              "shortcut_edges_gt20": int((ratio > 20).sum()),
              "shortcut_edges_gt8": int((ratio > 8).sum()),
              "new_boundary_frac": float(new_boundary_fraction(Fl, to0, l0_bmask)),
              "frac_below_10deg": float((ang < 10).mean()), "min_angle": float(ang.min()),
              "onL0_max_pct": float(l0_vtree.query(Vl, k=1)[0].max() / diag * 100),
              "fill": lm["fill"], "geo_ok": bool(vr["ok"]),
              "frac_inf": float(vr["frac_inf"]), **topology_report(Vl, Fl)}
        all_stats.append(st)
        if verbose:
            print(f"[finalize] {shape}: {lm['dir']} sc>20={st['shortcut_edges_gt20']} "
                  f"inf={st['frac_inf']:.2e} geo_ok={st['geo_ok']}", flush=True)

    total_sc = sum(s["shortcut_edges_gt20"] for s in all_stats)
    max_bnd = max((s["new_boundary_frac"] for s in all_stats), default=0.0)
    remesh_stats = None
    if pending.get("n_verts_in"):
        remesh_stats = {"n_verts_in": pending["n_verts_in"], "n_verts_out": int(len(V0))}
    manifest = {
        "shape": shape, "builder": "cascade_ladder_rf_v2", "remesh": True,
        "remesh_stats": remesh_stats, "transfer": transfer, "cleanup": False,
        "geo_parallel": True, "num_sources": int(num_sources),
        "l0_dir": l0_dir.name, "l0_verts": int(len(V0)),
        "n_levels": len(all_stats), "n_used": sum(1 for s in all_stats if s["used"]),
        "targets": pending["targets"], "source_level0_indices": src_l0.tolist(),
        "level_stats": all_stats, "total_shortcut_gt20": int(total_sc),
        "max_new_boundary_frac": float(max_bnd),
        "ok": bool(total_sc == 0 and max_bnd <= max_boundary_frac
                   and all(s["geo_ok"] for s in all_stats)),
        "finalize_s": round(time.time() - t0, 1)}
    (sout / "manifest_decl0_v2.json").write_text(json.dumps(manifest, indent=1, default=float))

    # ---- clean up transient files (match the dataset convention: no to0.npy / parts) ----
    if manifest["ok"]:
        for lm in pending["levels"]:
            (sout / lm["dir"] / "to0.npy").unlink(missing_ok=True)
        shutil.rmtree(sout / "_d0_parts", ignore_errors=True)
        (sout / "_geo_pending.json").unlink(missing_ok=True)

    if verbose:
        print(f"[finalize] {shape}: DONE {len(all_stats)} levels sc>20={total_sc} "
              f"maxNewBnd={max_bnd*100:.2f}% ok={manifest['ok']} in {manifest['finalize_s']}s",
              flush=True)
    return manifest

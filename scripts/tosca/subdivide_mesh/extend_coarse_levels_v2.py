#!/usr/bin/env python3
"""extend_coarse_levels_v2.py — append EXTRA COARSE levels to an existing
`cascade_ladder_rf_v2` shape (plan_clrf_v2_coarse_levels_8_9_2026-08-01.md).

Why not re-run the v2 builder
-----------------------------
`build_l0_v2_lib.build_shape_v2` FPS-selects the 64 sources on the **coarsest**
level. Adding coarser targets there would RE-SELECT the sources and invalidate
every existing level's `gt_geodesic.npz` (and every eval result built on them).
This script instead CASCADES from the existing coarsest core level and never
touches an existing file:

    parent = level_N (the coarsest core level)
    for target in targets:                       # e.g. 1700, 850
        Vd, Fd, sel = decimate_subset_qem(V, F, target, locked=src_local)
        to0_new   = to0_parent[sel]              # compose parent -> L0
        dvert_new = dvert_parent[:, sel]         # == D0[:, to0_new] (index transfer)
        write level_{N+1}_v{len(Vd)}/
        parent = the new level

Key points
----------
* **Sources are LOCKED** during decimation. The v2 build did not need to lock
  (sources were chosen on its coarsest level); to decimate FURTHER the 64 source
  vertices must survive, or the `sources ⊆ level` invariant breaks.
* **No L0 load, no VTP.** With `transfer: index` the parent's `dvert` already IS
  `D0[:, to0_parent]`, so column-subsetting it is bit-identical to re-transferring
  from L0. The script REFUSES to run on a shape whose parent level is not stored
  in the index form (suspicious-data policy).
* Existing levels are never rewritten. `manifest_decl0_v2.json` gains the new
  `level_stats` entries; the pre-extend manifest is backed up ONCE to
  `manifest_decl0_v2.pre_ext.json`.

Examples
--------
    # dry run on one shape (computes + reports, writes nothing)
    python scripts/tosca/subdivide_mesh/extend_coarse_levels_v2.py --shape cat0 --dry_run

    # build level_8_v1700 + level_9_v850 in place
    python scripts/tosca/subdivide_mesh/extend_coarse_levels_v2.py --shape cat0

    # a whole list, resumable
    python scripts/tosca/subdivide_mesh/extend_coarse_levels_v2.py \
        --shapes_list shapes.txt --skip_existing
"""
from __future__ import annotations
import argparse, json, os, re, sys, time, traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)

DEFAULT_ROOT = "TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2"
DEFAULT_TARGETS = (1700, 850)
CORE_RE = re.compile(r"^level_(\d+)_v(\d+)$")


def core_levels(sdir: Path):
    """Existing CORE levels (level_<N>_v<count>, N>=1) as [(N, dir), ...] sorted by N."""
    out = []
    for d in sdir.glob("level_*_v*"):
        m = CORE_RE.match(d.name)
        if m and int(m.group(1)) >= 1:
            out.append((int(m.group(1)), d))
    return sorted(out)


def load_level(ld: Path):
    """Load a level's mesh + index-transfer bookkeeping. Hard-fails if the level is
    not stored in the INDEX-transfer form (bary_map = to0 repeated, weights [1,0,0])."""
    import trimesh
    m = trimesh.load(str(ld / "mesh.ply"), process=False)
    V = np.asarray(m.vertices, np.float64)
    F = np.asarray(m.faces, np.int64)

    bz = np.load(ld / "bary_map.npz")
    fv = bz["face_vertices"].astype(np.int64)
    bw = bz["bary_weights"].astype(np.float64)
    if fv.shape != (len(V), 3) or not np.array_equal(fv[:, 0], fv[:, 1]) \
       or not np.array_equal(fv[:, 0], fv[:, 2]) \
       or not np.allclose(bw, np.tile([1.0, 0.0, 0.0], (len(V), 1))):
        raise RuntimeError(
            f"{ld}: bary_map is NOT the index-transfer form — this extender only "
            f"supports `transfer: index` levels (refusing, see suspicious-data policy)")
    to0 = fv[:, 0]

    gz = np.load(ld / "gt_geodesic.npz")
    dvert = gz["dvert"]
    src_local = gz["source_vertex_indices"].astype(np.int64)
    src_l0 = gz["source_level0_indices"].astype(np.int64)
    src_pos = gz["source_positions"].astype(np.float64)
    all_src_l0 = gz["all_source_level0_indices"].astype(np.int64) \
        if "all_source_level0_indices" in gz.files else src_l0

    sm = np.load(ld / "source_map.npz")["source_local"].astype(np.int64)
    if not np.array_equal(sm, src_local):
        raise RuntimeError(f"{ld}: source_map.npz disagrees with gt_geodesic source indices")
    if not np.array_equal(to0[src_local], src_l0):
        raise RuntimeError(f"{ld}: to0[source_local] != source_level0_indices")
    if dvert.shape != (len(src_l0), len(V)):
        raise RuntimeError(f"{ld}: dvert {dvert.shape} != ({len(src_l0)}, {len(V)})")
    return dict(V=V, F=F, to0=to0, dvert=dvert, src_local=src_local, src_l0=src_l0,
                src_pos=src_pos, all_src_l0=all_src_l0)


def level_metrics(V, F, dvert, parent_bmask_on_new):
    """Per-level QA numbers, mirroring build_l0_v2_lib's manifest stats. The shortcut
    ratio uses the level's OWN dvert (== D0[:, to0]), so no L0 load is needed."""
    from GenerateData.tosca_mesh.decimate_l0_lib import (
        undirected_edges, min_angles_deg, boundary_vertex_mask)
    from GenerateData.tosca_mesh.project_levels_onto_L0 import topology_report

    e = undirected_edges(F)
    chord = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    d = np.asarray(dvert, np.float64)
    ratio = np.abs(d[:, e[:, 0]] - d[:, e[:, 1]]).max(0) / np.maximum(chord, 1e-9)
    ang = min_angles_deg(V, F)
    bm = boundary_vertex_mask(F, len(V))
    new_b = bm & (~parent_bmask_on_new)
    return {
        "V": int(len(V)), "F": int(len(F)),
        "shortcut_edges_gt20": int((ratio > 20).sum()),
        "shortcut_edges_gt8": int((ratio > 8).sum()),
        "new_boundary_frac_vs_parent": float(new_b.sum()) / float(len(V)),
        "frac_below_10deg": float((ang < 10).mean()),
        "min_angle": float(ang.min()),
        **topology_report(V, F),
    }


def extend_shape(shape: str, root: str, targets, *, skip_existing: bool = False,
                 dry_run: bool = False, edge_flip: bool = True, verbose: bool = True) -> dict:
    from GenerateData.tosca_mesh.mesh_levels_lib import save_mesh, decimate_subset_qem
    from GenerateData.tosca_mesh.mesh_geodesic_lib import save_geodesic, quick_validate_record
    from GenerateData.tosca_mesh.decimate_l0_lib import boundary_vertex_mask
    from GenerateData.tosca_mesh.project_levels_onto_L0 import geometric_vertex_normals

    t0 = time.time()
    sdir = Path(root) / shape
    if not sdir.is_dir():
        raise FileNotFoundError(f"no such shape dir: {sdir}")
    cores = core_levels(sdir)
    if not cores:
        raise RuntimeError(f"{shape}: no core level_<N>_v<count> dirs under {sdir}")
    n_parent, parent_dir = cores[-1]

    # Resume: a shape is done when every requested new level index already exists.
    want_idx = [n_parent + 1 + i for i in range(len(targets))]
    have_idx = {n for n, _ in cores}
    if skip_existing and all(i in have_idx for i in want_idx):
        if verbose:
            print(f"[skip] {shape}: levels {want_idx} already exist", flush=True)
        return {"shape": shape, "skipped": True, "levels": []}

    p = load_level(parent_dir)
    if verbose:
        print(f"[ext] {shape}: parent {parent_dir.name} V={len(p['V']):,} "
              f"sources={len(p['src_l0'])}", flush=True)

    cur = p
    out_levels = []
    for i, tgt in enumerate(targets):
        n_new = n_parent + 1 + i
        existing = [d for n, d in core_levels(sdir) if n == n_new]
        if skip_existing and existing:
            if verbose:
                print(f"[ext] {shape}: level_{n_new} exists ({existing[0].name}) — reload & continue",
                      flush=True)
            cur = load_level(existing[0])
            out_levels.append({"level": n_new, "dir": existing[0].name,
                               "V": int(len(cur["V"])), "skipped_existing": True})
            continue

        Vd, Fd, sel = decimate_subset_qem(
            cur["V"], cur["F"], int(tgt), cur["src_local"], edge_flip=edge_flip,
            verbose=False)
        sel = np.asarray(sel, np.int64)

        # compose parent -> L0 and subset the geodesic (index transfer)
        to0_new = np.asarray(cur["to0"], np.int64)[sel]
        dvert_new = np.asarray(cur["dvert"])[:, sel]

        inv = -np.ones(len(cur["V"]), np.int64)
        inv[sel] = np.arange(len(sel), dtype=np.int64)
        src_local_new = inv[cur["src_local"]]
        if (src_local_new < 0).any():
            raise RuntimeError(
                f"{shape}: {(src_local_new < 0).sum()}/{len(src_local_new)} sources were "
                f"collapsed at target {tgt} (locking failed — subset property violated!)")
        if not np.array_equal(to0_new[src_local_new], cur["src_l0"]):
            raise RuntimeError(f"{shape}: source L0 indices changed at target {tgt}")

        parent_bmask = boundary_vertex_mask(cur["F"], len(cur["V"]))
        met = level_metrics(Vd, Fd, dvert_new, parent_bmask[sel])
        rec = {"level": n_new, "dvert": dvert_new,
               "source_vertex_indices": src_local_new,
               "source_positions": cur["src_pos"],
               "source_level0_indices": cur["src_l0"],
               "all_source_level0_indices": cur["all_src_l0"]}
        vr = quick_validate_record(rec, Vd)
        st = {"dir": f"level_{n_new}_v{len(Vd)}", "count": int(tgt), "used": True,
              "level": n_new, "target": int(tgt), "geo_ok": bool(vr["ok"]),
              "frac_inf": float(vr["frac_inf"]),
              "self_dist_max": float(vr["self_dist_max"]),
              "locked_sources": int(len(src_local_new)), **met}
        out_levels.append(st)
        if verbose:
            print(f"[ext] {shape}: level_{n_new} tgt={tgt} -> V={len(Vd):,} F={len(Fd):,} "
                  f"sc>20={st['shortcut_edges_gt20']} minAng={st['min_angle']:.2f} "
                  f"<10deg={st['frac_below_10deg']*100:.2f}% nm={st['nonmanifold_edges']} "
                  f"newBnd={st['new_boundary_frac_vs_parent']*100:.2f}% geo_ok={st['geo_ok']}",
                  flush=True)

        if not dry_run:
            ld = sdir / st["dir"]
            ld.mkdir(parents=True, exist_ok=True)
            save_mesh(ld / "mesh.ply", Vd, Fd, normals=geometric_vertex_normals(Vd, Fd))
            np.savez_compressed(ld / "source_map.npz",
                                source_local=src_local_new.astype(np.int64))
            fv = to0_new[:, None].repeat(3, 1)
            bw = np.zeros((len(Vd), 3)); bw[:, 0] = 1.0
            np.savez_compressed(ld / "bary_map.npz",
                                face_vertices=fv.astype(np.int64),
                                bary_weights=bw.astype(np.float64))
            save_geodesic(ld, rec)

        cur = dict(V=Vd, F=Fd, to0=to0_new, dvert=dvert_new, src_local=src_local_new,
                   src_l0=cur["src_l0"], src_pos=cur["src_pos"],
                   all_src_l0=cur["all_src_l0"])

    # ---- manifest (append only; back up the pre-extend manifest once) ----
    if not dry_run:
        man_p = sdir / "manifest_decl0_v2.json"
        if man_p.exists():
            bak = sdir / "manifest_decl0_v2.pre_ext.json"
            if not bak.exists():
                bak.write_text(man_p.read_text())
            man = json.loads(man_p.read_text())
            fresh = [s for s in out_levels if not s.get("skipped_existing")]
            keep = [s for s in man.get("level_stats", [])
                    if s.get("dir") not in {f["dir"] for f in fresh}]
            man["level_stats"] = keep + fresh
            man["n_levels"] = len(man["level_stats"])
            man["n_used"] = sum(1 for s in man["level_stats"] if s.get("used"))
            man["extend_coarse"] = {
                "targets": [int(t) for t in targets],
                "parent_level": parent_dir.name,
                "locked_sources": True,
                "transfer": "index (dvert subset of the parent)",
                "plan": "plans/plan_clrf_v2_coarse_levels_8_9_2026-08-01.md",
                "levels": fresh,
            }
            man_p.write_text(json.dumps(man, indent=1, default=float))

    ok = all(s.get("skipped_existing") or
             (s["shortcut_edges_gt20"] == 0 and s["nonmanifold_edges"] == 0 and s["geo_ok"])
             for s in out_levels)
    return {"shape": shape, "ok": bool(ok), "parent": parent_dir.name,
            "levels": out_levels, "build_s": round(time.time() - t0, 1)}


def read_shapes(path) -> list:
    out, seen = [], set()
    for line in Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        name = s.split()[0].split("/")[0]
        if name not in seen:
            seen.add(name); out.append(name)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape", type=str)
    g.add_argument("--shapes_list", type=str)
    g.add_argument("--all_shapes", action="store_true",
                   help="every shape dir under --root that has a manifest_decl0_v2.json")
    ap.add_argument("--root", default=DEFAULT_ROOT)
    ap.add_argument("--targets", type=int, nargs="+", default=list(DEFAULT_TARGETS),
                    help="new coarse vertex targets, finest first (default: 1700 850)")
    ap.add_argument("--no_edge_flip", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--dry_run", action="store_true",
                    help="compute + report, write nothing")
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    if args.all_shapes:
        shapes = sorted(d.name for d in Path(args.root).iterdir()
                        if d.is_dir() and (d / "manifest_decl0_v2.json").exists())
    else:
        shapes = [args.shape] if args.shape else read_shapes(args.shapes_list)

    results, n_ok, n_fail = [], 0, 0
    for s in shapes:
        try:
            r = extend_shape(s, args.root, tuple(args.targets),
                             skip_existing=args.skip_existing, dry_run=args.dry_run,
                             edge_flip=not args.no_edge_flip)
            results.append(r)
            if r.get("skipped"):
                continue
            n_ok += 1 if r["ok"] else 0
            n_fail += 0 if r["ok"] else 1
            if not r["ok"]:
                print(f"[WARN] {s}: level QA not clean", flush=True)
        except Exception as e:
            n_fail += 1
            results.append({"shape": s, "ok": False, "error": str(e)})
            print(f"[ERROR] {s}: {e}", flush=True); traceback.print_exc()

    print(f"\n[summary] ok={n_ok} fail={n_fail} / {len(shapes)} shapes "
          f"(targets={args.targets}{' DRY-RUN' if args.dry_run else ''})")
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(results, indent=1, default=float))
        print(f"[summary] wrote {args.out_json}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())

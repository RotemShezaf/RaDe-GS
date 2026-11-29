#!/usr/bin/env python3
"""build_log_ladder_v2.py — build a LOG-SPACED level ladder for a `cascade_ladder_rf_v2`
shape into a NEW root, reusing its L0 mesh, its 64 sources and its exact VTP ground truth.

plans/plan_must_run_2026-11-25.md, Phase B (user: "like the current TOSCA, but with a
log-space ladder like the spheres"). The sphere `iso_log` track has 16 levels whose vertex
counts form a geometric sequence; the v2 TOSCA ladder halves (217600, 108800, ...). This
script writes, per shape, 16 levels from 217,600 down to 850 vertices (ratio 1.447):

    level 1  = the EXISTING v2 `level_1_v217600`, unchanged (files hard-linked)
    level k  = decimate_subset_qem(level k-1, target_k, locked = the 64 sources)   k = 2..16
    to0_k    = to0_{k-1}[sel]                 (vertex indices into L0)
    dvert_k  = dvert_{k-1}[:, sel]            (== D0[:, to0_k]: index transfer, NO new VTP)

Why this is safe (same argument as extend_coarse_levels_v2.py, whose helpers are reused):
half-edge collapse never moves a vertex, so every level is a vertex subset of the finer one
and of L0; the sources are locked, so they are vertices of every level; with index transfer
the parent's `dvert` already IS `D0[:, to0_parent]`, so subsetting its columns is identical
to transferring from L0. The existing v2 root is only READ.

Output layout (`--out_root`, default TrainData/TOSCA/mesh_multilevel_log_v2):
    <shape>/level_0_v<N>            symlink to the v2 L0 dir (610 MB+ each; not copied)
    <shape>/level_<k>_v<count>/     mesh.ply, gt_geodesic.npz, bary_map.npz, source_map.npz
    <shape>/manifest_decl0_v2.json  same name/shape as the v2 manifest (validators read it)

    python scripts/tosca/subdivide_mesh/build_log_ladder_v2.py --shape cat0 --dry_run
    python scripts/tosca/subdivide_mesh/build_log_ladder_v2.py --shapes_list shapes.txt --skip_existing
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, str(Path(__file__).resolve().parent))
os.chdir(PROJECT_ROOT)

from extend_coarse_levels_v2 import load_level, level_metrics, read_shapes  # noqa: E402

IN_ROOT = "TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2"
OUT_ROOT = "TrainData/TOSCA/mesh_multilevel_log_v2"
V_FINE, V_COARSE, N_LEVELS = 217_600, 850, 16
MAX_BOUNDARY_FRAC = 0.04            # same budget as the v2 build / validate_l0_v2.py
# A level can come out with a "shortcut" edge (|geodesic difference| / chord > 20: an edge that
# joins two parts of the surface that are far apart along it — e.g. two legs that touch). Such an
# edge exists only for a WINDOW of the collapse sequence, so a level that fails the gate is
# retried without the edge-flip pass and then with the target moved by 1% ... 16% (centaur5
# level 10 needed more than 3%; the ladder of that shape is then geometric to that accuracy). The first clean attempt is kept and recorded.
RETRIES = ((True, 1.00), (False, 1.00), (True, 0.99), (True, 1.01), (True, 0.98), (True, 1.02),
           (True, 0.97), (True, 1.03), (True, 0.95), (True, 1.05), (True, 0.92), (True, 1.08),
           (True, 0.88), (True, 1.12), (True, 0.84), (True, 1.16))
LEVEL1_FILES = ("mesh.ply", "gt_geodesic.npz", "bary_map.npz", "source_map.npz")


def log_targets(v_fine: int = V_FINE, v_coarse: int = V_COARSE, n: int = N_LEVELS) -> list:
    """n vertex counts in geometric progression from v_fine to v_coarse (both included)."""
    return [int(round(v_fine * (v_coarse / v_fine) ** (i / (n - 1)))) for i in range(n)]


def _link_or_copy(src: Path, dst: Path) -> None:
    if dst.exists():
        return
    try:
        os.link(src, dst)                      # same filesystem: no extra disk; never edited in place
    except OSError:
        shutil.copy2(src, dst)


def build_shape(shape: str, in_root: str, out_root: str, targets: list, *, skip_existing: bool = False,
                dry_run: bool = False, edge_flip: bool = True, verbose: bool = True) -> dict:
    from GenerateData.tosca_mesh.mesh_levels_lib import save_mesh, decimate_subset_qem
    from GenerateData.tosca_mesh.mesh_geodesic_lib import save_geodesic, quick_validate_record
    from GenerateData.tosca_mesh.decimate_l0_lib import boundary_vertex_mask
    from GenerateData.tosca_mesh.project_levels_onto_L0 import geometric_vertex_normals

    t0 = time.time()
    sin, sout = Path(in_root) / shape, Path(out_root) / shape
    src1 = sin / f"level_1_v{targets[0]}"
    l0 = sorted(sin.glob("level_0_v*"))
    if not src1.is_dir() or len(l0) != 1:
        raise FileNotFoundError(f"{shape}: need {src1} and exactly one level_0_v* under {sin}")
    man_p = sout / "manifest_decl0_v2.json"
    if skip_existing and man_p.exists() and json.loads(man_p.read_text()).get("ok"):
        if verbose:
            print(f"[skip] {shape}: manifest ok", flush=True)
        return {"shape": shape, "skipped": True, "ok": True}

    cur = load_level(src1)                      # hard-fails unless it is an index-transfer level
    if len(cur["V"]) != targets[0]:
        raise RuntimeError(f"{shape}: level 1 has {len(cur['V'])} vertices, expected {targets[0]}")
    if verbose:
        print(f"[log] {shape}: level_1 V={len(cur['V']):,} sources={len(cur['src_l0'])} "
              f"-> {len(targets)} levels down to {targets[-1]}", flush=True)
    if not dry_run:
        sout.mkdir(parents=True, exist_ok=True)
        l0_link = sout / l0[0].name
        if not l0_link.exists():
            os.symlink(os.path.relpath(l0[0], sout), l0_link)
        # a rebuild may move a level's vertex count (retries): drop this shape's OWN stale
        # levels 2.. first, so a level index never has two directories (level_0 is a symlink
        # and level_1 holds hard links; neither is touched)
        import re
        for d in sout.glob("level_*_v*"):
            m = re.match(r"^level_(\d+)_v\d+$", d.name)
            if m and int(m.group(1)) >= 2 and d.is_dir() and not d.is_symlink():
                shutil.rmtree(d)
        d1 = sout / src1.name
        d1.mkdir(exist_ok=True)
        for f in LEVEL1_FILES:
            _link_or_copy(src1 / f, d1 / f)
        if (src1 / "avg_edge_length.txt").exists():
            _link_or_copy(src1 / "avg_edge_length.txt", d1 / "avg_edge_length.txt")

    stats = [{"dir": src1.name, "count": targets[0], "used": True, "level": 1, "target": targets[0],
              "V": int(len(cur["V"])), "F": int(len(cur["F"])), "reused_from": str(src1),
              "shortcut_edges_gt20": 0, "nonmanifold_edges": 0, "geo_ok": True,
              "new_boundary_frac_vs_parent": 0.0, "locked_sources": int(len(cur["src_local"]))}]
    for k, tgt in enumerate(targets[1:], start=2):
        pb = boundary_vertex_mask(cur["F"], len(cur["V"]))
        st = None
        for attempt, (flip, fac) in enumerate(RETRIES):
            tgt_try = int(round(tgt * fac))
            Vd, Fd, sel = decimate_subset_qem(cur["V"], cur["F"], tgt_try, cur["src_local"],
                                              edge_flip=edge_flip and flip, verbose=False)
            sel = np.asarray(sel, np.int64)
            to0_new = np.asarray(cur["to0"], np.int64)[sel]
            dvert_new = np.asarray(cur["dvert"])[:, sel]
            inv = -np.ones(len(cur["V"]), np.int64)
            inv[sel] = np.arange(len(sel), dtype=np.int64)
            src_new = inv[cur["src_local"]]
            if (src_new < 0).any():
                raise RuntimeError(f"{shape}: {(src_new < 0).sum()} sources collapsed at target {tgt} (lock failed)")
            if not np.array_equal(to0_new[src_new], cur["src_l0"]):
                raise RuntimeError(f"{shape}: source L0 indices changed at target {tgt}")
            if not np.array_equal(Vd, cur["V"][sel]):
                raise RuntimeError(f"{shape}: level {k} vertices are not a subset of level {k - 1}")
            met = level_metrics(Vd, Fd, dvert_new, pb[sel])
            rec = {"level": k, "dvert": dvert_new, "source_vertex_indices": src_new,
                   "source_positions": cur["src_pos"], "source_level0_indices": cur["src_l0"],
                   "all_source_level0_indices": cur["all_src_l0"]}
            vr = quick_validate_record(rec, Vd)
            st = {"dir": f"level_{k}_v{len(Vd)}", "count": int(len(Vd)), "used": True, "level": k,
                  "target": int(tgt), "attempt": attempt, "edge_flip": bool(edge_flip and flip),
                  "geo_ok": bool(vr["ok"]), "frac_inf": float(vr["frac_inf"]),
                  "self_dist_max": float(vr["self_dist_max"]), "locked_sources": int(len(src_new)), **met}
            clean = (st["shortcut_edges_gt20"] == 0 and st["nonmanifold_edges"] == 0 and st["geo_ok"]
                     and st["new_boundary_frac_vs_parent"] <= MAX_BOUNDARY_FRAC and len(Vd) == tgt_try)
            st["clean"] = bool(clean)
            if clean:
                break
            if verbose:
                print(f"[log] {shape}: level_{k} attempt {attempt} (flip={flip}, target x{fac}) not clean: "
                      f"sc>20={st['shortcut_edges_gt20']} nm={st['nonmanifold_edges']} "
                      f"newBnd={st['new_boundary_frac_vs_parent'] * 100:.2f}%", flush=True)
        stats.append(st)
        if verbose:
            print(f"[log] {shape}: level_{k} tgt={tgt} (attempt {st['attempt']}) -> V={len(Vd):,} "
                  f"sc>20={st['shortcut_edges_gt20']} "
                  f"minAng={st['min_angle']:.2f} <10deg={st['frac_below_10deg'] * 100:.2f}% "
                  f"nm={st['nonmanifold_edges']} newBnd={st['new_boundary_frac_vs_parent'] * 100:.2f}% "
                  f"geo_ok={st['geo_ok']}", flush=True)
        if not dry_run:
            ld = sout / st["dir"]
            ld.mkdir(parents=True, exist_ok=True)
            save_mesh(ld / "mesh.ply", Vd, Fd, normals=geometric_vertex_normals(Vd, Fd))
            np.savez_compressed(ld / "source_map.npz", source_local=src_new.astype(np.int64))
            bw = np.zeros((len(Vd), 3))
            bw[:, 0] = 1.0
            np.savez_compressed(ld / "bary_map.npz", face_vertices=to0_new[:, None].repeat(3, 1).astype(np.int64),
                                bary_weights=bw.astype(np.float64))
            save_geodesic(ld, rec)
        cur = dict(V=Vd, F=Fd, to0=to0_new, dvert=dvert_new, src_local=src_new, src_l0=cur["src_l0"],
                   src_pos=cur["src_pos"], all_src_l0=cur["all_src_l0"])

    bad = [s["dir"] for s in stats if not s.get("clean", True)]
    res = {"shape": shape, "ok": not bad, "failed_levels": bad, "levels": stats, "build_s": round(time.time() - t0, 1)}
    if not dry_run:
        man = {"shape": shape, "ok": not bad, "failed_levels": bad, "scheme": "log_ladder_v2",
               "targets": [int(t) for t in targets], "n_levels": len(stats), "n_used": len(stats),
               "transfer": "index", "locked_sources": True, "source_root": in_root,
               "level_0": l0[0].name, "level_stats": stats, "build_s": res["build_s"],
               "plan": "plans/plan_must_run_2026-11-25.md"}
        man_p.write_text(json.dumps(man, indent=1, default=float))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape")
    g.add_argument("--shapes_list")
    ap.add_argument("--in_root", default=IN_ROOT)
    ap.add_argument("--out_root", default=OUT_ROOT)
    ap.add_argument("--targets", type=int, nargs="+", default=None,
                    help=f"vertex counts, finest first; first must be an existing v2 level_1 count "
                         f"(default: {N_LEVELS} log-spaced {V_FINE} -> {V_COARSE})")
    ap.add_argument("--no_edge_flip", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    targets = a.targets or log_targets()
    shapes = [a.shape] if a.shape else read_shapes(a.shapes_list)
    n_bad = 0
    for s in shapes:
        try:
            r = build_shape(s, a.in_root, a.out_root, targets, skip_existing=a.skip_existing,
                            dry_run=a.dry_run, edge_flip=not a.no_edge_flip)
            if not r["ok"]:
                n_bad += 1
                print(f"[WARN] {s}: QA not clean at {r.get('failed_levels')}", flush=True)
            elif not r.get("skipped"):
                print(f"[done] {s}: ok in {r['build_s']} s", flush=True)
        except Exception as e:
            n_bad += 1
            print(f"[ERROR] {s}: {e}", flush=True)
            traceback.print_exc()
    print(f"[summary] {len(shapes) - n_bad}/{len(shapes)} ok (targets {targets[0]} -> {targets[-1]}, "
          f"{len(targets)} levels{', DRY RUN' if a.dry_run else ''})")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())

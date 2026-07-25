#!/usr/bin/env python3
"""select_augmentation.py — Phase-4 augmentation selection
(plan_cascade_ladder_rf_v2_2026-07-08).

Top up UNDER-represented existing animals toward ~13 shapes using their unused
low-res poses as new L0s. A pose qualifies as a GOOD low-res L0 iff:
  * largest connected component >= 97 % of vertices, AND
  * manifold (0 non-manifold edges), AND
  * no CGAL self-intersection.
Fragmented / self-intersecting poses are SKIPPED (no alpha-wrap, per the plan).

Reads `TrainData/TOSCA/processed/<animal><pose>/mesh_low_res_*.ply`, excludes poses
already in the current dataset (mesh_multilevel dirs), ranks the good ones, and selects
up to `target - current_count` per animal. Writes a markdown report + a selected txt.

Usage (srun; low-res meshes are small):
    python scripts/tosca/subdivide_mesh/select_augmentation.py --target 13 \
        --report plans/report_augmentation_selection_2026-07-08.md \
        --out_txt DataSets/configs/tosca/subdivide_mesh/mesh_multilevel_v2/augmentation_shapes.txt
"""
from __future__ import annotations
import argparse, glob, re, sys, os
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)

ANIMALS = ["cat", "centaur", "david", "dog", "gorilla", "horse", "lioness",
           "michael", "seahorse", "shark", "victoria", "wolf"]


def _nm_edges(F):
    de = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, cnt = np.unique(de, axis=0, return_counts=True)
    return int((cnt > 2).sum())


def is_good_lowres(V, F, *, relax: bool = False):
    """(bool, stats). Good = largest comp>=97 %, manifold, no CGAL self-intersection.

    ``relax=True`` (debris-drop mode): first KEEP THE LARGEST COMPONENT and drop
    non-manifold faces (the repo's standard david/dog debris convention), THEN require
    the CLEANED mesh be manifold + non-self-intersecting. Rescues near-perfect meshes
    (0.999 largest comp) whose only defect is a few debris specks / non-manifold edges."""
    from GenerateData.tosca_mesh.mesh_levels_lib import keep_top_k_components
    import trimesh
    stats = {"n_verts": int(len(V)), "n_faces": int(len(F)), "relax": bool(relax)}
    m = trimesh.Trimesh(V, F, process=False)
    comps = m.split(only_watertight=False)
    if len(comps) == 0:
        stats["largest_frac"] = 0.0; return False, stats
    largest = max(comps, key=lambda c: len(c.vertices))
    frac = len(largest.vertices) / len(V)
    stats["n_components"] = int(len(comps)); stats["largest_frac"] = float(frac)
    stats["nonmanifold_edges"] = _nm_edges(F)
    if relax:
        # debris-drop + non-manifold-face removal, then re-check the CLEANED mesh
        Vc, Fc, _ = keep_top_k_components(np.asarray(V, np.float64), np.asarray(F, np.int64), 1)
        cm = trimesh.Trimesh(Vc, Fc, process=False)
        cm.update_faces(cm.nondegenerate_faces()); cm.update_faces(cm.unique_faces())
        Vc = np.asarray(cm.vertices, np.float64); Fc = np.asarray(cm.faces, np.int64)
        stats["clean_verts"] = int(len(Vc)); stats["clean_nm_edges"] = _nm_edges(Fc)
        if stats["clean_nm_edges"] > 0:
            stats["self_intersect"] = None; return False, stats
        Vq, Fq = Vc, Fc
    else:
        if frac < 0.97 or stats["nonmanifold_edges"] > 0:
            stats["self_intersect"] = None; return False, stats
        Vq, Fq = np.asarray(V, np.float64), np.asarray(F, np.int64)
    try:
        from CGAL import CGAL_Polygon_mesh_processing as PMP
        from GenerateData.tools.protected_remesh_embedded import build_polyhedron
        P = build_polyhedron(Vq, np.asarray(Fq, np.int64))
        si = bool(PMP.does_self_intersect(P))
    except Exception as e:
        stats["self_intersect_err"] = repr(e); si = True
    stats["self_intersect"] = si
    return (not si), stats


def current_counts(mesh_root):
    cnt = {}
    for d in sorted(glob.glob(f"{mesh_root}/*/")):
        s = Path(d).name
        m = re.match(r"([a-z]+)\d+$", s)
        if m:
            cnt[m.group(1)] = cnt.get(m.group(1), 0) + 1
    return cnt


def existing_shapes(mesh_root):
    return {Path(d).name for d in glob.glob(f"{mesh_root}/*/") if re.match(r"[a-z]+\d+$", Path(d).name)}


def main():
    import trimesh
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", type=int, default=13)
    ap.add_argument("--mesh_root", default="TrainData/TOSCA/mesh_multilevel")
    ap.add_argument("--processed", default="TrainData/TOSCA/processed")
    ap.add_argument("--animals", default="", help="comma list to restrict (default: under-target)")
    ap.add_argument("--relax", action="store_true",
                    help="debris-drop mode: keep largest component + drop non-manifold faces, "
                         "then re-check (rescues near-perfect david/dog low-res)")
    ap.add_argument("--report", default="plans/report_augmentation_selection_2026-07-08.md")
    ap.add_argument("--out_txt", default=None)
    args = ap.parse_args()

    cur = current_counts(args.mesh_root)
    have = existing_shapes(args.mesh_root)
    restrict = [a.strip() for a in args.animals.split(",") if a.strip()]

    rows, selected = [], []
    per_animal = {}
    for animal in ANIMALS:
        c = cur.get(animal, 0)
        need = max(args.target - c, 0)
        if restrict and animal not in restrict:
            continue
        if need == 0:
            continue
        # candidate poses = processed low-res not already in the dataset
        cands = []
        for d in sorted(glob.glob(f"{args.processed}/{animal}*/")):
            s = Path(d).name
            if not re.match(rf"{animal}\d+$", s) or s in have:
                continue
            plys = glob.glob(f"{d}/mesh_low_res_*.ply")
            if plys:
                cands.append((s, plys[0]))
        good = []
        for s, ply in cands:
            try:
                m = trimesh.load(ply, process=False)
                V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
                ok, st = is_good_lowres(V, F, relax=args.relax)
            except Exception as e:
                ok, st = False, {"err": repr(e)}
            rows.append({"animal": animal, "shape": s, "ok": ok, **st})
            if ok:
                good.append((s, st))
        # rank good best-first: largest_frac desc, then vertex count desc
        good.sort(key=lambda x: (-x[1].get("largest_frac", 0), -x[1].get("n_verts", 0)))
        pick = [s for s, _ in good[:need]]
        selected += pick
        per_animal[animal] = {"current": c, "need": need, "candidates": len(cands),
                              "good": len(good), "selected": pick}
        print(f"[aug] {animal:9s} cur={c} need={need} cands={len(cands)} good={len(good)} "
              f"-> +{len(pick)}: {pick}", flush=True)

    # report
    L = ["# Augmentation selection — cascade_ladder_rf_v2 (Phase 4, 2026-07-08)", "",
         f"Target ~{args.target}/animal. Good low-res = largest comp ≥97 % + manifold + no CGAL "
         "self-intersection. Fragmented/self-intersecting SKIPPED (no alpha-wrap).", "",
         "| animal | current | need | candidates | good | selected |",
         "|---|---|---|---|---|---|"]
    for a, p in per_animal.items():
        L.append(f"| {a} | {p['current']} | {p['need']} | {p['candidates']} | {p['good']} | "
                 f"{len(p['selected'])} ({', '.join(p['selected']) or '—'}) |")
    L += ["", f"**Total selected: {len(selected)} new shapes.**", "",
          "## Rejected candidates (why)", "",
          "| shape | largest_frac | comps | nm_edges | self_intersect |",
          "|---|---|---|---|---|"]
    for r in rows:
        if r.get("ok"):
            continue
        lf = r.get("largest_frac")
        lf_s = f"{lf:.3f}" if isinstance(lf, float) else "—"
        L.append(f"| {r.get('shape','?')} | {lf_s} | {r.get('n_components','—')} | "
                 f"{r.get('nonmanifold_edges','—')} | {r.get('self_intersect','—')} |")
    Path(args.report).write_text("\n".join(L))
    print(f"\n[aug] wrote {args.report}  ({len(selected)} selected)")
    if args.out_txt:
        Path(args.out_txt).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_txt).write_text("\n".join(f"{s}" for s in selected) + "\n")
        print(f"[aug] wrote {args.out_txt}")


if __name__ == "__main__":
    main()

"""Validate the butterfly-subdivision level approach on cat0:
(1) surface similarity within-family + cross-family (low-res vs high-res),
(2) source pinning (FPS on low-res auto-preserved; embed into high-res + subdivide),
(3) mesh quality per level (min angle / <10deg / dihedral / components / nonmanifold).

Parallel + CGAL version:
  * Surface deviation uses CGAL's AABB tree (closest-point) instead of
    trimesh.proximity.closest_point -> much cheaper at multi-million-vertex
    scale.  The tree is built ONCE per target surface and queried for every
    point set (squared_distance per query).
  * The three independent build chains (low family / high family /
    high+embed family) run as parallel joblib tasks; the two cross-family
    Hausdorff queries also run in parallel.
  * Results are written to JSON and printed as a formatted report.

Run (CPU-only, via srun):
  python -u GenerateData/tosca_mesh/_validate_butterfly_levels.py --jobs 4
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import trimesh
from joblib import Parallel, delayed
from scipy.spatial import cKDTree

from GenerateData.tosca_mesh import mesh_levels_lib as mll
from GenerateData.tosca_mesh.mesh_geodesic_lib import farthest_point_sample
from GenerateData.utils.mesh_subdivision import butterfly_subdivide

OMEGA = 0.4
LOW_STEPS = 4    # 3.4k -> ~870k
HIGH_STEPS = 3   # 27.9k -> ~1.78M
N_SOURCES = 64


# --------------------------------------------------------------------------- #
#  IO / mesh helpers
# --------------------------------------------------------------------------- #
def load(path):
    m = trimesh.load(str(path), process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    return np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)


def quality(V, F, with_components=True):
    m = trimesh.Trimesh(V, F, process=False)
    ang = np.degrees(m.face_angles).min(axis=1)
    fa = m.face_adjacency
    n = m.face_normals
    if len(fa):
        dvals = np.degrees(np.arccos(np.clip((n[fa[:, 0]] * n[fa[:, 1]]).sum(1), -1, 1)))
        dih = float(dvals.mean())
        rms_dih = float(np.sqrt((dvals ** 2).mean()))
    else:
        dih = rms_dih = 0.0
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, c = np.unique(e, axis=0, return_counts=True)
    if with_components:
        try:
            nc = len(m.split(only_watertight=False))
        except Exception:
            nc = -1
    else:
        nc = None
    return dict(minang=float(ang.min()), p10=float((ang < 10).mean() * 100),
                dih=float(dih), rms_dih=rms_dih, nonm=int((c > 2).sum()), nc=nc)


def smoothness(V, F, diag):
    """L2 surface smoothness via the cotangent-Laplacian mean curvature.

    H_i = (M^{-1} L V)_i  is the discrete mean-curvature normal per vertex
    (L = cotangent Laplacian, M = barycentric mass / vertex areas).  We report
    the AREA-WEIGHTED RMS of |H| (units 1/length) and its dimensionless form
    |H|_rms * bbox_diag.  Area weighting down-weights sliver spikes.  Lower =
    smoother (less curvature oscillation)."""
    import igl
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    L = igl.cotmatrix(V, F)
    M = igl.massmatrix(V, F, igl.MASSMATRIX_TYPE_BARYCENTRIC)
    area = np.asarray(M.diagonal(), np.float64)
    a = np.where(area > 1e-20, area, np.nan)
    HN = (L @ V) / a[:, None]                 # mean-curvature normal per vertex
    h = np.linalg.norm(HN, axis=1)            # |H| (1/length); nan if area invalid
    valid = np.isfinite(h)
    w = area[valid]
    rms_H = float(np.sqrt(np.sum(w * h[valid] ** 2) / np.sum(w)))
    return dict(l2_meancurv=rms_H, l2_meancurv_dimless=rms_H * diag,
                n_invalid=int((~valid).sum()))


# --------------------------------------------------------------------------- #
#  CGAL closest-point: build the AABB tree ONCE, query many point sets
# --------------------------------------------------------------------------- #
def _open_cgal_tree(Vt, Ft):
    """Return (polyhedron, tree).  Keep BOTH alive: the AABB tree references
    the polyhedron's facets, so the polyhedron must outlive every query."""
    from CGAL.CGAL_AABB_tree import AABB_tree_Polyhedron_3_Facet_handle
    from GenerateData.tools.protected_remesh_embedded import build_polyhedron
    P = build_polyhedron(np.asarray(Vt, np.float64), np.asarray(Ft, np.int64))
    tree = AABB_tree_Polyhedron_3_Facet_handle(P.facets())
    tree.accelerate_distance_queries()
    return P, tree


def _cgal_dists(tree, Q):
    """Per-point closest-surface distance (C++ squared_distance in a tight loop)."""
    from CGAL.CGAL_Kernel import Point_3
    Q = np.asarray(Q, np.float64)
    n = len(Q)
    d2 = np.empty(n, np.float64)
    sd = tree.squared_distance
    for i in range(n):
        q = Q[i]
        d2[i] = sd(Point_3(float(q[0]), float(q[1]), float(q[2])))
    return np.sqrt(d2)


def _pct(d, diag):
    return float(d.max() / diag * 100), float(d.mean() / diag * 100)


def _build_family(V0, F0, steps, omega, pin_idx=None, pin_pos=None):
    """Build a butterfly family.  If ``pin_idx`` is given, those vertex rows are
    reset to ``pin_pos`` after every step.  Butterfly keeps input vertices as the
    LEADING rows, so a base index stays valid in every level -> the listed
    vertices are held byte-exact at ``omega>0`` (source-only pinning) while all
    other vertices follow the smoothing rule."""
    fam = [(np.asarray(V0, np.float64), np.asarray(F0, np.int64))]
    for _ in range(steps):
        v, f = butterfly_subdivide(fam[-1][0], fam[-1][1], 1, omega=omega)
        v = np.asarray(v, np.float64)
        if pin_idx is not None:
            v[pin_idx] = pin_pos
        fam.append((v, np.asarray(f, np.int64)))
    return fam


# --------------------------------------------------------------------------- #
#  Parallel tasks
# --------------------------------------------------------------------------- #
def task_family(tag, V0, F0, steps, omega, diag, src_pos=None):
    """Build a family; per-level quality; within-family surface deviation
    (coarse verts -> finest surface, one CGAL tree); optional source pinning."""
    t0 = time.time()
    fam = _build_family(V0, F0, steps, omega)
    qual = [dict(level=i, V=int(len(v)), F=int(len(f)),
                 **quality(v, f), **smoothness(v, f, diag))
            for i, (v, f) in enumerate(fam)]

    Vf, Ff = fam[-1]
    P, tree = _open_cgal_tree(Vf, Ff)          # keep P alive for all queries
    within = []
    for i, (v, _f) in enumerate(fam[:-1]):
        mx, mn = _pct(_cgal_dists(tree, v), diag)
        within.append(dict(from_level=i, V=int(len(v)), max_pct=mx, mean_pct=mn))

    pin = None
    if src_pos is not None:
        pin = [float(cKDTree(v).query(src_pos, k=1)[0].max()) for v, _f in fam]

    return dict(tag=tag, quality=qual, within=within, pin=pin,
                counts=[int(len(v)) for v, _f in fam],
                finestV=Vf, finestF=Ff, secs=time.time() - t0)


def task_high_embed(V0, F0, src_pos, steps, omega, diag):
    """Embed low-res sources into the high-res base, subdivide, and check the
    sources stay byte-exact in every high-res level."""
    t0 = time.time()
    # projection distance: low-res source -> high-res base surface (CGAL)
    P, tree = _open_cgal_tree(V0, F0)
    dproj = _cgal_dists(tree, src_pos)
    del P, tree

    Ve, Fe, sidx = mll.embed_points_in_mesh(np.asarray(V0, np.float64),
                                            np.asarray(F0, np.int64),
                                            src_pos, verbose=False)
    fam = _build_family(Ve, Fe, steps, omega)
    src_ref = Ve[sidx]
    per_level = [dict(level=i, V=int(len(v)),
                      src_max_dist=float(cKDTree(v).query(src_ref, k=1)[0].max()))
                 for i, (v, _f) in enumerate(fam)]
    return dict(n_sources=int(len(sidx)),
                proj_max_pct=float(dproj.max() / diag * 100),
                proj_mean_pct=float(dproj.mean() / diag * 100),
                per_level=per_level, secs=time.time() - t0)


def task_cross(Vt, Ft, Q, diag, label):
    """Hausdorff one-way: max/mean distance of points Q to surface (Vt, Ft)."""
    t0 = time.time()
    P, tree = _open_cgal_tree(Vt, Ft)
    mx, mn = _pct(_cgal_dists(tree, Q), diag)
    return dict(label=label, max_pct=mx, mean_pct=mn, secs=time.time() - t0)


def task_pin_compare(tag, V0, F0, steps, omega, pin_idx, pin_pos, diag):
    """SOURCE-ONLY pinning at a given omega.  Build the family twice (unpinned
    smooth vs sources-pinned), then quantify:
      * source preservation per pinned level (expect exactly 0),
      * per-level quality + L2 smoothness of the pinned family,
      * within-family nesting deviation of the pinned family (non-source coarse
        verts -> pinned finest surface),
      * pinning DISTORTION = Hausdorff(pinned finest surface, unpinned finest
        surface) both ways  -> 'does holding the sources warp the smooth surface?'
    """
    t0 = time.time()
    pin_idx = np.asarray(pin_idx, np.int64)
    pin_pos = np.asarray(pin_pos, np.float64)
    fam_u = _build_family(V0, F0, steps, omega)                       # unpinned
    fam_p = _build_family(V0, F0, steps, omega, pin_idx, pin_pos)     # pinned

    qual = [dict(level=i, V=int(len(v)), F=int(len(f)),
                 **quality(v, f, with_components=False), **smoothness(v, f, diag))
            for i, (v, f) in enumerate(fam_p)]
    src_pin = [float(cKDTree(v).query(pin_pos, k=1)[0].max()) for v, _f in fam_p]

    # within-family nesting deviation (pinned coarse verts -> pinned finest)
    Vpf, Fpf = fam_p[-1]
    Pp, treep = _open_cgal_tree(Vpf, Fpf)
    within = []
    for i, (v, _f) in enumerate(fam_p[:-1]):
        mx, mn = _pct(_cgal_dists(treep, v), diag)
        within.append(dict(from_level=i, V=int(len(v)), max_pct=mx, mean_pct=mn))
    del Pp, treep

    # distortion: pinned-finest verts -> unpinned-finest surface, and reverse
    Vuf, Fuf = fam_u[-1]
    Pu, treeu = _open_cgal_tree(Vuf, Fuf)
    p2u_mx, p2u_mn = _pct(_cgal_dists(treeu, Vpf), diag)
    del Pu, treeu
    Pp2, treep2 = _open_cgal_tree(Vpf, Fpf)
    u2p_mx, u2p_mn = _pct(_cgal_dists(treep2, Vuf), diag)
    del Pp2, treep2

    return dict(tag=tag, omega=omega, quality=qual, src_pin=src_pin, within=within,
                distortion=dict(pinned_to_unpinned_max=p2u_mx, pinned_to_unpinned_mean=p2u_mn,
                                unpinned_to_pinned_max=u2p_mx, unpinned_to_pinned_mean=u2p_mn,
                                hausdorff_max=max(p2u_mx, u2p_mx)),
                counts=[int(len(v)) for v, _f in fam_p], secs=time.time() - t0)


# --------------------------------------------------------------------------- #
def run_pin_sweep(args, Vl, Fl, Vh, Fh, diag, src_idx, src_pos, low, high):
    """Sweep omega with SOURCE-ONLY pinning; quantify smoothness vs distortion."""
    omegas = [float(x) for x in args.omegas.split(",")]
    # FPS sources directly on the high-res base verts (no embed -> no 3-split slivers)
    src_idx_h = farthest_point_sample(Vh, args.n_sources, seed=0)
    src_pos_h = Vh[src_idx_h]
    Ve = Fe = sidx = None
    if args.source_mode in ("embed", "both"):
        Ve, Fe, sidx = mll.embed_points_in_mesh(Vh, Fh, src_pos, verbose=False)
    print(f"\n[pin_sweep] omegas={omegas}  source_mode={args.source_mode}  "
          f"low_steps={args.low_steps}  high_steps={args.high_steps}  jobs={args.jobs}")
    print(f"  low family : pin {len(src_idx)} FPS source verts (base {len(Vl):,})")
    print(f"  high_fps   : pin {len(src_idx_h)} FPS-on-high-base source verts "
          f"(base {len(Vh):,}, no embed)")
    if sidx is not None:
        print(f"  high_embed : pin {len(sidx)} embedded source verts (base {len(Ve):,})")
    print(flush=True)

    jobs, meta = [], []
    for w in omegas:
        jobs.append(delayed(task_pin_compare)("low", Vl, Fl, args.low_steps, w,
                                              src_idx, src_pos, diag))
        meta.append(("low", w))
        if args.source_mode in ("fps_high", "both"):
            jobs.append(delayed(task_pin_compare)("high_fps", Vh, Fh, args.high_steps, w,
                                                  src_idx_h, src_pos_h, diag))
            meta.append(("high_fps", w))
        if args.source_mode in ("embed", "both"):
            jobs.append(delayed(task_pin_compare)("high_embed", Ve, Fe, args.high_steps, w,
                                                  sidx, Ve[sidx], diag))
            meta.append(("high_embed", w))
    t1 = time.time()
    res = Parallel(n_jobs=args.jobs, verbose=10)(jobs)
    print(f"[pin_sweep] {len(jobs)} builds done in {time.time() - t1:.1f}s", flush=True)

    print("\n=== PIN-ONLY-SOURCES SWEEP (finest level) ===")
    print("  srcPin: max source drift (expect 0).  nestMax%: non-source coarse "
          "verts off finest (barycentric-transfer error).")
    print("  distHaus%: pinned vs unpinned surface (cost of holding sources).  "
          "L2: lower = smoother.")
    hdr = (f"  {'family':11}{'omega':>6}{'srcPin':>9}{'L2(fin)':>9}"
           f"{'minAng':>8}{'<10deg':>8}{'nestMax%':>10}{'distHaus%':>11}")
    print(hdr)
    for (fam, w), r in zip(meta, res):
        qfin = r["quality"][-1]
        srcpin = max(r["src_pin"])
        nestmax = max((x["max_pct"] for x in r["within"]), default=0.0)
        print(f"  {fam:11}{w:6.2f}{srcpin:9.1e}{qfin['l2_meancurv_dimless']:9.2f}"
              f"{qfin['minang']:8.2f}{qfin['p10']:8.2f}{nestmax:10.3f}"
              f"{r['distortion']['hausdorff_max']:11.3f}")

    print("\n=== per-level L2 smoothness (dimensionless) ===")
    for (fam, w), r in zip(meta, res):
        l2s = " ".join(f"{q['l2_meancurv_dimless']:7.1f}" for q in r["quality"])
        print(f"  {fam:11} omega={w:.2f}: L2/level = [{l2s}]")

    out = dict(shape=args.shape, omegas=omegas, bbox_diag=diag,
               low_steps=args.low_steps, high_steps=args.high_steps,
               low_mesh=low["path"].name, high_mesh=high["path"].name,
               results=[dict(family=fam, **r) for (fam, w), r in zip(meta, res)])
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out_json}")
    print("DONE")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="cat0")
    ap.add_argument("--data_root", default="TrainData/TOSCA")
    ap.add_argument("--low_steps", type=int, default=LOW_STEPS)
    ap.add_argument("--high_steps", type=int, default=HIGH_STEPS)
    ap.add_argument("--omega", type=float, default=OMEGA)
    ap.add_argument("--n_sources", type=int, default=N_SOURCES)
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--mode", choices=["validate", "pin_sweep"], default="validate")
    ap.add_argument("--omegas", default="0.0,0.2,0.4",
                    help="comma-separated omega values for --mode pin_sweep")
    ap.add_argument("--source_mode", choices=["embed", "fps_high", "both"], default="both",
                    help="pin_sweep high-family sources: 3-split embed of low-res FPS "
                         "sources (embed), FPS directly on high-res base verts (fps_high), "
                         "or both")
    ap.add_argument("--out_json", default="GenerateData/tosca_mesh/_butterfly_cat0_validation.json")
    args = ap.parse_args()

    DATA = Path(args.data_root)
    meshes = mll.list_shape_meshes(args.shape, DATA)
    low = min(meshes, key=lambda m: m["n_verts"])
    high = sorted(meshes, key=lambda m: m["n_verts"])[1]
    print(f"shape={args.shape}  omega={args.omega}  low_steps={args.low_steps}  "
          f"high_steps={args.high_steps}  jobs={args.jobs}")
    print(f"low-res : {low['path'].name} ({low['n_verts']:,})")
    print(f"high-res: {high['path'].name} ({high['n_verts']:,})", flush=True)
    Vl, Fl = load(low["path"])
    Vh, Fh = load(high["path"])
    allv = np.vstack([Vl, Vh])
    diag = float(np.linalg.norm(allv.max(0) - allv.min(0)))

    src_idx = farthest_point_sample(Vl, args.n_sources, seed=0)
    src_pos = Vl[src_idx]

    if args.mode == "pin_sweep":
        run_pin_sweep(args, Vl, Fl, Vh, Fh, diag, src_idx, src_pos, low, high)
        return

    # --- stage 1: 3 independent build+eval chains in parallel ---
    print("\n[stage 1] building families (low / high / high+embed) in parallel ...",
          flush=True)
    t1 = time.time()
    low_r, high_r, he_r = Parallel(n_jobs=min(args.jobs, 3), verbose=10)([
        delayed(task_family)("low", Vl, Fl, args.low_steps, args.omega, diag, src_pos),
        delayed(task_family)("high", Vh, Fh, args.high_steps, args.omega, diag, None),
        delayed(task_high_embed)(Vh, Fh, src_pos, args.high_steps, args.omega, diag),
    ])
    print(f"[stage 1] done in {time.time() - t1:.1f}s "
          f"(low={low_r['secs']:.1f}s high={high_r['secs']:.1f}s "
          f"embed={he_r['secs']:.1f}s)", flush=True)

    # --- stage 2: cross-family Hausdorff (both directions) in parallel ---
    print("\n[stage 2] cross-family Hausdorff (both directions) ...", flush=True)
    t2 = time.time()
    cross = Parallel(n_jobs=2, verbose=10)([
        delayed(task_cross)(high_r["finestV"], high_r["finestF"],
                            low_r["finestV"], diag, "low_fam -> high_fam surface"),
        delayed(task_cross)(low_r["finestV"], low_r["finestF"],
                            high_r["finestV"], diag, "high_fam -> low_fam surface"),
    ])
    print(f"[stage 2] done in {time.time() - t2:.1f}s", flush=True)

    # ----------------------------------------------------------------- report
    print("\n=== MESH QUALITY + L2 SMOOTHNESS ===")
    print("  (L2 = area-weighted RMS |mean curvature| x bbox_diag; lower = smoother)")
    for tag, r in (("low", low_r), ("high", high_r)):
        for q in r["quality"]:
            print(f"  {tag}+{q['level']}: V={q['V']:>9,}  min_ang={q['minang']:6.2f}  "
                  f"<10deg={q['p10']:5.2f}%  dih(mean/rms)={q['dih']:5.2f}/{q['rms_dih']:5.2f}  "
                  f"L2={q['l2_meancurv_dimless']:8.2f}  comps={q['nc']}  nonmanf={q['nonm']}")

    print("\n=== WITHIN-FAMILY surface deviation (coarse verts -> finest surface, %bbox) ===")
    for tag, r in (("low", low_r), ("high", high_r)):
        topi = len(r["counts"]) - 1
        for w in r["within"]:
            print(f"  {tag}+{w['from_level']} (V={w['V']:,}) -> {tag}+{topi} surface: "
                  f"max={w['max_pct']:.3f}% mean={w['mean_pct']:.3f}%")

    print("\n=== CROSS-FAMILY surface similarity (Hausdorff both ways, %bbox) ===")
    for c in cross:
        print(f"  {c['label']}: max={c['max_pct']:.3f}% mean={c['mean_pct']:.3f}%")
    haus = max(c["max_pct"] for c in cross)
    print(f"  symmetric Hausdorff ~ {haus:.3f}% bbox  "
          f"(low => families agree => mixable)")

    print(f"\n=== SOURCE PINNING (FPS on low-res, n={args.n_sources}) ===")
    print("  low-res family: source max-dist-to-nearest-vertex per level = "
          f"{[f'{x:.1e}' for x in low_r['pin']]}  (0 => exact/auto-preserved)")
    print(f"  embed low-res sources into high-res: projection dist "
          f"max={he_r['proj_max_pct']:.3f}% mean={he_r['proj_mean_pct']:.3f}% bbox")
    for p in he_r["per_level"]:
        print(f"  high-res+embed +{p['level']}: V={p['V']:,}  "
              f"source max-dist={p['src_max_dist']:.1e} (0 => preserved)")

    # ----------------------------------------------------------------- json
    out = dict(
        shape=args.shape, omega=args.omega,
        low_steps=args.low_steps, high_steps=args.high_steps,
        n_sources=args.n_sources, bbox_diag=diag,
        low_mesh=low["path"].name, high_mesh=high["path"].name,
        low={k: low_r[k] for k in ("quality", "within", "pin", "counts", "secs")},
        high={k: high_r[k] for k in ("quality", "within", "counts", "secs")},
        cross_family=cross,
        high_embed={k: he_r[k] for k in ("n_sources", "proj_max_pct",
                                         "proj_mean_pct", "per_level", "secs")},
        symmetric_hausdorff_pct=haus,
    )
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"\nwrote {args.out_json}")
    print("DONE")


if __name__ == "__main__":
    main()

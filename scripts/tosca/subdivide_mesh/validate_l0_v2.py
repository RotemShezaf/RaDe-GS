#!/usr/bin/env python3
"""validate_l0_v2.py — independent validator for a cascade_ladder_rf_v2 shape
(plan_cascade_ladder_rf_v2_2026-07-08). Reads ONLY the saved files.

Covers the cascade_ladder_rf metrics PLUS the two v2 invariants:
  NESTING     each level's L0-vertex set ⊆ the finer level's set ⊆ L0 (exact subset
              chain — the property that lets sources be FPS'd on the coarsest level).
  SOURCES     the FPS source L0-indices are present in EVERY level.

Per level: onL0, Hausdorff (both ways), new-boundary-frac, folds (miswound), slivers,
non-manifold, degenerate, components, shortcuts (sc>20 via L0 D0), geodesic self0/Inf/
source-symmetry/triangle-ineq/bary-transfer error. L0 is the in-shape level_0 (remeshed).

Usage:
    python scripts/tosca/subdivide_mesh/validate_l0_v2.py --shape wolf0 \
        --root TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2
"""
from __future__ import annotations
import argparse, json, sys, os, glob, re
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)

from scripts.tosca.subdivide_mesh.validate_decimate_l0 import (
    min_angles_deg, n_components, n_boundary_loops, boundary_vertex_mask, sample_face_points,
)


def _level_key(d: Path):
    """Finest→coarsest by VERTEX COUNT (descending). The nesting chain is purely by size:
    L0's finer extras (level_ex*, >217600) precede the core level_1..7 (217600..3400).
    (Sorting by the level index would wrongly place the 870k/435k extras after level_7.)"""
    return -int(d.name.split("_v")[-1])


_CORE_RE = re.compile(r"^level_(\d+)_v\d+$")


def _core_idx(d: Path):
    """Core level index N of ``level_<N>_v<count>`` (None for the level_ex* extras)."""
    m = _CORE_RE.match(d.name)
    return int(m.group(1)) if m else None


def main() -> int:
    import trimesh
    from scipy.spatial import cKDTree
    from GenerateData.tosca_mesh.mesh_geodesic_lib import barycentric_transfer
    from GenerateData.tosca_mesh.project_levels_onto_L0 import L0Projector

    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", required=True)
    ap.add_argument("--root", default="TrainData/TOSCA/mesh_multilevel_subset_cascade_ladder_rf_v2")
    ap.add_argument("--tri_samples", type=int, default=200000)
    ap.add_argument("--haus_l0_samples", type=int, default=60000)
    ap.add_argument("--max_boundary_frac", type=float, default=0.04)
    ap.add_argument("--levels", default="",
                    help="comma/space-separated CORE level indices to validate (e.g. '8,9'). "
                         "Default = every non-L0 level. When set, the nesting chain is seeded "
                         "from the level immediately FINER than the first selected one (those "
                         "finer levels were validated by the full run) and the report is "
                         "written to a level-scoped JSON so validate_v2.json is not clobbered.")
    args = ap.parse_args()

    sel_levels = None
    if args.levels.strip():
        sel_levels = {int(x) for x in args.levels.replace(",", " ").split()}

    sdir = Path(args.root) / args.shape
    l0dir = next(sdir.glob("level_0_v*"))
    m0 = trimesh.load(str(l0dir / "mesh.ply"), process=False)
    V0 = np.asarray(m0.vertices, np.float64); F0 = np.asarray(m0.faces, np.int64)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    gz0 = np.load(l0dir / "gt_geodesic.npz")
    D0 = gz0["dvert"].astype(np.float64)
    pool_l0 = gz0["source_level0_indices"].astype(np.int64)
    l0tree = cKDTree(V0)
    l0_loops, _ = n_boundary_loops(F0)
    l0_bmask = boundary_vertex_mask(F0, len(V0))
    print(f"[build CGAL tree over {len(F0):,} L0 faces ...]", flush=True)
    proj = L0Projector(V0, F0, verbose=False)
    rng = np.random.default_rng(0)
    l0_samp = V0[rng.choice(len(V0), min(args.haus_l0_samples, len(V0)), replace=False)]

    levels = sorted([d for d in sdir.glob("level_*_v*") if not d.name.startswith("level_0_")],
                    key=_level_key)

    # --levels: validate only the selected CORE levels. The nesting chain still needs a
    # starting set, so seed prev_set from the level immediately FINER than the first
    # selected one (one cheap KD query — no Hausdorff/CGAL work for the skipped levels).
    prev_set = set(int(i) for i in range(len(V0)))    # L0 index set (finest ancestor)
    if sel_levels is not None:
        keep = [i for i, d in enumerate(levels) if _core_idx(d) in sel_levels]
        if not keep:
            print(f"[validate_v2] {args.shape}: no level matches --levels {sorted(sel_levels)} "
                  f"(have {[d.name for d in levels]})")
            return 2
        first = min(keep)
        if first > 0:
            seed = levels[first - 1]
            m_s = trimesh.load(str(seed / "mesh.ply"), process=False)
            _, seed_l0 = l0tree.query(np.asarray(m_s.vertices, np.float64), k=1)
            prev_set = set(int(i) for i in seed_l0)
            print(f"[validate_v2] nesting chain seeded from {seed.name} "
                  f"({len(prev_set):,} L0 indices)")
        levels = levels[first:]

    print(f"=== validate_v2 {args.shape}  ({len(levels)} non-L0 levels, L0={len(V0):,}) "
          f"bbox_diag={diag:.2f} L0_loops={l0_loops}"
          f"{'  levels=' + str(sorted(sel_levels)) if sel_levels else ''} ===")
    hdr = (f"{'level':>16} {'V':>8} {'onL0%':>8} {'hausMx%':>8} {'nest_esc':>8} {'src_ok':>6} "
           f"{'nBnd%':>6} {'folds':>5} {'<10d%':>6} {'minAng':>6} {'nm':>3} {'cmp':>3} "
           f"{'sc>20':>5} {'inf%':>5} {'symm':>7} {'triV':>5} {'baryE':>7} {'OK':>3}")
    print(hdr); print("-" * len(hdr))

    all_ok, rows = True, []
    for ld in levels:
        m = trimesh.load(str(ld / "mesh.ply"), process=False)
        V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
        if sel_levels is not None and _core_idx(ld) not in sel_levels:
            # not selected: only advance the nesting chain (cheap), no metrics/report
            _, l0idx_skip = l0tree.query(V, k=1)
            prev_set = set(int(i) for i in l0idx_skip)
            continue
        gz = np.load(ld / "gt_geodesic.npz"); dvert = gz["dvert"].astype(np.float64)
        src_loc = gz["source_vertex_indices"].astype(np.int64)
        bz = np.load(ld / "bary_map.npz")
        fv = bz["face_vertices"].astype(np.int64); bw = bz["bary_weights"].astype(np.float64)

        dvv, l0idx = l0tree.query(V, k=1)
        onl0 = dvv.max() / diag * 100
        cur_set = set(int(i) for i in l0idx)
        nest_esc = len(cur_set - prev_set)               # verts NOT in the finer level
        prev_set = cur_set                               # chain: next must be ⊆ this
        src_ok = set(int(s) for s in pool_l0) <= cur_set

        _, dfs, _ = proj.project(sample_face_points(V, F))
        _, dl0, _ = trimesh.proximity.closest_point(trimesh.Trimesh(V, F, process=False), l0_samp)
        haus = max(dfs.max(), dl0.max()) / diag * 100

        e = np.unique(np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1), axis=0)
        chord = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
        ratio = np.abs(D0[:, l0idx[e[:, 0]]] - D0[:, l0idx[e[:, 1]]]).max(0) / np.maximum(chord, 1e-9)
        sc20 = int((ratio > 20).sum())
        loops, _ = n_boundary_loops(F)
        bm = boundary_vertex_mask(F, len(V)); new_b = bm & (~l0_bmask[l0idx])
        new_bnd_frac = float(new_b.sum()) / float(len(V))
        dd = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        _, di, dc = np.unique(dd, axis=0, return_inverse=True, return_counts=True)
        folds = int((dc[di] > 1).sum())
        de = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
        _, cnt = np.unique(de, axis=0, return_counts=True); nm = int((cnt > 2).sum())
        comp = int(n_components(F, len(V)))
        ang = min_angles_deg(V, F); sl10 = float((ang < 10).mean()*100); mina = float(ang.min())

        self0 = float(np.abs(dvert[np.arange(len(src_loc)), src_loc]).max())
        infpct = float((~np.isfinite(dvert)).mean()*100)
        S = dvert[:, src_loc]; symm = float(np.abs(S - S.T).max())
        nS = dvert.shape[0]
        xs = rng.integers(0, dvert.shape[1], min(args.tri_samples, dvert.shape[1]))
        ii = rng.integers(0, nS, len(xs)); jj = rng.integers(0, nS, len(xs))
        tri_viol = int((np.abs(dvert[ii, xs] - dvert[jj, xs]) > S[ii, jj] + 1e-4).sum())
        db = barycentric_transfer(D0, fv, bw); db[:, src_loc] = D0[:, pool_l0]
        bary_err = float(np.abs(db - dvert).max())

        ok = (onl0 < 1e-3 and nest_esc == 0 and src_ok and sc20 == 0
              and new_bnd_frac <= args.max_boundary_frac and folds == 0 and nm == 0
              and self0 < 1e-4 and infpct == 0.0 and symm < 1e-2 and tri_viol == 0
              and bary_err < 5e-2)
        all_ok = all_ok and ok
        rows.append({"level": ld.name, "V": int(len(V)), "onL0_max_pct": onl0,
                     "haus_max_pct": haus, "nest_escapees": nest_esc, "sources_subset": bool(src_ok),
                     "new_boundary_frac": new_bnd_frac, "folds": folds, "sliver10_pct": sl10,
                     "min_angle": mina, "nm": nm, "comp": comp, "sc20": sc20, "inf_pct": infpct,
                     "symm": symm, "tri_viol": tri_viol, "bary_err": bary_err, "ok": bool(ok)})
        print(f"{ld.name:>16} {len(V):>8} {onl0:>8.1e} {haus:>8.4f} {nest_esc:>8} "
              f"{'Y' if src_ok else 'N':>6} {new_bnd_frac*100:>6.2f} {folds:>5} {sl10:>6.2f} "
              f"{mina:>6.3f} {nm:>3} {comp:>3} {sc20:>5} {infpct:>5.1f} {symm:>7.1e} {tri_viol:>5} "
              f"{bary_err:>7.1e} {'OK' if ok else 'XX':>3}")

    print(f"\n[validate_v2] {args.shape}: {'ALL PASS' if all_ok else 'FAILURES'}")
    out = (sdir / f"validate_v2_levels_{'_'.join(str(x) for x in sorted(sel_levels))}.json"
           if sel_levels else sdir / "validate_v2.json")
    out.write_text(json.dumps({"shape": args.shape, "root": args.root, "all_ok": bool(all_ok),
                               "levels_filter": sorted(sel_levels) if sel_levels else None,
                               "l0_verts": int(len(V0)), "l0_loops": int(l0_loops),
                               "bbox_diag": float(diag), "levels": rows}, indent=1))
    print(f"[validate_v2] wrote {out}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

"""Validation for the multi-level mesh hierarchy.

Two families of checks:

1. **Sliver triangles** — per-level minimum-angle distribution. Decimation can
   produce near-degenerate triangles that hurt cotangent normals / any later
   geodesic work; we report the worst angle and the fraction of faces below a
   set of thresholds.
2. **Nesting containment** — every coarser level's vertices must be a strict
   subset of the level above (and of level 0), with exact position agreement.
   This is the invariant that makes geodesic transfer pure index subsetting.

Usable both in-memory (on the ``levels`` list from
:func:`mesh_levels_lib.build_level_hierarchy`, for tests) and on a saved shape
directory (for the CLI / batch validation).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import trimesh

SLIVER_THRESHOLDS = (0.1, 1.0, 5.0, 10.0, 20.0)


# ---------------------------------------------------------------------------
#  Sliver triangles
# ---------------------------------------------------------------------------

def triangle_angle_stats(V: np.ndarray, F: np.ndarray) -> Dict:
    """Minimum-angle distribution (degrees) for a triangle mesh."""
    if len(F) == 0:
        return {"n_faces": 0, "min_angle": None, "median_min_angle": None}
    m = trimesh.Trimesh(vertices=np.asarray(V, np.float64),
                        faces=np.asarray(F, np.int64), process=False)
    min_ang = np.degrees(m.face_angles).min(axis=1)
    out = {
        "n_faces": int(len(F)),
        "min_angle": float(min_ang.min()),
        "median_min_angle": float(np.median(min_ang)),
    }
    for t in SLIVER_THRESHOLDS:
        out[f"frac_below_{t:g}deg"] = float((min_ang < t).mean())
    return out


# ---------------------------------------------------------------------------
#  General mesh quality
# ---------------------------------------------------------------------------

def mesh_quality_stats(V: np.ndarray, F: np.ndarray) -> Dict:
    """Topology / degeneracy / connectivity quality for a triangle mesh."""
    V = np.asarray(V, np.float64)
    F = np.asarray(F, np.int64)
    m = trimesh.Trimesh(vertices=V, faces=F, process=False)
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    dup_idx = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    sortedF = np.sort(F, axis=1)
    _, counts = np.unique(sortedF, axis=0, return_counts=True)
    used = np.unique(F)
    try:
        n_comp = int(len(m.split(only_watertight=False)))
    except Exception:
        n_comp = -1
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _, ec = np.unique(e, axis=0, return_counts=True)
    return {
        "n_verts": int(len(V)),
        "n_faces": int(len(F)),
        "area": float(area.sum()),
        "n_degenerate_faces": int((dup_idx | (area <= 0.0)).sum()),
        "n_duplicate_faces": int((counts > 1).sum()),
        "n_unreferenced_verts": int(len(V) - len(used)),
        "n_components": n_comp,
        "n_boundary_edges": int((ec == 1).sum()),
        "n_nonmanifold_edges": int((ec > 2).sum()),
        "is_watertight": bool(m.is_watertight),
        "is_winding_consistent": bool(m.is_winding_consistent),
        "euler_number": int(m.euler_number),
    }


# ---------------------------------------------------------------------------
#  Boundary (open-hole) preservation
# ---------------------------------------------------------------------------

def boundary_vertices(F: np.ndarray) -> np.ndarray:
    """Vertex indices lying on a boundary edge (edge incident to one face)."""
    F = np.asarray(F, np.int64)
    if len(F) == 0:
        return np.empty(0, np.int64)
    e = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    uq, c = np.unique(e, axis=0, return_counts=True)
    be = uq[c == 1]
    return np.unique(be) if len(be) else np.empty(0, np.int64)


def check_boundary_preserved(levels: List[Dict]) -> Dict:
    """Verify the genuine holes match across levels: the boundary VERTEX SET
    (mapped to level-0 indexing) is identical at every level.

    Because ``boundary_vertex_deletion=False`` keeps every boundary vertex at
    each decimation, all levels must share L0's exact boundary — i.e. no hole is
    closed or opened by remeshing/decimation.
    """
    out: Dict = {"ok": True, "levels": []}
    ref = None
    for lv in levels:
        bv = boundary_vertices(lv["F"])
        bv_l0 = set(np.asarray(lv["to_level0"], np.int64)[bv].tolist())
        if ref is None:
            ref = bv_l0
        ok = (bv_l0 == ref)
        out["levels"].append({"level": lv["level"], "n_boundary_verts": len(bv_l0),
                              "matches_L0": bool(ok)})
        out["ok"] = out["ok"] and ok
    return out


# ---------------------------------------------------------------------------
#  Nesting containment
# ---------------------------------------------------------------------------

def check_nesting(levels: List[Dict], pos_atol: float = 1e-6) -> Dict:
    """Verify Lk verts ⊆ Lk-1 ⊆ … ⊆ L0 with exact positions.

    ``levels`` is the list returned by ``build_level_hierarchy`` (each item has
    ``V``, ``to_level0``). Returns a report dict with ``ok`` and per-level info.
    """
    V0 = np.asarray(levels[0]["V"], np.float64)
    n0 = len(V0)
    report: Dict = {"ok": True, "n_levels": len(levels), "levels": []}
    prev_set: Optional[set] = None
    for lv in levels:
        k = lv["level"]
        to0 = np.asarray(lv["to_level0"], np.int64)
        Vk = np.asarray(lv["V"], np.float64)
        rec: Dict = {"level": k, "n_verts": int(len(Vk))}

        # indices in range
        in_range = bool(to0.min() >= 0 and to0.max() < n0) if len(to0) else True
        # unique indices (true subset, no duplicates)
        unique = bool(len(np.unique(to0)) == len(to0))
        # position agreement Vk == V0[to0]
        if len(to0):
            pos_err = float(np.abs(Vk - V0[to0]).max())
        else:
            pos_err = 0.0
        pos_ok = pos_err <= pos_atol
        # containment in the level above
        cur_set = set(to0.tolist())
        contained = True if prev_set is None else cur_set.issubset(prev_set)

        rec.update(in_range=in_range, unique=unique, pos_max_err=pos_err,
                   pos_ok=pos_ok, contained_in_above=contained)
        ok = in_range and unique and pos_ok and contained
        rec["ok"] = ok
        report["ok"] = report["ok"] and ok
        report["levels"].append(rec)
        prev_set = cur_set
    return report


# ---------------------------------------------------------------------------
#  Disk-based validation of a saved shape
# ---------------------------------------------------------------------------

def load_saved_levels(shape_dir) -> List[Dict]:
    """Load all saved levels: list of ``{level, V, F, source_local, to_level0}``.

    Subset-QEM model: each level's vertices are an exact subset of L0;
    ``to_level0`` are the L0 indices of the survivors (``source_local`` the local
    indices of the pinned sources). Geodesic transfer is ``D0[:, to_level0]``.
    """
    shape_dir = Path(shape_dir)
    manifest = json.loads((shape_dir / "manifest.json").read_text())
    levels = []
    for rec in manifest["levels"]:
        ldir = shape_dir / rec["dir"]
        m = trimesh.load(str(ldir / "mesh.ply"), process=False)
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(tuple(m.geometry.values()))
        sl = np.empty(0, np.int64)
        smp = ldir / "source_map.npz"
        if smp.exists():
            sl = np.load(smp)["source_local"]
        to0 = None
        lmp = ldir / "level_map.npz"
        if lmp.exists():
            to0 = np.load(lmp)["to_level0"]
        levels.append({"level": rec["level"],
                       "V": np.asarray(m.vertices, np.float64),
                       "F": np.asarray(m.faces, np.int64),
                       "source_local": sl, "to_level0": to0})
    return levels


def validate_shape(shape_dir, *, sliver_max_below_1deg: float = 0.02,
                   write: bool = True, verbose: bool = True) -> Dict:
    """Validate a saved shape directory; returns + (optionally) writes a report.

    ``sliver_max_below_1deg`` is the fraction of faces with min-angle < 1° above
    which a level is flagged (warning, not hard failure).
    """
    shape_dir = Path(shape_dir)
    levels = load_saved_levels(shape_dir)
    sources = None
    spath = shape_dir / "sources.npz"
    if spath.exists():
        sz = np.load(spath)
        sources = sz["source_positions"]

    # L0 (level 0, = L0e with embedded sources) for the on-surface displacement check.
    V0 = next((lv["V"] for lv in levels if lv["level"] == 0), None)
    from scipy.spatial import cKDTree
    L0tree = cKDTree(V0) if V0 is not None else None
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0))) if V0 is not None else 1.0

    rows = []
    surf_ok = True
    sources_ok = True
    disp_ok = True
    for lv in levels:
        st = triangle_angle_stats(lv["V"], lv["F"])
        q = mesh_quality_stats(lv["V"], lv["F"])
        sl = np.asarray(lv["source_local"], np.int64)
        src_exact = bool(len(sl) == 0 or sources is None
                         or np.allclose(lv["V"][sl], sources, atol=1e-6))
        # displacement: remesh verts should sit close to an ORIGINAL L0 vertex
        # (so the barycentric geodesic transfer is near-exact). Flag if max > 1% bbox.
        if L0tree is not None and lv["level"] != 0:
            dd, _ = L0tree.query(lv["V"], k=1)
            disp_max = float(dd.max() / diag * 100); disp_mean = float(dd.mean() / diag * 100)
        else:
            disp_max = disp_mean = 0.0
        disp_level_ok = disp_max <= 1.0
        # smoothness: mean dihedral angle between adjacent faces
        try:
            mt = trimesh.Trimesh(lv["V"], lv["F"], process=False)
            fa = mt.face_adjacency; n = mt.face_normals
            dihedral_mean = float(np.degrees(np.arccos(np.clip(
                (n[fa[:, 0]] * n[fa[:, 1]]).sum(1), -1, 1))).mean()) if len(fa) else 0.0
        except Exception:
            dihedral_mean = -1.0
        # surface flag: too many near-degenerate slivers
        flagged = (st.get("frac_below_1deg", 0.0) or 0.0) > sliver_max_below_1deg
        if flagged:
            surf_ok = False
        if not src_exact:
            sources_ok = False
        if not disp_level_ok:
            disp_ok = False
        rows.append({"level": lv["level"], "n_verts": int(len(lv["V"])),
                     "n_faces": st["n_faces"], "min_angle": st["min_angle"],
                     "frac_below_1deg": st.get("frac_below_1deg", 0.0),
                     "frac_below_10deg": st.get("frac_below_10deg", 0.0),
                     "dihedral_mean": dihedral_mean,
                     "n_components": q["n_components"],
                     "n_nonmanifold_edges": q["n_nonmanifold_edges"],
                     "disp_to_l0_max_pct": disp_max, "disp_to_l0_mean_pct": disp_mean,
                     "sources_exact": src_exact, "n_sources": int(len(sl))})

    report = {
        "shape": shape_dir.name,
        "ok": bool(surf_ok and sources_ok and disp_ok),
        "surface_ok": bool(surf_ok),
        "sources_exact_ok": bool(sources_ok),
        "displacement_ok": bool(disp_ok),
        "decimation": "protected_remesh", "geodesic_transfer": "barycentric",
        "levels": rows,
    }
    if write:
        (shape_dir / "mesh_validation.json").write_text(json.dumps(report, indent=2))
    if verbose:
        _print_report(report)
    return report


def _print_report(report: Dict) -> None:
    print(f"\n=== mesh validation: {report['shape']} (protected remesh) ===")
    print(f"surface_ok={report['surface_ok']}  sources_exact_ok={report['sources_exact_ok']}  "
          f"displacement_ok={report.get('displacement_ok')}")
    print(f"{'lvl':>3} {'verts':>9} {'faces':>9} {'min_ang':>8} {'dihed':>6} {'<1deg%':>7} "
          f"{'<10deg%':>8} {'comps':>6} {'nonmanf':>8} {'dispL0%':>8} {'src_exact':>9} {'nsrc':>5}")
    for r in report["levels"]:
        print(f"{r['level']:>3} {r['n_verts']:>9} {r['n_faces']:>9} {r['min_angle']:>8.3f} "
              f"{r.get('dihedral_mean', -1):>6.2f} "
              f"{r['frac_below_1deg']*100:>7.3f} {r['frac_below_10deg']*100:>8.3f} "
              f"{r['n_components']:>6} {r['n_nonmanifold_edges']:>8} "
              f"{r.get('disp_to_l0_max_pct', 0):>8.3f} "
              f"{str(r['sources_exact']):>9} {r['n_sources']:>5}")

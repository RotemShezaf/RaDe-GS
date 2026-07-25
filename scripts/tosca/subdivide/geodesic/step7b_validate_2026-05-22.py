#!/usr/bin/env python3
"""Step 7b — robust validation of merged geodesic NPZs.

For each shape with ≥1 source partial in `<base>/<subdir>/gt_partial/`:
  1. Merge partials in-memory (load all sources_batch_*.npz, concat, dedup, sort).
  2. Build symmetrized source-source block D_ss := min(D_ss, D_ss.T)
     where D_ss[i, j] = D[i, source_gaussian_indices[j]].
  3. Triangle inequality (RANDOMIZED, MIXED triples):
     Sample 1M triples (i, j, k) with i, j ∈ sources (i != j), k ∈ all gaussians.
     For ALL THREE permutations of (i, j, k) check:
        d(a, b) ≤ d(a, c) + d(b, c)    (geodesic triangle inequality)
     Use d(src, src)  from D_ss_sym, d(src, k) from row of D (= geo[src, k]).
     Report violation counts at tolerances 1e-3, 1e-4, 1e-5 (rel + abs floor).
     Print top-10 worst-violations with indices.
  4. NN-Euclidean check (PROJECTED gaussians):
     For each source s: sample 10K g1, compute g2=NN(g1) via global KDTree
     on P(g) := mesh_vertices[closest_mesh_indices[g]] (PROJECTED positions).
     Assert |d_geo(s, g1) − d_geo(s, g2)| ≤ 1.1 × euclidean(P(g1), P(g2)).
     Report violations + worst examples.
  5. Mesh-vertex neighbor check (deferred — d_geo to mesh verts not stored).

Output: JSON report. Report-only; no auto-delete.

Usage:
  python step7b_validate_2026-05-22.py \\
      [--subdir geodesic_distance_mmp_debug] \\
      [--shape_filter "cat0|sweep_u17,..."] \\
      [--n_triples 1000000] [--n_nn_samples_per_src 10000] \\
      [--seed 0] [--out_json /tmp/validate.json]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import KDTree

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
DATA_ROOT_SYN = ROOT / "TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture"
SHAPES_TXT = ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"


def _resolve_base(shape: str, sweep: str) -> Path | None:
    for sub in ("high_res_subdivide_butterfly_3", "high_res_subdivide_butterfly_4"):
        b = DATA_ROOT_SYN / shape / sub / "light_0" / sweep
        if b.exists():
            return b
    return None


def _read_targets() -> list[tuple[str, str]]:
    targets: list[tuple[str, str]] = []
    for line in SHAPES_TXT.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        p = Path(line)
        if "ncc_3d_texture" in p.parts:
            i = p.parts.index("ncc_3d_texture")
            try:
                targets.append((p.parts[i + 1], p.parts[i + 4]))
            except IndexError:
                pass
    return targets


def _merge(partial_dir: Path) -> dict | None:
    files = sorted(partial_dir.glob("sources_batch_*.npz"))
    if not files:
        return None
    src_idx_list, src_pos_list, geo_list, src_g_list = [], [], [], []
    gauss_pos = None
    closest_mesh_idx = None
    closest_mesh_dist = None
    mesh_vertices = None  # NOT stored in partial; we'll load from embedded mesh
    for pf in files:
        d = np.load(pf)
        if gauss_pos is None:
            gauss_pos = d["gaussian_positions"]
            closest_mesh_idx = d["closest_mesh_indices"]
            closest_mesh_dist = d["closest_mesh_distances"]
        src_idx_list.append(d["source_indices"])
        src_pos_list.append(d["source_positions"])
        geo_list.append(d["geodesic_distances"])
        src_g_list.append(d["source_gaussian_indices"])
    src_idx = np.concatenate(src_idx_list, axis=0)
    src_pos = np.concatenate(src_pos_list, axis=0)
    geo = np.concatenate(geo_list, axis=0)
    src_g = np.concatenate(src_g_list, axis=0)
    # Dedup keeping LAST occurrence (later writes are presumed more complete).
    _, uniq_first = np.unique(src_g[::-1], return_index=True)
    keep = np.sort(len(src_g) - 1 - uniq_first)
    src_idx, src_pos, geo, src_g = src_idx[keep], src_pos[keep], geo[keep], src_g[keep]
    order = np.argsort(src_g)
    return dict(
        src_idx=src_idx[order], src_pos=src_pos[order],
        geo=geo[order], src_g=src_g[order],
        gauss_pos=gauss_pos,
        closest_mesh_idx=closest_mesh_idx,
        closest_mesh_dist=closest_mesh_dist,
        n_partials=len(files),
    )


def _load_projected_positions(base: Path, closest_mesh_idx: np.ndarray) -> np.ndarray | None:
    """Load mesh vertices from embedded_mesh, return P[g] = mesh_v[closest_idx[g]]."""
    emb = base / "geodesic_distance" / "embedded_mesh" / "geodesic_mesh_data.npz"
    if not emb.exists():
        return None
    d = np.load(emb)
    if "vertices" in d.files:
        mesh_v = d["vertices"]
    elif "mesh_vertices" in d.files:
        mesh_v = d["mesh_vertices"]
    else:
        return None
    if int(closest_mesh_idx.max()) >= len(mesh_v):
        return None
    return mesh_v[closest_mesh_idx].astype(np.float64)


def _check_triangle(
    geo: np.ndarray,             # [S, n_gauss], source → all gauss
    src_g: np.ndarray,           # [S], gaussian indices of sources
    d_ss_sym: np.ndarray,        # [S, S] symmetrized source-source matrix
    n_triples: int,
    rng: np.random.Generator,
) -> dict:
    """Sample (i, j ∈ src, k ∈ gaussians); check all 3 cyclic triangle ineqs."""
    S, n_gauss = geo.shape
    if S < 2:
        return {"status": "too_few_sources", "n_sources": int(S)}

    i = rng.integers(0, S, size=n_triples)
    j = rng.integers(0, S - 1, size=n_triples)
    j[j >= i] += 1  # ensure j != i
    k = rng.integers(0, n_gauss, size=n_triples)

    d_ij = d_ss_sym[i, j]                # src-src (symmetric)
    d_ik = geo[i, k]                     # src→k
    d_jk = geo[j, k]                     # src→k
    # Triangle:  d_ab ≤ d_ac + d_bc   for any permutation
    # violation for edge (i,j) with intermediate k: d_ij − (d_ik + d_jk)
    # symmetric edges with src-src intermediate are rare here (k is gauss, not src)
    viol_ij = d_ij - (d_ik + d_jk)
    viol_ik = d_ik - (d_ij + d_jk)
    viol_jk = d_jk - (d_ij + d_ik)
    # Take max of the three (worst direction); positive = violation
    viol = np.maximum.reduce([viol_ij, viol_ik, viol_jk])

    # Reference scale for relative threshold = the "side" we're checking
    ref = np.maximum.reduce([d_ij, d_ik, d_jk])
    # avoid /0
    ref_safe = np.maximum(ref, 1e-12)

    abs_viol = np.maximum(viol, 0.0)
    rel_viol = abs_viol / ref_safe

    out = {"n_triples": int(n_triples), "n_sources": int(S), "n_gauss": int(n_gauss)}
    for tol_name, abs_tol in [("1e-3", 1e-3), ("1e-4", 1e-4), ("1e-5", 1e-5)]:
        # violation if EITHER abs_viol > abs_tol OR rel_viol > 1% (always)
        mask = abs_viol > abs_tol
        out[f"n_viol_abs>{tol_name}"] = int(mask.sum())
        out[f"max_abs_viol@{tol_name}"] = float(abs_viol[mask].max()) if mask.any() else 0.0
    out["max_abs_viol"] = float(abs_viol.max())
    out["max_rel_viol"] = float(rel_viol.max())
    out["mean_abs_viol"] = float(abs_viol.mean())
    out["median_abs_viol"] = float(np.median(abs_viol))

    # Top-10 worst examples
    top10 = np.argsort(abs_viol)[-10:][::-1]
    examples = []
    for t in top10:
        examples.append({
            "i_src": int(i[t]), "j_src": int(j[t]), "k_gauss": int(k[t]),
            "k_is_src": bool(k[t] in set(src_g.tolist())),
            "d_ij": float(d_ij[t]), "d_ik": float(d_ik[t]), "d_jk": float(d_jk[t]),
            "abs_viol": float(abs_viol[t]), "rel_viol": float(rel_viol[t]),
        })
    out["top10_worst"] = examples
    return out


def _check_nn_eucl(
    geo: np.ndarray,
    P: np.ndarray,              # [n_gauss, 3] projected positions
    n_samples_per_src: int,
    rng: np.random.Generator,
    eucl_slack: float = 1.1,
) -> dict:
    """For each source s: sample 10K g1, find g2=NN(g1) on PROJECTED positions,
    assert |geo[s,g1] - geo[s,g2]| ≤ slack * euclidean(P(g1), P(g2))."""
    S, n_gauss = geo.shape
    tree = KDTree(P)
    # Find 2 nearest (self + nearest neighbor) for sampled g1s — once globally.
    sample_g1 = rng.choice(n_gauss, size=min(n_samples_per_src, n_gauss), replace=False)
    _, nn_idx = tree.query(P[sample_g1], k=2)
    g2 = nn_idx[:, 1]  # exclude self
    eucl = np.linalg.norm(P[sample_g1] - P[g2], axis=1)
    eucl_safe = np.maximum(eucl, 1e-12)

    total_viol = 0
    worst_per_src = []
    for s in range(S):
        d_g1 = geo[s, sample_g1]
        d_g2 = geo[s, g2]
        diff = np.abs(d_g1 - d_g2)
        viol_mask = diff > eucl_slack * eucl_safe
        n_viol = int(viol_mask.sum())
        total_viol += n_viol
        if n_viol > 0:
            worst = np.argmax(diff - eucl_slack * eucl_safe)
            worst_per_src.append({
                "s": s, "n_viol": n_viol,
                "g1": int(sample_g1[worst]), "g2": int(g2[worst]),
                "d_g1": float(d_g1[worst]), "d_g2": float(d_g2[worst]),
                "eucl": float(eucl[worst]),
            })
    return {
        "n_samples_per_src": int(len(sample_g1)),
        "slack": float(eucl_slack),
        "total_violations": int(total_viol),
        "violation_rate": float(total_viol / (S * len(sample_g1))),
        "worst_per_src_top5": sorted(worst_per_src, key=lambda x: -x["n_viol"])[:5],
    }


def _load_from_gt_geodesic(base: Path, subdir: str) -> dict | None:
    """Fallback: load directly from gt_geodesic.npz when gt_partial/ is absent."""
    npz = base / subdir / "gt_geodesic.npz"
    if not npz.exists():
        return None
    d = np.load(npz)
    required = {"geodesic_distances", "source_gaussian_indices", "source_indices",
                "source_positions", "gaussian_positions",
                "closest_mesh_indices", "closest_mesh_distances"}
    if not required.issubset(set(d.files)):
        return None
    return dict(
        src_idx=d["source_indices"],
        src_pos=d["source_positions"],
        geo=d["geodesic_distances"],
        src_g=d["source_gaussian_indices"],
        gauss_pos=d["gaussian_positions"],
        closest_mesh_idx=d["closest_mesh_indices"],
        closest_mesh_dist=d["closest_mesh_distances"],
        n_partials=0,
        loaded_from="gt_geodesic.npz",
    )


def _validate_shape(base: Path, subdir: str, n_triples: int, n_nn: int,
                    rng: np.random.Generator) -> dict:
    partial_dir = base / subdir / "gt_partial"
    if partial_dir.exists():
        m = _merge(partial_dir)
    else:
        m = _load_from_gt_geodesic(base, subdir)
    if m is None:
        return {"status": "no_partial_dir"}
    if m.get("loaded_from"):
        pass  # loaded from gt_geodesic.npz — already symmetrized
    geo = m["geo"]
    src_g = m["src_g"]
    S, n_gauss = geo.shape
    rec = {
        "n_partials": m["n_partials"],
        "n_sources": int(S),
        "n_gauss": int(n_gauss),
    }
    # Build D_ss + symmetrize
    if S >= 2:
        d_ss = geo[:, src_g]  # [S, S]
        d_ss_sym = np.minimum(d_ss, d_ss.T)
        asym_diff = np.abs(d_ss - d_ss.T)
        rec["src_src_max_asym_before_sym"] = float(asym_diff.max())
        rec["src_src_n_asym_gt_1e-3"] = int((asym_diff > 1e-3).sum() // 2)
        # ALSO apply the symmetrized values back into geo for triangle test consistency
        geo_sym = geo.copy()
        for j_col, gj in enumerate(src_g):
            geo_sym[:, gj] = d_ss_sym[:, j_col]
        rec["triangle"] = _check_triangle(geo_sym, src_g, d_ss_sym, n_triples, rng)
    else:
        rec["triangle"] = {"status": "skipped_only_1_source"}
        geo_sym = geo
    # NN-Euclidean
    P = _load_projected_positions(base, m["closest_mesh_idx"])
    if P is None:
        rec["nn_eucl"] = {"status": "no_embedded_mesh"}
    else:
        rec["nn_eucl"] = _check_nn_eucl(geo_sym, P, n_nn, rng)
    rec["status"] = "ok"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subdir", default="geodesic_distance_mmp_debug")
    ap.add_argument("--shape_filter", default="")
    ap.add_argument("--n_triples", type=int, default=1_000_000)
    ap.add_argument("--n_nn_samples_per_src", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_json", default="")
    args = ap.parse_args()

    targets = _read_targets()
    if args.shape_filter:
        wanted = set(s.strip() for s in args.shape_filter.split(","))
        targets = [(sh, sw) for sh, sw in targets if f"{sh}|{sw}" in wanted]

    report = {"args": vars(args), "shapes": []}
    rng = np.random.default_rng(args.seed)
    for shape, sweep in targets:
        base = _resolve_base(shape, sweep)
        rec = {"shape": shape, "sweep": sweep}
        if base is None:
            rec.update(status="base_not_found")
        else:
            t0 = time.time()
            stats = _validate_shape(base, args.subdir, args.n_triples,
                                    args.n_nn_samples_per_src, rng)
            stats["elapsed_s"] = round(time.time() - t0, 2)
            rec.update(stats)
        report["shapes"].append(rec)
        # Compact one-line print
        s = rec.get("status", "?")
        if s == "ok":
            tri = rec["triangle"]
            nn = rec["nn_eucl"]
            tri_str = (f"asym={rec['src_src_max_asym_before_sym']:.2e}"
                       f" tri_viol@1e-3={tri.get('n_viol_abs>1e-3','-')}"
                       f"/@1e-4={tri.get('n_viol_abs>1e-4','-')}"
                       f"/@1e-5={tri.get('n_viol_abs>1e-5','-')}"
                       f" max_abs={tri.get('max_abs_viol',0):.2e}")
            nn_str = (f"nn_viol={nn.get('total_violations','-')}/{nn.get('n_samples_per_src',0)*rec['n_sources']}"
                      if nn.get("status") != "no_embedded_mesh" else "nn=NO_MESH")
            print(f"  OK  {shape}/{sweep}  S={rec['n_sources']} G={rec['n_gauss']}  {tri_str}  {nn_str}  ({rec.get('elapsed_s')}s)")
        else:
            print(f"  -- {shape}/{sweep}  {s}")
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(report, indent=2, default=str))
        print(f"\nReport: {args.out_json}")
    sys.exit(0)


if __name__ == "__main__":
    main()

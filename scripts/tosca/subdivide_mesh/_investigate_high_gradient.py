#!/usr/bin/env python3
"""
_investigate_high_gradient.py — why do steep GT-geodesic gradients (high ring-1
|Δgeo|/chord) coincide with the model's worst-error (over-prediction) points on
the TOSCA mesh-multilevel track?

Tests the three hypotheses (triangulation / GT geodesic / geodesic transfer) for
the worst-abs-error points of a given <shape>/level, using only cheap quantities
(no new geodesic solve):

For a tail vertex v and its steepest 1-ring edge (v,w):
  ratio        = |gt[v]-gt[w]| / chord(v,w)                 (the flagged value)
  TRANSFER     = |gt_level[v] - baryinterp_L0(v)|           (≈0 ⇒ transfer faithful)
                 (gt_level[*,v] vs Σ_k bw[v,k]·L0_dvert[*,fv[v,k]], per source)
  TRIANGULATION= min interior angle / area of the triangles incident to (v,w)
                 (sliver ⇒ chord underestimates surface distance ⇒ inflated ratio)
  SHORTCUT     = |Δgt| is a LOWER BOUND on d_geo_L0(p_v,p_w); |Δgt|≫chord ⇒ the
                 level edge spans geodesically-distant L0 points (decimation
                 shortcut across a thin feature) — the mesh analogue of a leak.
  SPIKE        = robust z-score of gt[v] vs its 1-ring (isolated ⇒ GT/transfer
                 spike AT v; smooth ridge ⇒ real cut-locus feature).

Verdict heuristic per point: TRANSFER-BUG > SLIVER(triangulation) > GT-SPIKE >
SHORTCUT(triangulation/decimation) > REAL-RIDGE.

Read-only. Usage:
    python scripts/tosca/subdivide_mesh/_investigate_high_gradient.py \
        --shape cat7 --level 3 --topk 12
"""
from __future__ import annotations
import argparse, sys, os
from pathlib import Path
import numpy as np

PROJECT_ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, PROJECT_ROOT); os.chdir(PROJECT_ROOT)

MESH_ROOT = "TrainData/TOSCA/mesh_multilevel"
EVAL_ROOT = "geodesic_propagation/eval_output/subdivide_mesh/tosca_mesh_multilevel_87_index_ring3/mesh_multilevel"


def tri_quality(verts, faces):
    """Per-face (min interior angle in deg, area)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    e0, e1, e2 = b - a, c - b, a - c
    L0, L1, L2 = (np.linalg.norm(e0, axis=1), np.linalg.norm(e1, axis=1), np.linalg.norm(e2, axis=1))
    cr = np.cross(e0, -e2); area = 0.5 * np.linalg.norm(cr, axis=1)
    def ang(x, y, opp):  # angle opposite to side 'opp' via law of cosines
        num = x**2 + y**2 - opp**2
        return np.degrees(np.arccos(np.clip(num / np.maximum(2*x*y, 1e-12), -1, 1)))
    A = ang(L0, L2, L1); B = ang(L0, L1, L2); C = ang(L1, L2, L0)
    return np.minimum(np.minimum(A, B), C), area


def ring1_from_faces(faces, n):
    out = {i: [] for i in range(n)}
    for f in faces:
        for x, y in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            out[int(x)].append(int(y)); out[int(y)].append(int(x))
    return {k: np.unique(v) for k, v in out.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape", default="cat7")
    ap.add_argument("--level", type=int, default=3)
    ap.add_argument("--topk", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_sources", type=int, default=4)
    args = ap.parse_args()

    import trimesh, pandas as pd
    mroot = Path(MESH_ROOT) / args.shape
    lvl_dir = next(mroot.glob(f"level_{args.level}_v*"))
    csv = next((Path(EVAL_ROOT) / args.shape).glob(f"level_{args.level}_v*/model_vs_gt.csv"))

    m = trimesh.load(str(lvl_dir / "mesh.ply"), process=False)
    verts = np.asarray(m.vertices, float); faces = np.asarray(m.faces, np.int64)
    N = len(verts)
    gz = np.load(lvl_dir / "gt_geodesic.npz")
    dvert = gz["dvert"].astype(np.float64)              # (64, N)
    src_l0 = gz["source_level0_indices"].astype(np.int64)

    # reconstruct the eval field (same as evaluate_model_vs_gt.py)
    np.random.seed(args.seed)
    sel = np.random.choice(dvert.shape[0], min(args.num_sources, dvert.shape[0]), replace=False)
    gt = dvert[sel].min(0)                               # (N,) eval field

    bz = np.load(lvl_dir / "bary_map.npz")
    fv = bz["face_vertices"].astype(np.int64); bw = bz["bary_weights"].astype(np.float64)

    # L0 field (memmap; index only what we need)
    l0_dir = next(mroot.glob("level_0_v*"))
    l0 = np.load(l0_dir / "gt_geodesic.npz", mmap_mode="r")
    l0_dvert = l0["dvert"]                               # (64, V0) memmap
    l0_src_v = np.asarray(l0["source_vertex_indices"]).astype(np.int64)
    rows_aligned = np.array_equal(src_l0, l0_src_v)      # do level/L0 dvert rows match by source?

    df = pd.read_csv(csv).replace([np.inf, -np.inf], np.nan).dropna(subset=["abs_err"])
    top = df.sort_values("abs_err", ascending=False).head(args.topk)

    ring1 = ring1_from_faces(faces, N)

    # ── L0-mesh smoothness check at each tail point's anchor L0 vertex ──
    # Decides: is the isolated-low gt[v] a REAL low value on L0 (⇒ the LEVEL edge
    # is a decimation shortcut to far neighbours) or an L0 VTP SPIKE (⇒ GT error)?
    top_v = [int(x) for x in top["point_idx"].values if int(x) < N]
    anchors = {v: int(fv[v][int(np.argmax(bw[v]))]) for v in top_v}   # closest L0 vertex
    l0_field = (np.asarray(l0_dvert[sel]).min(0) if rows_aligned else None)  # (V0,) L0 eval field
    l0_check = {}
    if l0_field is not None:
        import trimesh as _tm
        l0m = _tm.load(str(l0_dir / "mesh.ply"), process=False)
        l0_faces = np.asarray(l0m.faces, np.int64); l0_verts = np.asarray(l0m.vertices, float)
        aset = set(anchors.values())
        mask = np.isin(l0_faces[:, 0], list(aset)) | np.isin(l0_faces[:, 1], list(aset)) | np.isin(l0_faces[:, 2], list(aset))
        sub = l0_faces[mask]
        l0ring = {a: [] for a in aset}
        for f in sub:
            for x, y in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                if int(x) in aset: l0ring[int(x)].append(int(y))
                if int(y) in aset: l0ring[int(y)].append(int(x))
        for v, a in anchors.items():
            nb = np.unique(l0ring.get(a, []))
            if len(nb) == 0:
                l0_check[v] = (float("nan"), float("nan")); continue
            fa = l0_field[a]; fnb = l0_field[nb]
            med = np.median(fnb); mad = np.median(np.abs(fnb - med)) * 1.4826 + 1e-9
            l0z = abs(fa - med) / mad
            chord0 = np.linalg.norm(l0_verts[a] - l0_verts[nb], axis=1)
            l0ratio = float(np.max(np.abs(fa - fnb) / np.maximum(chord0, 1e-9)))
            l0_check[v] = (float(l0z), l0ratio)
    minang, area = tri_quality(verts, faces)
    # incident faces per vertex
    inc = {i: [] for i in range(N)}
    for fi, f in enumerate(faces):
        for v in f:
            inc[int(v)].append(fi)

    print(f"\n{'='*100}\n  HIGH-GRADIENT INVESTIGATION — {args.shape}/level_{args.level} "
          f"(N={N})  rows_aligned(level↔L0 sources)={rows_aligned}\n{'='*100}")
    print(f"  field: min over {len(sel)} sources (rows {sorted(sel.tolist())}); "
          f"gt range [{gt.min():.2f},{gt.max():.2f}]")
    hdr = (f"{'pidx':>7} {'gt':>7} {'pred':>7} {'absE':>7} | {'edge_w':>7} {'chord':>7} "
           f"{'Δgt':>7} {'ratio':>6} | {'minAng°':>7} {'area':>8} | {'transf':>7} | "
           f"{'lvlz':>6} {'L0z':>6} {'L0rat':>6} | verdict")
    print(hdr); print("-"*len(hdr))

    for _, r in top.iterrows():
        v = int(r["point_idx"]);  gtv = float(r["gt_dist"]); predv = float(r["pred_dist"]); ae = float(r["abs_err"])
        nb = ring1.get(v, np.array([], np.int64))
        if len(nb) == 0:
            continue
        chord = np.linalg.norm(verts[v] - verts[nb], axis=1)
        dgt = np.abs(gt[v] - gt[nb])
        ratio = dgt / np.maximum(chord, 1e-9)
        j = int(np.argmax(ratio)); w = int(nb[j])

        # triangulation: faces incident to edge (v,w)
        shared = [fi for fi in inc[v] if w in faces[fi]]
        if shared:
            mn = float(minang[shared].min()); ar = float(area[shared].min())
        else:
            mn = float(minang[inc[v]].min()); ar = float(area[inc[v]].min())

        # transfer faithfulness at v: gt_level[*,v] vs baryinterp of L0 (per source)
        if rows_aligned:
            l0v = np.asarray(l0_dvert[:, fv[v]])         # (64,3)
            interp = (bw[v][None, :] * l0v).sum(1)       # (64,)
            transf = float(np.max(np.abs(dvert[:, v] - interp)))
        else:
            transf = float("nan")

        # isolated spike? robust z of gt[v] vs 1-ring
        med = np.median(gt[nb]); mad = np.median(np.abs(gt[nb] - med)) * 1.4826 + 1e-9
        z = abs(gtv - med) / mad

        l0z, l0ratio = l0_check.get(v, (float("nan"), float("nan")))

        # verdict heuristic
        if rows_aligned and transf > 0.05 * max(gtv, 1.0):
            verdict = "TRANSFER-BUG"
        elif mn < 5.0:
            verdict = "SLIVER(L0/level triangulation)"
        elif np.isfinite(l0z) and l0z > 6 and l0ratio > 5:
            verdict = "GT-SPIKE-on-L0 (VTP geodesic wrong → GT error)"
        elif ratio[j] > 5 and (not np.isfinite(l0z) or l0z < 3):
            verdict = "LEVEL-SHORTCUT (decimation edge to geodesically-far nbr; GT ok)"
        elif ratio[j] > 5:
            verdict = "steep (ambiguous)"
        else:
            verdict = "real-ridge / model-error"

        print(f"{v:>7} {gtv:>7.2f} {predv:>7.2f} {ae:>7.2f} | {w:>7} {chord[j]:>7.3f} "
              f"{dgt[j]:>7.2f} {ratio[j]:>6.1f} | {mn:>7.2f} {ar:>8.4f} | {transf:>7.3f} | "
              f"{z:>6.1f} {l0z:>6.1f} {l0ratio:>6.1f} | {verdict}")


if __name__ == "__main__":
    main()

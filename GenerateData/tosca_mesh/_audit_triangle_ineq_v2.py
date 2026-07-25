"""Phase-0 geodesic integrity audit (plan_cascade_ladder_rf_v2_2026-07-08).

Root-cause audit of the L0 source geodesic (the D0 that every level transfers from):
per shape reports reverse-triangle-inequality violation counts + source-source
symmetry at THREE thresholds (1e-2, 1e-3, 1e-4) in BOTH absolute units and %bbox-diag.
A corruption here (VTP source-row asymmetry) propagates to every decimated level.

Designed for srun-per-shape: `--shape X` computes one shape and writes
<mesh_root>/<shape>/triangle_ineq_v2.json. `--aggregate_only --shapes_file F` reads all
per-shape JSONs and writes the combined markdown report (run locally after the jobs).

Usage:
    # one shape (an srun job)
    python -m GenerateData.tosca_mesh._audit_triangle_ineq_v2 --shape centaur0
    # aggregate the per-shape JSONs into the report
    python -m GenerateData.tosca_mesh._audit_triangle_ineq_v2 --aggregate_only \
        --shapes_file <all.txt> --report plans/report_geo_integrity_audit_2026-07-08.md
"""
from __future__ import annotations
import argparse, glob, json, sys
from pathlib import Path
import numpy as np
import trimesh

THRESH = (1e-2, 1e-3, 1e-4)


def audit_one(shape: str, mesh_root: str, n_triples: int = 1_000_000, seed: int = 0) -> dict:
    base = Path(mesh_root) / shape
    l0g = sorted(glob.glob(f"{base}/level_0*/"))
    if not l0g:
        return {"shape": shape, "error": "no level_0 dir"}
    l0g = l0g[0]
    gp = Path(l0g) / "gt_geodesic.npz"
    if not gp.exists():
        return {"shape": shape, "error": "no L0 gt_geodesic.npz (save_level0 missing)"}
    m0 = trimesh.load(f"{l0g}/mesh.ply", process=False)
    V0 = np.asarray(m0.vertices, np.float64)
    diag = float(np.linalg.norm(V0.max(0) - V0.min(0)))
    z = np.load(gp)
    D = np.asarray(z["dvert"], np.float64)                     # (S, V0)
    sidx = np.asarray(z["source_vertex_indices"], np.int64).ravel()
    S, V = D.shape
    finite = np.isfinite(D)
    inf_frac = float((~finite).mean())

    Dss = D[:, sidx]                                           # (S,S) src->src
    asym = np.abs(Dss - Dss.T); np.fill_diagonal(asym, 0.0)
    asym_flat = np.where(np.isfinite(asym), asym, 0.0)
    asym_max = float(asym_flat.max())
    self_max = float(np.nanmax(np.abs(np.diag(Dss))))

    rng = np.random.default_rng(seed)
    ii = rng.integers(0, S, n_triples); jj = rng.integers(0, S, n_triples)
    vv = rng.integers(0, V, n_triples)
    m = (ii != jj) & finite[ii, vv] & finite[jj, vv] & np.isfinite(Dss[ii, jj])
    lhs = np.abs(D[ii[m], vv[m]] - D[jj[m], vv[m]])
    rhs = Dss[ii[m], jj[m]]
    viol = lhs - rhs                                           # >0 => violation
    max_viol = float(viol.max()) if len(viol) else 0.0

    def counts_sym():
        return {**{f"abs>{t:g}": int((asym_flat > t).sum() // 2) for t in THRESH},
                **{f"pctbbox>{t:g}": int((asym_flat > t * diag).sum() // 2) for t in THRESH}}

    def counts_tri():
        return {**{f"abs>{t:g}": int((viol > t).sum()) for t in THRESH},
                **{f"pctbbox>{t:g}": int((viol > t * diag).sum()) for t in THRESH}}

    return {
        "shape": shape, "n_sources": S, "n_verts": V, "bbox_diag": diag,
        "inf_frac": inf_frac,
        "symmetry": {"max_asym_abs": asym_max, "max_asym_pct_bbox": 100 * asym_max / diag,
                     "self_dist_max": self_max, "counts": counts_sym()},
        "reverse_triangle": {"n_sampled": int(m.sum()), "max_viol_abs": max_viol,
                             "max_viol_pct_bbox": 100 * max_viol / diag, "counts": counts_tri()},
    }


def verdict(r: dict) -> str:
    if "error" in r:
        return "ERR"
    return "FAIL" if (r["reverse_triangle"]["counts"]["abs>0.001"] > 0
                     or r["symmetry"]["counts"]["abs>0.001"] > 0) else "PASS"


def _read_shapes(path) -> list:
    seen, out = set(), []
    for ln in Path(path).read_text().splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        name = s.split()[0].split("/")[0]
        if name not in seen:
            seen.add(name); out.append(name)
    return out


def write_report(rows, report):
    ok = [r for r in rows if "error" not in r]
    fails = [r for r in ok if verdict(r) == "FAIL"]
    L = ["# Geodesic integrity audit — L0 source geodesic (Phase 0, 2026-07-08)", "",
         f"Root-cause audit of `<mesh_root>/<shape>/level_0/gt_geodesic.npz` (the D0 every "
         f"level transfers). {len(ok)}/{len(rows)} shapes read; **{len(fails)} FAIL** the "
         f"1e-3-abs triangle/symmetry gate.", "",
         "Counts at absolute thresholds 1e-2 / 1e-3 / 1e-4 (reverse triangle inequality "
         "`|d(i,v)-d(j,v)| - d(i,j)` and source-source asymmetry `|D[i,j]-D[j,i]|`). "
         "1M sampled triples per shape.", "",
         "| shape | S | sym max %bbox | sym 1e-2/1e-3/1e-4 | tri max %bbox | tri 1e-2/1e-3/1e-4 | inf% | verdict |",
         "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        if "error" in r:
            L.append(f"| {r['shape']} | — | — | — | — | — | — | ERR: {r['error']} |"); continue
        sy, tr = r["symmetry"], r["reverse_triangle"]
        L.append(f"| {r['shape']} | {r['n_sources']} | {sy['max_asym_pct_bbox']:.3f} | "
                 f"{sy['counts']['abs>0.01']}/{sy['counts']['abs>0.001']}/{sy['counts']['abs>0.0001']} | "
                 f"{tr['max_viol_pct_bbox']:.3f} | "
                 f"{tr['counts']['abs>0.01']}/{tr['counts']['abs>0.001']}/{tr['counts']['abs>0.0001']} | "
                 f"{r['inf_frac']*100:.3f} | {verdict(r)} |")
    L += ["", f"**FAIL shapes:** {sorted(r['shape'] for r in fails) or 'none'}", ""]
    Path(report).write_text("\n".join(L))
    print(f"[report] wrote {report}  ({len(fails)} FAIL)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shape")
    ap.add_argument("--shapes_file")
    ap.add_argument("--mesh_root", default="TrainData/TOSCA/mesh_multilevel")
    ap.add_argument("--n_triples", type=int, default=1_000_000)
    ap.add_argument("--report", default=None)
    ap.add_argument("--aggregate_only", action="store_true",
                    help="read per-shape triangle_ineq_v2.json + write --report (no compute)")
    args = ap.parse_args()

    if args.aggregate_only:
        shapes = _read_shapes(args.shapes_file)
        rows = []
        for s in shapes:
            p = Path(args.mesh_root) / s / "triangle_ineq_v2.json"
            rows.append(json.loads(p.read_text()) if p.exists()
                        else {"shape": s, "error": "missing json (job not done?)"})
        write_report(rows, args.report or "plans/report_geo_integrity_audit_2026-07-08.md")
        return 0

    shapes = [args.shape] if args.shape else _read_shapes(args.shapes_file)
    rows = []
    for s in shapes:
        try:
            r = audit_one(s, args.mesh_root, args.n_triples)
        except Exception as e:
            r = {"shape": s, "error": repr(e)}
        rows.append(r)
        if "error" not in r:
            (Path(args.mesh_root) / s / "triangle_ineq_v2.json").write_text(json.dumps(r, indent=2))
            sy, tr = r["symmetry"], r["reverse_triangle"]
            print(f"[{verdict(r):4s}] {s:13s} S={r['n_sources']} symMax={sy['max_asym_pct_bbox']:.3f}%bbox "
                  f"sym={sy['counts']['abs>0.01']}/{sy['counts']['abs>0.001']}/{sy['counts']['abs>0.0001']} "
                  f"| triMax={tr['max_viol_pct_bbox']:.3f}%bbox "
                  f"tri={tr['counts']['abs>0.01']}/{tr['counts']['abs>0.001']}/{tr['counts']['abs>0.0001']} "
                  f"inf={r['inf_frac']*100:.3f}%", flush=True)
        else:
            print(f"[ERR ] {s:13s} {r['error']}", flush=True)
    if args.report:
        write_report(rows, args.report)
    return 0


if __name__ == "__main__":
    sys.exit(main())

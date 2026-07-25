"""Standalone validator: the geodesic GT sources are EXACT pinned sources.

For every shape (and every level with a ``gt_geodesic.npz``) verify that each
computed source row is an exact pinned pool source — the three guarantees:

  (1) SUBSET   — ``source_level0_indices`` ⊆ the pinned pool (``sources.npz``
                 ``source_l0_indices``).
  (2) MAP      — the recorded ``source_vertex_indices`` (local vertex in that
                 level) equals the pinned ``source_local`` from that level's
                 ``source_map.npz`` for the matching pool source.
  (3) POSITION — ``V[source_vertex_indices]`` equals the pinned
                 ``source_positions`` (== ``sources.npz`` position), |err| <= tol.

Also sanity-checks self-distance ≈ 0 at each source vertex, and aggregates each
shape's ``geodesic_validation.json`` (self-zero / inf-fraction / ok).

Usage:
    python -m GenerateData.tosca_mesh.validate_geodesic_pinned --shape cat0
    python -m GenerateData.tosca_mesh.validate_geodesic_pinned \
        --shapes_file <list.txt> --mesh_root TrainData/TOSCA/mesh_multilevel
Writes ``<mesh_root>/_geodesic_pinned_validation.json`` and prints a PASS/FAIL table.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np

from GenerateData.tosca_mesh.mesh_levels_lib import load_mesh


def _read_shapes(args) -> list:
    if args.shape:
        return [args.shape]
    out = []
    for line in Path(args.shapes_file).read_text().splitlines():
        s = line.split("#", 1)[0].strip()
        if s:
            out.append(s)
    return out


def validate_shape(shape_dir: Path, tol: float = 1e-6, self_tol: float = 1e-4,
                   verbose: bool = True) -> dict:
    shape = shape_dir.name
    out = {"shape": shape, "ok": False, "levels": [], "error": None,
           "n_sources": None, "self_zero_max": 0.0, "pos_err_max": 0.0}
    try:
        sz = np.load(shape_dir / "sources.npz")
        pool_l0 = sz["source_l0_indices"].astype(np.int64)
        pool_pos = sz["source_positions"].astype(np.float64)
        pool_of = {int(s): p for p, s in enumerate(pool_l0)}
        manifest = json.loads((shape_dir / "manifest.json").read_text())
        level_to_dir = {rec["level"]: rec["dir"] for rec in manifest["levels"]}

        geo_val = None
        gv = shape_dir / "geodesic_validation.json"
        if gv.exists():
            geo_val = json.loads(gv.read_text())

        n_levels_checked = 0
        n_src_ref = None
        for lvl, ldir in sorted(level_to_dir.items()):
            ld = shape_dir / ldir
            gtp = ld / "gt_geodesic.npz"
            smp = ld / "source_map.npz"
            if not gtp.exists():
                continue  # level not yet computed (resumable) — skip, not a failure
            gt = np.load(gtp)
            s_l0 = gt["source_level0_indices"].astype(np.int64)     # (S,)
            s_vi = gt["source_vertex_indices"].astype(np.int64)     # (S,) local vertex
            s_pos = gt["source_positions"].astype(np.float64)       # (S,3)
            dvert = gt["dvert"]                                      # (S, V)
            S = len(s_l0)
            if n_src_ref is None:
                n_src_ref = S

            lv_out = {"level": lvl, "n_sources": int(S), "ok": True, "reasons": []}

            # (1) SUBSET
            not_pinned = [int(x) for x in s_l0 if int(x) not in pool_of]
            if not_pinned:
                lv_out["ok"] = False
                lv_out["reasons"].append(f"{len(not_pinned)} sources not in pinned pool")

            # load level vertices (for MAP + POSITION + self-zero)
            V, _ = load_mesh(ld / "mesh.ply")
            cur_pool = np.array([pool_of[int(x)] for x in s_l0 if int(x) in pool_of], np.int64)

            # (2) MAP — recorded source_vertex_indices == source_map source_local
            if smp.exists():
                sl_pinned = np.load(smp)["source_local"].astype(np.int64)  # (P,)
                if len(sl_pinned) == len(pool_l0) and not not_pinned:
                    expected_local = sl_pinned[cur_pool]
                    if not np.array_equal(s_vi, expected_local):
                        nbad = int((s_vi != expected_local).sum())
                        lv_out["ok"] = False
                        lv_out["reasons"].append(f"{nbad} source_vertex_indices != source_map")
                else:
                    lv_out["ok"] = False
                    lv_out["reasons"].append("source_map size mismatch / unpinned sources")
            else:
                lv_out["ok"] = False
                lv_out["reasons"].append("source_map.npz missing")

            # (3) POSITION — V[source_vertex_indices] == pinned source_positions
            pos_err = float(np.abs(V[s_vi] - s_pos).max()) if S else 0.0
            # also confirm the recorded positions equal the pinned pool positions
            if not not_pinned:
                pin_err = float(np.abs(s_pos - pool_pos[cur_pool]).max()) if S else 0.0
                pos_err = max(pos_err, pin_err)
            lv_out["pos_err"] = pos_err
            out["pos_err_max"] = max(out["pos_err_max"], pos_err)
            if pos_err > tol:
                lv_out["ok"] = False
                lv_out["reasons"].append(f"pos_err {pos_err:.2e} > {tol:.0e}")

            # self-distance ≈ 0 at each source's own vertex
            self_d = float(np.abs(dvert[np.arange(S), s_vi]).max()) if S else 0.0
            lv_out["self_zero_max"] = self_d
            out["self_zero_max"] = max(out["self_zero_max"], self_d)
            if self_d > self_tol:
                lv_out["ok"] = False
                lv_out["reasons"].append(f"self-dist {self_d:.2e} > {self_tol:.0e}")

            out["levels"].append(lv_out)
            n_levels_checked += 1

        out["n_sources"] = n_src_ref
        out["geodesic_validation_ok"] = (geo_val or {}).get("ok")
        if n_levels_checked == 0:
            out["error"] = "no gt_geodesic.npz found (not computed yet)"
            out["ok"] = False
        else:
            out["ok"] = all(l["ok"] for l in out["levels"]) and (
                out.get("geodesic_validation_ok") is not False)
    except Exception as e:  # noqa: BLE001
        out["error"] = f"{type(e).__name__}: {e}"
        out["ok"] = False
    if verbose:
        tag = "PASS" if out["ok"] else "FAIL"
        extra = "" if out["ok"] else f"  <-- {out.get('error') or _first_reason(out)}"
        print(f"[{tag}] {shape:14s} levels={len(out['levels'])} n_src={out['n_sources']} "
              f"pos_err={out['pos_err_max']:.1e} self0={out['self_zero_max']:.1e} "
              f"geo_ok={out.get('geodesic_validation_ok')}{extra}", flush=True)
    return out


def _first_reason(out: dict) -> str:
    for l in out["levels"]:
        if not l["ok"]:
            return f"L{l['level']}: {'; '.join(l['reasons'])}"
    return "geodesic_validation ok=false"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--shape", type=str)
    g.add_argument("--shapes_file", type=str)
    p.add_argument("--mesh_root", type=str, default="TrainData/TOSCA/mesh_multilevel")
    p.add_argument("--tol", type=float, default=1e-6)
    p.add_argument("--self_tol", type=float, default=1e-4)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args(argv)

    root = Path(args.mesh_root)
    shapes = _read_shapes(args)
    results = [validate_shape(root / s, tol=args.tol, self_tol=args.self_tol) for s in shapes]
    n_ok = sum(r["ok"] for r in results)
    fails = [r["shape"] for r in results if not r["ok"]]
    summary = {"n_shapes": len(results), "n_ok": n_ok, "n_fail": len(fails),
               "fails": fails, "results": results}
    out_path = Path(args.out) if args.out else (root / "_geodesic_pinned_validation.json")
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"\n{n_ok}/{len(results)} PASS" + (f"   FAIL: {fails}" if fails else "  — ALL CLEAN"))
    print(f"report -> {out_path}")
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())

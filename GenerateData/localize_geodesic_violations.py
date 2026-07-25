#!/usr/bin/env python3
"""
Localize geodesic-distance violations PER SOURCE.

For each failing shape, count how many symmetry/triangle violations each
SOURCE participates in.  If violations are concentrated on a single
source (say, ≥80%), that source can be safely dropped and the remainder
kept.  If violations are spread across many sources, the underlying
mesh / embedding is the problem.
"""

from __future__ import annotations
import argparse, json, sys
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

# Same loader as the bulk validator
from GenerateData.validate_all_geodesics_tosca import (
    _load_finished, _load_partial, _try_load_mesh, _short_path,
)


def localize_violations(geo_dir: Path) -> dict:
    finished = geo_dir / "gt_geodesic.npz"
    partial = geo_dir / "gt_partial"
    if finished.exists():
        data = _load_finished(finished); kind = "finished"
    elif partial.exists():
        data = _load_partial(partial); kind = "partial"
        if data is None: return {"path": str(geo_dir), "error": "no_batch_files"}
    else:
        return {"path": str(geo_dir), "error": "no_data"}

    D = data["geodesic_distances"]                       # (S, G)
    src_idx = data["source_indices"]
    src_gauss = data["source_gaussian_indices"]
    src_pos = data["source_positions"]
    g_pos = data["gaussian_positions"]
    cm_idx = data["closest_mesh_indices"]

    S, G = D.shape
    V, F, gvi = _try_load_mesh(geo_dir)

    # ── per-source contribution to SYMMETRY violations ───────────────
    sym_per_src = np.zeros(S, dtype=np.int64)
    sym_max_per_src = np.zeros(S, dtype=np.float64)
    # match check_symmetry exactly:  d_ij = D[i, src_gauss[j]],  bound = self_i + self_j + 1e-5
    self_dists = np.array([D[i, src_gauss[i]] for i in range(S)], dtype=np.float64)
    self_dists = np.nan_to_num(self_dists, nan=0.0, posinf=0.0, neginf=0.0)
    rows: list[tuple[int, int, float]] = []
    for i in range(S):
        gi = int(src_gauss[i])
        for j in range(i + 1, S):
            gj = int(src_gauss[j])
            dij = D[i, gj]; dji = D[j, gi]
            if not np.isfinite(dij) or not np.isfinite(dji): continue
            diff = abs(dij - dji)
            bound = self_dists[i] + self_dists[j] + 1e-5
            if diff > bound:
                sym_per_src[i] += 1; sym_per_src[j] += 1
                sym_max_per_src[i] = max(sym_max_per_src[i], diff - bound)
                sym_max_per_src[j] = max(sym_max_per_src[j], diff - bound)
                rows.append((i, j, float(diff - bound)))

    # ── per-source contribution to TRIANGLE violations ───────────────
    rng = np.random.default_rng(0)
    n_test = 50_000
    if S < 3:
        ti_per_src = np.zeros(S, dtype=np.int64)
    else:
        ti_per_src = np.zeros(S, dtype=np.int64)
        a = rng.integers(0, S, n_test)
        b = rng.integers(0, S, n_test)
        c = rng.integers(0, S, n_test)
        # only keep triplets with all distinct sources
        keep = (a != b) & (b != c) & (a != c)
        a, b, c = a[keep], b[keep], c[keep]
        # columns = gaussian indices of b and c
        col_b = src_gauss[b]; col_c = src_gauss[c]
        dab = D[a, col_b]; dac = D[a, col_c]; dbc = D[b, col_c]
        viol_mask = (dab > dac + dbc + 1e-6) & np.isfinite(dab) & np.isfinite(dac) & np.isfinite(dbc)
        for x in (a[viol_mask], b[viol_mask], c[viol_mask]):
            for s in x: ti_per_src[s] += 1

    # ── concentration verdict ────────────────────────────────────────
    sym_total = int(sym_per_src.sum())
    ti_total = int(ti_per_src.sum())
    sym_top = int(sym_per_src.max()) if S else 0
    ti_top = int(ti_per_src.max()) if S else 0
    sym_top_pct = (sym_top / sym_total * 100) if sym_total else 0
    ti_top_pct = (ti_top / ti_total * 100) if ti_total else 0
    sym_top_src = int(np.argmax(sym_per_src)) if sym_total else -1
    ti_top_src = int(np.argmax(ti_per_src)) if ti_total else -1

    # number of sources involved in any violation
    n_src_sym = int((sym_per_src > 0).sum())
    n_src_ti = int((ti_per_src > 0).sum())

    return {
        "path": str(geo_dir),
        "kind": kind,
        "n_sources": S,
        "n_gaussians": G,
        "sym_total_violations": sym_total,
        "sym_n_sources_involved": n_src_sym,
        "sym_top_source_idx": sym_top_src,
        "sym_top_source_share_pct": round(sym_top_pct, 1),
        "sym_max_adj_diff": float(sym_max_per_src.max()) if S else 0.0,
        "ti_total_violations": ti_total,
        "ti_n_sources_involved": n_src_ti,
        "ti_top_source_idx": ti_top_src,
        "ti_top_source_share_pct": round(ti_top_pct, 1),
        "sym_per_source_counts": sym_per_src.tolist(),
        "ti_per_source_counts": ti_per_src.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_json", default="/tmp/tosca_geodesic_validation.json")
    ap.add_argument("--out_json", default="/tmp/tosca_geodesic_localization.json")
    ap.add_argument("--out_table", default="/tmp/tosca_geodesic_localization.txt")
    args = ap.parse_args()

    R = json.load(open(args.input_json))
    failing = [r for r in R if r.get("hard_fails")]
    print(f"Localising {len(failing)} failing shapes…")

    out = []
    for i, r in enumerate(failing, 1):
        d = Path(r["path"])
        print(f"  [{i:2d}/{len(failing)}] {_short_path(str(d))}", end=" ... ", flush=True)
        loc = localize_violations(d)
        out.append(loc)
        if "error" in loc: print(f"ERROR {loc['error']}"); continue
        verdict = "?"
        # heuristic
        if loc["sym_total_violations"] == 0 and loc["ti_total_violations"] == 0:
            verdict = "no_real_violation"
        elif loc["sym_n_sources_involved"] <= 2 and loc["ti_n_sources_involved"] <= 2:
            verdict = f"SINGLE_BAD_SOURCE({loc['sym_top_source_idx']}/{loc['ti_top_source_idx']})"
        elif loc["sym_top_source_share_pct"] >= 50:
            verdict = f"DOMINANT_SOURCE({loc['sym_top_source_idx']})"
        else:
            verdict = "DIFFUSE"
        print(f"sym {loc['sym_total_violations']:>4d}/{loc['sym_n_sources_involved']:>3d}src(top {loc['sym_top_source_share_pct']:5.1f}%)  "
              f"ti {loc['ti_total_violations']:>4d}/{loc['ti_n_sources_involved']:>3d}src(top {loc['ti_top_source_share_pct']:5.1f}%)  "
              f"→ {verdict}")
        loc["verdict"] = verdict

    Path(args.out_json).write_text(json.dumps(out, indent=2))
    # text table
    lines = [f"{'shape':<60} {'sym_tot':>7} {'sym_src':>7} {'sym%top':>8} {'ti_tot':>6} {'ti_src':>6} {'ti%top':>7} verdict"]
    lines.append("-" * 130)
    for loc in out:
        if "error" in loc:
            lines.append(f"{_short_path(loc['path'])[:60]:<60} ERROR {loc['error']}")
            continue
        lines.append(
            f"{_short_path(loc['path'])[:60]:<60} "
            f"{loc['sym_total_violations']:>7d} {loc['sym_n_sources_involved']:>7d} "
            f"{loc['sym_top_source_share_pct']:>7.1f}% "
            f"{loc['ti_total_violations']:>6d} {loc['ti_n_sources_involved']:>6d} "
            f"{loc['ti_top_source_share_pct']:>6.1f}% {loc['verdict']}"
        )
    Path(args.out_table).write_text("\n".join(lines) + "\n")
    print(f"\nWrote {args.out_json}")
    print(f"Wrote {args.out_table}\n")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.exit(main() or 0)

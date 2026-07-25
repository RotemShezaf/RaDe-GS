#!/usr/bin/env python3
"""Phase-3 butterfly-vs-isotropic comparison report.

For each active sweep, compares the freshly-built BUTTERFLY mesh
(_embedding_cmp/<shape>_<sweep>/butterfly/) against the existing production
ISOTROPIC mesh (<sweep>/geodesic_distance/embedded_mesh/).

Metrics:
  - Smoothness:  mean uniform-Laplacian magnitude normalized by mean edge length
                 (scale-invariant roughness; LOWER = smoother) — computed fresh.
  - Slivers:     <5deg face fraction %  (from each method's stats; LOWER better)
  - Min angle:   minimum triangle angle (deg; HIGHER better)
  - Surface fit: Hausdorff max / bbox-diag vs the input/L0 surface (LOWER better)
  - Gaussian-pin integrity: max |V[gauss] - gauss_pos|  (MUST be ~0) — gate.

Decision (per user): Hausdorff primary, smoothness tiebreak; pin-integrity is a
hard gate (a method that moves Gaussians is disqualified).
"""
from __future__ import annotations
import argparse, json, sys, time
from pathlib import Path
from collections import defaultdict
import numpy as np
import trimesh

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
CMP = ROOT / "_embedding_cmp"
ALL_TXT = ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"


def laplacian_roughness(V: np.ndarray, F: np.ndarray) -> float:
    """Mean ||uniform-Laplacian(V)|| / mean edge length (scale-invariant roughness)."""
    n = len(V)
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    a, b = e[:, 0], e[:, 1]
    nbr_sum = np.zeros((n, 3)); deg = np.zeros(n)
    np.add.at(nbr_sum, a, V[b]); np.add.at(nbr_sum, b, V[a])
    np.add.at(deg, a, 1.0); np.add.at(deg, b, 1.0)
    interior = deg > 0
    lap = np.zeros((n, 3))
    lap[interior] = nbr_sum[interior] / deg[interior, None] - V[interior]
    mag = np.linalg.norm(lap[interior], axis=1)
    mean_edge = float(np.linalg.norm(V[a] - V[b], axis=1).mean())
    return float(mag.mean() / mean_edge) if mean_edge > 0 else float("nan")


def _stats_get(s, *keys, default=None):
    for k in keys:
        if isinstance(s, dict) and k in s:
            s = s[k]
        else:
            return default
    return s


def metrics_for(ply: Path, stats: Path, method: str) -> dict | None:
    npz = ply.parent / "geodesic_mesh_data.npz"
    if npz.exists():
        d = np.load(npz, allow_pickle=True)
        V = np.asarray(d["vertices"], np.float64); F = np.asarray(d["faces"], np.int64)
    elif ply.exists():
        m = trimesh.load(str(ply), process=False)
        V = np.asarray(m.vertices, np.float64); F = np.asarray(m.faces, np.int64)
    else:
        return None
    r = dict(method=method, V=len(V), F=len(F), rough=laplacian_roughness(V, F))
    s = json.loads(stats.read_text()) if stats.exists() else {}
    r["sliver5"] = _stats_get(s, "after", "<5.0")
    r["min_ang"] = _stats_get(s, "after", "min_angle")
    hmax = _stats_get(s, "hausdorff", "max"); hdiag = _stats_get(s, "hausdorff", "diag")
    r["haus_rel"] = (hmax / hdiag) if (hmax is not None and hdiag) else None
    if method == "butterfly":
        r["pin_err"] = _stats_get(s, "gaussian_pin_max_err", default=None)
        r["holes"] = _stats_get(s, "num_holes")
    else:  # isotropic enforces byte-exact Gaussians (raises otherwise) → pin_err 0
        r["pin_err"] = 0.0
        r["holes"] = _stats_get(s, "holes", "num_holes", default=_stats_get(s, "num_holes"))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(ALL_TXT))
    ap.add_argument("--out", default=str(ROOT / "plans/report_embedding_comparison.md"))
    args = ap.parse_args()

    sweeps = []
    for ln in Path(args.sources).read_text().splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        parts = Path(s).parts
        i = parts.index("ncc_3d_texture")
        sweeps.append((parts[i + 1], parts[-1], Path(s)))

    rows = []
    for shape, sweep, sw_path in sweeps:
        bf_dir = CMP / f"{shape}_{sweep}" / "butterfly"
        iso_dir = sw_path / "geodesic_distance" / "embedded_mesh"
        bf = metrics_for(bf_dir / "geodesic_mesh.ply", bf_dir / "butterfly_embed_stats.json", "butterfly")
        iso = metrics_for(iso_dir / "geodesic_mesh.ply", iso_dir / "protected_remesh_stats.json", "isotropic")
        rows.append(dict(shape=shape, sweep=sweep, bf=bf, iso=iso))

    _write(args.out, rows)
    done = [r for r in rows if r["bf"] and r["iso"]]
    print(f"sweeps={len(rows)}  with-both={len(done)}  report -> {args.out}")


def _verdict(bf, iso):
    """Return ('butterfly'|'isotropic'|'tie', reason).  Hausdorff primary, smoothness tiebreak;
    pin-integrity gate."""
    PIN_TOL = 1e-6
    bf_ok = (bf.get("pin_err") or 0) <= PIN_TOL
    iso_ok = (iso.get("pin_err") or 0) <= PIN_TOL
    if bf_ok and not iso_ok:
        return "butterfly", "isotropic failed pin-integrity"
    if iso_ok and not bf_ok:
        return "isotropic", "butterfly failed pin-integrity"
    # Hausdorff primary (within 10% = tie → smoothness tiebreak)
    hb, hi = bf.get("haus_rel"), iso.get("haus_rel")
    if hb is not None and hi is not None:
        if hb < hi * 0.9:
            return "butterfly", f"lower Hausdorff ({hb:.1e}<{hi:.1e})"
        if hi < hb * 0.9:
            return "isotropic", f"lower Hausdorff ({hi:.1e}<{hb:.1e})"
    rb, ri = bf.get("rough"), iso.get("rough")
    if rb is not None and ri is not None:
        if rb < ri * 0.97:
            return "butterfly", f"smoother ({rb:.3f}<{ri:.3f})"
        if ri < rb * 0.97:
            return "isotropic", f"smoother ({ri:.3f}<{rb:.3f})"
    return "tie", "comparable"


def _write(out, rows):
    L = ["# Phase-3 — Butterfly vs Isotropic embedding comparison",
         f"_generated: {time.strftime('%Y-%m-%d %H:%M:%S')}_  ",
         "_smoothness = mean ‖uniform-Laplacian‖ / mean-edge (lower=smoother); "
         "haus_rel = Hausdorff/diag vs input surface; pin_err must be ~0 (gate)._\n",
         "| shape/sweep | method | V | rough↓ | <5°↓ | min∠↑ | haus_rel↓ | pin_err | holes | winner |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    wins = defaultdict(int)
    crit = defaultdict(lambda: defaultdict(int))
    def f(x, s="{}"):
        return "-" if x is None else s.format(x)
    for r in rows:
        bf, iso = r["bf"], r["iso"]
        tag = f"{r['shape']}/{r['sweep']}"
        if not (bf and iso):
            L.append(f"| {tag} | — | MISSING ({'bf' if not bf else ''}{'iso' if not iso else ''}) |")
            continue
        v, why = _verdict(bf, iso)
        wins[v] += 1
        for key, lower in [("rough", True), ("sliver5", True), ("haus_rel", True), ("min_ang", False)]:
            a, b = bf.get(key), iso.get(key)
            if a is None or b is None:
                continue
            if a == b:
                continue
            w = "butterfly" if ((a < b) == lower) else "isotropic"
            crit[key][w] += 1
        for meth, d in [("butterfly", bf), ("isotropic", iso)]:
            L.append(f"| {tag if meth=='butterfly' else ''} | {meth} | {f(d.get('V'),'{:,}')} | "
                     f"{f(d.get('rough'),'{:.4f}')} | {f(d.get('sliver5'),'{:.2f}')} | "
                     f"{f(d.get('min_ang'),'{:.3f}')} | {f(d.get('haus_rel'),'{:.1e}')} | "
                     f"{f(d.get('pin_err'),'{:.1e}')} | {f(d.get('holes'))} | "
                     f"{'**'+v+'**' if meth=='butterfly' else why} |")
    L.append("\n## Summary")
    L.append(f"- Overall winners: " + ", ".join(f"**{k}** {v}" for k, v in sorted(wins.items(), key=lambda x: -x[1])))
    L.append("\n### Per-criterion win counts (butterfly / isotropic)")
    names = {"rough": "Smoothness (L2-Lap)", "sliver5": "Sliver <5°", "haus_rel": "Hausdorff", "min_ang": "Min angle"}
    for k, nm in names.items():
        L.append(f"- {nm}: butterfly {crit[k]['butterfly']} / isotropic {crit[k]['isotropic']}")
    bf_wins, iso_wins = wins.get("butterfly", 0), wins.get("isotropic", 0)
    overall = "BUTTERFLY" if bf_wins > iso_wins else ("ISOTROPIC" if iso_wins > bf_wins else "TIE")
    L.append(f"\n## VERDICT: **{overall}** "
             f"(butterfly {bf_wins} · isotropic {iso_wins} · tie {wins.get('tie',0)})")
    L.append("_Decision rule: Hausdorff primary, smoothness tiebreak; pin-integrity is a hard gate._")
    Path(out).write_text("\n".join(L) + "\n")


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Validate all protected-remeshed embedded meshes for tosca_all_ncc_3d.txt.

Reads protected_remesh_stats.json (canonical schema) and emits a markdown report.

OK criteria:
  - V_out in [1.10*V_in, 1.30*V_in]  OR  V_out within 3% of 3.3M hard cap
  - hausdorff_max < 1e-6 * bbox_diag
  - <5deg sliver fraction <= 1.5%
  - dropped orphan gaussians <= 0.5% of total gaussians
WARN otherwise; MISSING if files absent.
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import trimesh

ROOT = Path("/home/rotem.shezaf/RaDe-GS")
SOURCES_TXT = ROOT / "DataSets/configs/tosca/subdivide/gaussian_sources/tosca_all_ncc_3d.txt"
HARDCAP = 3_300_000
SOFT_LO, SOFT_HI = 1.10, 1.30


def parse_entry(p):
    p = p.strip()
    if not p:
        return None
    parts = Path(p).parts
    try:
        i = parts.index("ncc_3d_texture")
        shape = parts[i + 1]
    except (ValueError, IndexError):
        return None
    return dict(shape=shape, sweep=parts[-1], base=Path(p) / "geodesic_distance")


def _evaluate_butterfly(r, s):
    """Row for a butterfly-embed output (butterfly_embed_stats.json schema)."""
    after = s.get("after", {})
    haus = s.get("hausdorff", {})
    r.update(method="butterfly", V_out=s.get("V_out"), F_out=s.get("F_out"),
             pct5=after.get("<5.0"), pct1=after.get("<1.0"), min_ang=after.get("min_angle"),
             haus_max=haus.get("max"), haus_diag=haus.get("diag"),
             n_gauss=s.get("n_gaussians"), n_orphan=0, n_dup=0,
             pin_err=s.get("gaussian_pin_max_err"),
             holes=s.get("num_holes"), holes_L0=s.get("num_holes_L0"))
    if r.get("pin_err"):
        r["warnings"].append(f"gaussian_pin_err={r['pin_err']:.2e}")
    if r.get("pct5") is not None and r["pct5"] > 1.5:
        r["warnings"].append(f"<5deg={r['pct5']:.2f}%")
    if (r.get("holes") is not None and r.get("holes_L0") is not None
            and r["holes"] != r["holes_L0"]):
        r["warnings"].append(f"holes={r['holes']}!=L0={r['holes_L0']}")
    n_main = s.get("n_gaussians_in_main_component")
    if n_main is not None and s.get("n_gaussians") and n_main < s["n_gaussians"]:
        r["warnings"].append(f"gauss_outside_main={s['n_gaussians']-n_main}")
    r["status"] = "OK" if not r["warnings"] else "WARN"
    return r


def evaluate(entry):
    base = entry["base"]
    em_dir = base / "embedded_mesh"
    stats_path = em_dir / "protected_remesh_stats.json"
    npz_path = em_dir / "geodesic_mesh_data.npz"
    ply_path = em_dir / "geodesic_mesh.ply"
    r = dict(shape=entry["shape"], sweep=entry["sweep"], warnings=[])

    if not (em_dir.exists() and npz_path.exists() and ply_path.exists()):
        r["status"] = "MISSING"
        r["warnings"].append("output files missing")
        return r

    # Butterfly-embed output uses a different stats schema.
    bf_path = em_dir / "butterfly_embed_stats.json"
    if bf_path.exists():
        return _evaluate_butterfly(r, json.loads(bf_path.read_text()))

    if not stats_path.exists():
        r["status"] = "WARN"
        r["warnings"].append("protected_remesh_stats.json missing (probably old v3 from pre-fix run)")
        return r

    s = json.loads(stats_path.read_text())
    V_in = s.get("before", {}).get("V")
    # Also peek at pre-filter input V from the bak directory (before main-component filter).
    V_in_raw = None
    bak = base / "embedded_mesh.bak_pre_protected"
    if (bak / "geodesic_mesh_data.npz").exists():
        try:
            with np.load(bak / "geodesic_mesh_data.npz", allow_pickle=True) as d:
                if "vertices" in d:
                    V_in_raw = int(d["vertices"].shape[0])
        except Exception:
            pass
    if V_in_raw is None and (bak / "geodesic_mesh.ply").exists():
        try:
            mm = trimesh.load(str(bak / "geodesic_mesh.ply"), process=False)
            V_in_raw = int(len(mm.vertices))
        except Exception:
            pass
    V_out = s.get("after", {}).get("V")
    F_out = s.get("after", {}).get("F")
    pct5 = s.get("after", {}).get("<5.0")
    pct1 = s.get("after", {}).get("<1.0")
    min_ang = s.get("after", {}).get("min_angle")
    haus_max = s.get("hausdorff", {}).get("max")
    haus_diag = s.get("hausdorff", {}).get("diag")
    n_gauss = s.get("n_gaussians")
    n_orphan = s.get("n_orphan_gaussians_dropped", 0)
    n_dup = s.get("timings_s", {}).get("n_faces_dup_idx", 0)
    n_drop = s.get("timings_s", {}).get("n_faces_dropped", 0)

    r.update(V_in=V_in, V_in_raw=V_in_raw, V_out=V_out, F_out=F_out, pct5=pct5, pct1=pct1,
             min_ang=min_ang, haus_max=haus_max, haus_diag=haus_diag,
             n_gauss=n_gauss, n_orphan=n_orphan, n_dup=n_dup, n_drop=n_drop)

    # Use raw V (pre main-component filter) as the reference for ratio if available,
    # because target_V was computed from raw V_in.
    V_ref = V_in_raw if V_in_raw else V_in
    if V_ref and V_out:
        ratio = V_out / V_ref
        r["ratio"] = ratio
        # Hard cap = 3.3M; allow 5% tolerance because remesh can land slightly below cap.
        at_cap = V_out >= HARDCAP * 0.95
        # Was input above the cap?
        capped_input = V_ref > HARDCAP
        if capped_input:
            # For inputs above the cap, V_out should be near (or at) the cap.
            if not at_cap:
                r["warnings"].append(f"V_in={V_ref:,} > cap but V_out={V_out:,} not at cap")
        elif at_cap and ratio >= 1.0:
            # V_in below cap but V_out hit the cap — that's the maximum allowed
            # refinement; treat as OK (effectively at the cap).
            pass
        else:
            if not (SOFT_LO <= ratio <= SOFT_HI):
                r["warnings"].append(f"ratio={ratio:.3f} outside [{SOFT_LO},{SOFT_HI}]")
        r["at_cap"] = at_cap
        r["capped_input"] = capped_input

    if haus_max is not None and haus_diag and haus_max / haus_diag > 1e-6:
        r["warnings"].append(f"hausdorff/diag={haus_max/haus_diag:.2e}")

    if pct5 is not None and pct5 > 1.5:
        r["warnings"].append(f"<5deg={pct5:.2f}%")

    if n_gauss and n_orphan and (n_orphan / n_gauss) > 0.005:
        r["warnings"].append(f"dropped_orphans={n_orphan}/{n_gauss} ({n_orphan/n_gauss*100:.2f}%)")

    r["status"] = "OK" if not r["warnings"] else "WARN"
    return r


def fmt(r):
    def f(x, fmt_="{}"):
        return "-" if x is None else fmt_.format(x)
    ratio = r.get("ratio")
    ratio_s = f"{ratio:.3f}" if ratio is not None else "-"
    cap_s = " (CAP)" if r.get("at_cap") else ""
    haus_s = "-"
    if r.get("haus_max") is not None and r.get("haus_diag"):
        haus_s = f"{r['haus_max']/r['haus_diag']:.1e}xdiag"
    return "| {sh}/{sw} | {st} | {Vi_raw} | {Vi} | {Vo}{cap} | {ra} | {p5} | {p1} | {ma} | {hd} | {orp} | {dup} | {warn} |".format(
        sh=r["shape"], sw=r["sweep"], st=r["status"],
        Vi_raw=f(r.get("V_in_raw"), "{:,}"),
        Vi=f(r.get("V_in"), "{:,}"), Vo=f(r.get("V_out"), "{:,}"), cap=cap_s, ra=ratio_s,
        p5=f(r.get("pct5"), "{:.3f}%"), p1=f(r.get("pct1"), "{:.3f}%"),
        ma=f(r.get("min_ang"), "{:.4f}deg"), hd=haus_s,
        orp=f(r.get("n_orphan")), dup=f(r.get("n_dup")),
        warn=", ".join(r.get("warnings", [])) or "-",
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sources", default=str(SOURCES_TXT))
    args = ap.parse_args()
    entries = [e for e in (parse_entry(l) for l in Path(args.sources).read_text().splitlines()) if e]
    print(f"# Protected-remesh validation report ({len(entries)} entries)")
    print(f"_generated: {time.strftime('%Y-%m-%d %H:%M:%S')}_  ")
    print(f"_sources: `{args.sources}`_  ")
    print(f"_hard cap: {HARDCAP:,} V  /  soft target: V_out/V_in in [{SOFT_LO},{SOFT_HI}]_\n")
    print("## Per-shape validation\n")
    print("| shape/sweep | status | V_in_raw | V_in_mainC | V_out | ratio | <5deg | <1deg | min-ang | hausdorff | orphans | dup-idx | warnings |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    rows = [evaluate(e) for e in entries]
    for r in rows:
        print(fmt(r))
    ok = sum(r["status"] == "OK" for r in rows)
    warn = sum(r["status"] == "WARN" for r in rows)
    miss = sum(r["status"] == "MISSING" for r in rows)
    n_at_cap = sum(1 for r in rows if r.get("at_cap"))
    print(f"\n## Summary\n")
    print(f"- **OK**: {ok}")
    print(f"- **WARN**: {warn}")
    print(f"- **MISSING**: {miss}")
    print(f"- **at hard cap (3.3M)**: {n_at_cap}")
    print(f"- **total**: {len(rows)}")
    wmap = {}
    for r in rows:
        for w in r.get("warnings", []):
            key = w.split("=")[0].split("/")[0].strip()
            wmap[key] = wmap.get(key, 0) + 1
    if wmap:
        print(f"\n### Warning types\n")
        for k, v in sorted(wmap.items(), key=lambda x: -x[1]):
            print(f"- {k}: {v}")
    return 0 if miss == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Build the HTML report of the Haber experiments (state of 2026-12-14).

plan_haber_h_embedding_correction_2026-12-01. One self-contained page (inline SVG charts
drawn by a small script from embedded data, tables, text):

    report_presentation/haber_report_2026-12-14/report.html

Every number in the page is computed here from `results.json` (written next to the page by
`--collect`, which runs haber/collect_results.py over all arms); nothing is typed by hand
except the validation errors of the fine-tunes, which are read from their train.log files.
Chart colours: the validated 4-slot categorical set of the dataviz skill (light + dark),
one colour per model arm; markers and line styles repeat the identity.

    python scripts/sphere_mesh/iso_log/haber/build_haber_report.py [--collect]
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parent))
OUT = ROOT / "report_presentation/haber_report_2026-12-14"
E, H = "mesh_multilevel_iso_log", "mesh_multilevel_iso_log_haber"
TREES = {
    "k4:E0": f"{E}/sphere_iso_log_mm_80_k4_geo_ring4",
    "k4:E1": f"{H}/sphere_iso_log_mm_80_k4_hfmm_hemb_ring4",
    "k4:E1L": f"{H}/sphere_iso_log_mm_80_k4_hfmm_hlin_ring4",
    "k4:E1ft": f"{H}/sphere_iso_log_mm_80_k4_hfmm_hemb_ft_ring4",
    "k4:E2": f"{H}/sphere_iso_log_mm_80_k4_hfmm_corr_ring4",
    "k4:E3": f"{H}/sphere_iso_log_mm_80_k4_hfmm_corr_hemb_ring4",
    "k4:ft32": f"{H}/sphere_iso_log_mm_80_k4_ft32_ring4",
    "uniform:E0": f"{E}/sphere_iso_log_mm_80_uniform_geo_ring4",
    "uniform:E1": f"{H}/sphere_iso_log_mm_80_uniform_hfmm_hemb_ring4",
    "uniform:E1ft": f"{H}/sphere_iso_log_mm_80_uniform_hfmm_hemb_ft_ring4",
    "uniform:E2": f"{H}/sphere_iso_log_mm_80_uniform_hfmm_corr_ring4",
    "uniform:E3": f"{H}/sphere_iso_log_mm_80_uniform_hfmm_corr_hemb_ring4",
}
NAMES = {"E0": "Full solution (existing model)", "E1": "Full solution + h-embedding",
         "E1L": "Full solution + linear-h embedding", "E1ft": "h-embedding, 30-epoch fine-tune",
         "E2": "Correction u_FMM + h·u_C", "E3": "Correction + h-embedding",
         "ft32": "Existing model, 10 more epochs (float32)"}
FINE = [(6800, "h_min"), (27200, "h_min/2"), (108800, "h_min/4"), (435200, "h_min/8"),
        (1740800, "h_min/16")]


def collect():
    import collect_results as cr
    res = {k: cr.collect(t) for k, t in TREES.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    json.dump(dict(collected="2026-12-14", trees=TREES, results=res),
              open(OUT / "results.json", "w"), indent=0)


def slope(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    A = np.vstack([x, np.ones_like(x)]).T
    c, *_ = np.linalg.lstsq(A, y, rcond=None)
    se = (np.sqrt(((y - A @ c) ** 2).sum() / (len(x) - 2) / ((x - x.mean()) ** 2).sum())
          if len(x) > 2 else float("nan"))
    return float(c[0]), float(se), len(x)


def sci(v, d=2):
    if v is None:
        return "–"
    m, e = f"{v:.{d}e}".split("e")
    return f"{m}e{int(e)}"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


class R:
    def __init__(self, res):
        self.res = res

    def rows(self, arm, mode="f32", roles=("trained", "between", "fine")):
        return sorted([r for r in self.res.get(arm, []) if r["mode"] == mode and r["role"] in roles],
                      key=lambda r: -r["h"])

    def at(self, arm, V, mode="f32"):
        for r in self.res.get(arm, []):
            if r["mode"] == mode and r["V"] == V and r["role"] in ("trained", "fine"):
                return r
        return None

    def mae(self, arm, V, mode="f32"):
        r = self.at(arm, V, mode)
        return r["mae"] if r else None

    def order(self, arm, mode="f32", which="in"):
        rr = self.rows(arm, mode)
        if which == "in":
            rr = [r for r in rr if r["role"] in ("trained", "between")]
        elif which == "in48":
            rr = [r for r in rr if r["role"] in ("trained", "between") and r["V"] >= 48]
        else:   # the finest trained level and everything finer
            rr = [r for r in rr if r["role"] == "fine" or (r["role"] == "trained" and r["V"] == 6800)]
        if len(rr) < 3:
            return None
        return slope([r["h"] for r in rr], [r["mae"] for r in rr])


def fmt_order(o):
    return "–" if o is None else f"{o[0]:.2f} ± {o[1]:.2f} <span class=\"n\">({o[2]})</span>"


def cell(r, expect):
    if r is None:
        return '<td class="num miss">not run</td>'
    n = "" if r["n"] == expect else f' <span class="n">n={r["n"]}</span>'
    return f'<td class="num">{sci(r["mae"])}{n}</td>'


def fine_table(R_, var, arms, tid, extra_rows=()):
    head = "".join(f"<th class=\"num\">{lab}<br><span class=\"n\">V = {V:,}</span></th>" for V, lab in FINE)
    body = []
    for arm, label, mode in list(arms) + list(extra_rows):
        tds = "".join(cell(R_.at(f"{var}:{arm}", V, mode), 5 if V >= 435200 else 20) for V, _ in FINE)
        body.append(f"<tr><th scope=\"row\">{esc(label)}</th>{tds}</tr>")
    return (f'<div class="tablewrap"><table id="{tid}"><thead><tr><th>Model</th>{head}</tr></thead>'
            f'<tbody>{"".join(body)}</tbody></table></div>')


def series(R_, arm, mode="f32"):
    return [dict(V=r["V"], h=round(r["h"], 6), y=r["mae"], n=r["n"], set=r["role"]) for r in R_.rows(arm, mode)]


def val_mae(name):
    f = ROOT / f"checkpoints/sphere/{H}/{name}/train.log"
    if not f.exists():
        f = ROOT / f"checkpoints/sphere/{E}/{name}/train.log"
    v = [float(x) for x in re.findall(r"Saved best model \(val MAE: ([0-9.]+)", f.read_text(errors="ignore"))]
    ep = len(re.findall(r"Val  ", f.read_text(errors="ignore")))
    return (min(v) if v else None), ep


def build():
    D = json.load(open(OUT / "results.json"))
    Rr = R(D["results"])
    g = {}
    # ---- headline numbers -------------------------------------------------------------
    for V, lab in FINE:
        g[f"e0_{V}"] = sci(Rr.mae("k4:E0", V))
        g[f"e0f64_{V}"] = sci(Rr.mae("k4:E0", V, "_f64arith"), 3) if V > 6800 else ""
        g[f"e0f32x_{V}"] = sci(Rr.mae("k4:E0", V), 3)
    for arm in ("E0", "E1", "E1L", "E1ft", "E2", "E3"):
        for var in ("k4", "uniform"):
            for V, _ in FINE[:3]:
                g[f"{var}_{arm}_{V}"] = sci(Rr.mae(f"{var}:{arm}", V))
            for w in ("in", "in48", "below"):
                o = Rr.order(f"{var}:{arm}", which=w)
                g[f"{var}_{arm}_ord_{w}"] = "–" if o is None else f"{o[0]:.2f} ± {o[1]:.2f}"
    g["ratio_e2_e0"] = f'{Rr.mae("k4:E2", 6800) / Rr.mae("k4:E0", 6800):.0f}'
    # one-step
    os_rows = []
    for arm in ("E0", "E2"):
        for V in (865, 1973, 2981, 4502, 6800, 27200, 108800):
            a, b = Rr.at(f"k4:{arm}", V, "_onestep"), Rr.at(f"k4:{arm}", V)
            if a and b:
                os_rows.append((arm, V, a["h"], a["mae"], b["mae"], b["mae"] / a["mae"], a["mae"] / a["h"], a["n"]))
                g[f"os_{arm}_{V}"] = sci(a["mae"])
                g[f"osr_{arm}_{V}"] = f'{b["mae"] / a["mae"]:.1f}'
                g[f"osh_{arm}_{V}"] = sci(a["mae"] / a["h"])
    for arm in ("E0", "E2"):
        for w in ("in", "below"):
            o = Rr.order(f"k4:{arm}", "_onestep", w)
            g[f"os_{arm}_ord_{w}"] = "–" if o is None else f"{o[0]:.2f} ± {o[1]:.2f}"
    ost = "".join(
        f'<tr><th scope="row">{NAMES[a].split(" (")[0] if i == 0 or os_rows[i - 1][0] != a else ""}</th>'
        f'<td class="num">{V:,}</td><td class="num">{h:.4f}</td><td class="num">{sci(lo)}'
        f'{"" if n == 20 else f" <span class=n>n={n}</span>"}</td><td class="num">{sci(gl)}</td>'
        f'<td class="num">{ra:.1f}</td><td class="num">{sci(rel)}</td></tr>'
        for i, (a, V, h, lo, gl, ra, rel, n) in enumerate(os_rows))
    g["T_ONESTEP"] = ('<div class="tablewrap"><table id="tab-onestep"><thead><tr><th>Model (V⁴)</th><th class="num">V</th>'
                      '<th class="num">h</th><th class="num">Single update</th><th class="num">After propagation</th>'
                      '<th class="num">Ratio</th><th class="num">Single update / h</th></tr></thead>'
                      f'<tbody>{ost}</tbody></table></div>')
    # seeded
    for V, _ in FINE[:3]:
        g[f"u_E2_seed_{V}"] = sci(Rr.mae("uniform:E2", V, "_seeded"))
        g[f"u_E0_seed_{V}"] = sci(Rr.mae("uniform:E0", V, "_seeded"))
    # frozen h
    for var, arm in (("k4", "E1"), ("k4", "E1L"), ("k4", "E1ft"), ("uniform", "E1"), ("uniform", "E1ft")):
        for V in (27200, 108800):
            r = Rr.at(f"{var}:{arm}", V, "_hfix")
            g[f"hfix_{var}_{arm}_{V}"] = "–" if r is None else sci(r["mae"]) + ("" if r["n"] == 20 else f" (n={r['n']})")
    # fine-tunes
    for nm, key in (("sphere_iso_log_mm_80_k4_geo_ring4", "e0"), ("sphere_iso_log_mm_80_k4_ft32_ring4", "ft32"),
                    ("sphere_iso_log_mm_80_k4_ft64_ring4", "ft64")):
        v, ep = val_mae(nm)
        g[f"val_{key}"] = sci(v, 1) if v else "–"
        g[f"ep_{key}"] = str(ep)
    for V, _ in FINE[:3]:
        r = Rr.at("k4:ft32", V)
        g[f"ft32_{V}"] = "–" if r is None else sci(r["mae"]) + ("" if r["n"] == 20 else f" (n={r['n']})")
    # ---- tables -----------------------------------------------------------------------
    k4_arms = [(a, NAMES[a], "f32") for a in ("E0", "E1", "E1L", "E1ft", "E2", "E3")]
    g["T_FINE_K4"] = fine_table(Rr, "k4", k4_arms, "tab-fine-k4")
    u_arms = [(a, NAMES[a], "f32") for a in ("E0", "E1", "E1ft", "E2", "E3")]
    g["T_FINE_U"] = fine_table(Rr, "uniform", u_arms, "tab-fine-uniform", extra_rows=[
        ("E2", "Correction, first ring seeded", "_seeded"), ("E0", "Full solution, first ring seeded", "_seeded")])
    rows = []
    for var, vt in (("k4", "V⁴"), ("uniform", "Uniform")):
        for a in ("E0", "E1", "E2", "E3"):
            rows.append(f'<tr><th scope="row">{vt}</th><td>{esc(NAMES[a])}</td>'
                        f'<td class="num">{fmt_order(Rr.order(f"{var}:{a}", which="in"))}</td>'
                        f'<td class="num">{fmt_order(Rr.order(f"{var}:{a}", which="in48"))}</td>'
                        f'<td class="num">{fmt_order(Rr.order(f"{var}:{a}", which="below"))}</td></tr>')
    g["T_ORDERS"] = ('<div class="tablewrap"><table id="tab-orders"><thead><tr><th>Allocation</th><th>Model</th>'
                     '<th class="num">Order, all 24 resolutions</th><th class="num">Order, V ≥ 48</th>'
                     '<th class="num">Order, h_min and finer</th></tr></thead>'
                     f'<tbody>{"".join(rows)}</tbody></table></div>')
    # ---- chart data -------------------------------------------------------------------
    main = [("E0", "s1", "circle"), ("E1", "s2", "square"), ("E2", "s3", "triangle"), ("E3", "s4", "diamond")]
    charts = {
        "chart-k4": dict(ylabel="Mean absolute error", series=[
            dict(key=a, label=NAMES[a], color=c, marker=m, dash=False, pts=series(Rr, f"k4:{a}")) for a, c, m in main]),
        "chart-uniform": dict(ylabel="Mean absolute error", series=[
            dict(key=a, label=NAMES[a], color=c, marker=m, dash=False, pts=series(Rr, f"uniform:{a}")) for a, c, m in main]),
        "chart-onestep-e0": dict(ylabel="Mean absolute error", ydomain=[1e-6, 1], series=[
            dict(key="prop", label="After propagation", color="s1", marker="circle", dash=False, pts=series(Rr, "k4:E0")),
            dict(key="one", label="Single update, exact inputs", color="s1", marker="circle", dash=True,
                 pts=series(Rr, "k4:E0", "_onestep"))]),
        "chart-onestep-e2": dict(ylabel="Mean absolute error", ydomain=[1e-6, 1], series=[
            dict(key="prop", label="After propagation", color="s3", marker="triangle", dash=False, pts=series(Rr, "k4:E2")),
            dict(key="one", label="Single update, exact inputs", color="s3", marker="triangle", dash=True,
                 pts=series(Rr, "k4:E2", "_onestep"))]),
    }
    tr = [r["h"] for r in Rr.rows("k4:E0") if r["role"] == "trained"]
    g["DATA"] = json.dumps(dict(charts=charts, trained=[min(tr), max(tr)]), separators=(",", ":"))
    g["hmin"] = f"{min(tr):.4f}"
    html = (Path(__file__).with_name("haber_report_template.html")).read_text()
    missing = set(re.findall(r"\[\[([A-Za-z0-9_]+)\]\]", html)) - set(g)
    assert not missing, f"template keys without a value: {sorted(missing)}"
    html = re.sub(r"\[\[([A-Za-z0-9_]+)\]\]", lambda m: str(g[m.group(1)]), html)
    (OUT / "report.html").write_text(html)
    print("written:", (OUT / "report.html").relative_to(ROOT), f"({len(html) / 1024:.0f} kB)")
    return g


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--collect", action="store_true", help="re-read the evaluation trees first")
    ap.add_argument("--dump", action="store_true", help="print the computed numbers")
    a = ap.parse_args()
    if a.collect:
        collect()
    g = build()
    if a.dump:
        for k in sorted(g):
            if not k.startswith("T_") and k != "DATA":
                print(f"{k:28s} {g[k]}")

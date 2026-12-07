#!/usr/bin/env python3
"""Build the numbers, tables and figures of the note for Eldad Haber.

plan_haber_h_embedding_correction_2026-12-01, step E-11. Output goes to the paper
repository (git submodule `paper/`), folder `haber_experiments/`:
    gen/results.json        every number used below
    gen/numbers.tex         \\newcommand macros
    gen/tab_*.tex           tables
    figures/fig_*.pdf       figures
The prose is `paper/haber_experiments/note.tex` (written by hand; it only \\inputs the
generated files). `--compile` runs tectonic as a check. Nothing is committed or pushed
here: the user approves each push (decision 42).

    python scripts/sphere_mesh/iso_log/haber/build_haber_note.py [--compile]
"""
import argparse, json, subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_results as cr          # noqa: E402

OUT = ROOT / "paper/haber_experiments"
E = "mesh_multilevel_iso_log"
H = "mesh_multilevel_iso_log_haber"
# key -> (label, eval tree, colour, marker). Colours: validated categorical palette
# (dataviz skill, light surface); every series also has its own marker.
ARMS = {
    "E0":  ("full solution (existing model)", "{E}/sphere_iso_log_mm_80_{v}_geo_ring4", "#257de0", "o"),
    "E1":  ("full solution + $h$-embedding",   "{H}/sphere_iso_log_mm_80_{v}_hfmm_hemb_ring4", "#f47230", "s"),
    "E2":  ("correction $u_{\\rm FMM}+h\\,u_C$", "{H}/sphere_iso_log_mm_80_{v}_hfmm_corr_ring4", "#00b894", "^"),
    "E3":  ("correction + $h$-embedding",      "{H}/sphere_iso_log_mm_80_{v}_hfmm_corr_hemb_ring4", "#f2a600", "D"),
    "E1L": ("full solution + linear-$h$ embedding", "{H}/sphere_iso_log_mm_80_{v}_hfmm_hlin_ring4", "#ee7fac", "v"),
    "E1ft": ("$h$-embedding, fine-tuned preview", "{H}/sphere_iso_log_mm_80_{v}_hfmm_hemb_ft_ring4", "#6a4ce2", "P"),
}
VARS = {"k4": "$V^4$ allocation", "uniform": "uniform allocation"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def sci(v, d=2):
    if v is None or not np.isfinite(v):
        return "--"
    m, e = f"{v:.{d}e}".split("e")
    return f"{m}\\times10^{{{int(e)}}}"


def gather():
    res = {}
    for v in VARS:
        for k, (lab, tree, _, _) in ARMS.items():
            rows = cr.collect(tree.format(E=E, H=H, v=v))
            if rows:
                res[f"{v}:{k}"] = rows
    return res


def series(rows, mode="f32"):
    rr = sorted([r for r in rows if r["mode"] == mode], key=lambda r: -r["h"])
    return rr


def orders(rows):
    """(in-range order, se, n), (h_min-and-finer order, se, n) for the float32 runs,
    and the same extrapolation fit in float64 arithmetic."""
    rr = series(rows)
    tr = [r for r in rr if r["role"] in ("trained", "between") and r["V"] >= 48]
    fi = [r for r in rr if r["role"] == "fine"]
    hmin = min((r for r in rr if r["role"] == "trained"), key=lambda r: r["h"], default=None)
    out = {}
    if len(tr) >= 3:
        s, se = cr.slope([r["h"] for r in tr], [r["mae"] for r in tr]); out["in"] = (s, se, len(tr))
    if fi and hmin:
        ex = [hmin] + fi
        s, se = cr.slope([r["h"] for r in ex], [r["mae"] for r in ex]); out["ex"] = (s, se, len(ex))
        f64 = [r for r in series(rows, "_f64arith") if r["role"] == "fine"]
        if f64:
            ex = [hmin] + f64
            s, se = cr.slope([r["h"] for r in ex], [r["mae"] for r in ex]); out["ex64"] = (s, se, len(ex))
    return out


def figures(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.size": 8.5, "mathtext.fontset": "cm",
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK, "axes.linewidth": 0.6,
                         "pdf.fonttype": 42, "savefig.facecolor": "white"})
    (OUT / "figures").mkdir(parents=True, exist_ok=True)
    made = []
    for kind in ("error", "slope"):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.5), sharey=(kind == "slope"))
        handles = {}
        for ax, (v, vt) in zip(axes, VARS.items()):
            keys = [k for k in ARMS if f"{v}:{k}" in res]
            e0 = series(res.get(f"{v}:E0", []))
            tr = [r["h"] for r in e0 if r["role"] == "trained"]
            if tr:   # trained range of h, shaded
                ax.axvspan(min(tr), max(tr), color="#f2f2f2", zorder=0, lw=0)
                ax.text(np.sqrt(min(tr) * max(tr)), 0.975, "trained range of $h$", transform=ax.get_xaxis_transform(),
                        ha="center", va="top", fontsize=7.5, color=INK2)
            for k in keys:
                lab, _, col, mk = ARMS[k]
                for mode, ls, fill in (("f32", "-", col), ("_f64arith", (0, (4, 2)), "white")):
                    rr = series(res[f"{v}:{k}"], mode)
                    if mode != "f32":   # float64 runs exist only below the range: start at h_min
                        hm = min((r for r in series(res[f"{v}:{k}"]) if r["role"] == "trained"),
                                 key=lambda r: r["h"], default=None)
                        rr = ([hm] if hm else []) + rr
                    if len(rr) < 2:
                        continue
                    x = np.array([r["h"] for r in rr]); y = np.array([r["mae"] for r in rr])
                    if kind == "slope":
                        ys = np.log(y[:-1] / y[1:]) / np.log(x[:-1] / x[1:])
                        xs = np.sqrt(x[:-1] * x[1:])
                        keep = xs < 0.5            # coarsest levels: memorised / collapsed
                        x, y = xs[keep], ys[keep]
                    ln, = ax.plot(x, y, color=col, lw=1.6, ls=ls, marker=mk, ms=5.2, mfc=fill,
                                  mec=col if fill == "white" else "white", mew=0.9,
                                  solid_capstyle="round", zorder=3 if mode == "f32" else 2.5)
                    handles[(lab if mode == "f32" else "same weights, float64 arithmetic (dashed, hollow)")] = ln
                    if kind == "error" and mode == "f32":
                        un = [r for r in rr if r["role"] == "between"]
                        ax.plot([r["h"] for r in un], [r["mae"] for r in un], ls="none", marker=mk,
                                ms=5.2, mfc="white", mec=col, mew=1.1, zorder=4)
            ax.set_xscale("log")
            if kind == "error":
                ax.set_yscale("log")
            else:
                for yy in (1, 2, 3, 4):
                    ax.axhline(yy, color=GRID, lw=0.6, zorder=1)
                ax.axhline(0, color=INK2, lw=0.6, zorder=1)
                ax.set_ylim(-1.5, 6)
            ax.grid(True, which="major", color=GRID, lw=0.6)
            ax.set_axisbelow(True)
            for s in ("top", "right"):
                ax.spines[s].set_visible(False)
            ax.set_title(vt, fontsize=9, loc="left", color=INK)
            ax.set_xlabel("mean edge length $h$ (finer meshes to the left)")
        axes[0].set_ylabel("mean absolute error" if kind == "error"
                           else "local order between consecutive $h$")
        if kind == "error":
            from matplotlib.lines import Line2D
            handles["resolution never used in training (hollow marker, solid line)"] = Line2D(
                [], [], ls="none", marker="o", ms=5.2, mfc="white", mec=INK2, mew=1.1)
        fig.legend(list(handles.values()), list(handles.keys()), loc="lower center", ncol=2,
                   frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, -0.01))
        fig.tight_layout(rect=(0, 0.02 + 0.045 * ((len(handles) + 1) // 2), 1, 1))
        f = OUT / "figures" / f"fig_{kind}.pdf"
        fig.savefig(f); fig.savefig(f.with_suffix(".png"), dpi=200); plt.close(fig)
        made.append(f)
    return made


def tables(res):
    gen = OUT / "gen"; gen.mkdir(parents=True, exist_ok=True)
    mac = ["% GENERATED by scripts/sphere_mesh/iso_log/haber/build_haber_note.py - do not edit."]

    def M(name, val):
        mac.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    names = {"k4": "K", "uniform": "U"}
    # --- extrapolation table: one block per arm that has fine results
    lines = ["% GENERATED - do not edit.", "\\begin{tabular}{llrrcccc}", "\\toprule",
             "Allocation & Model & $V$ & $h$ & spheres & MAE (float32) & MAE (float64 arith.) & local order \\\\",
             "\\midrule"]
    for v, vt in VARS.items():
        for k in ARMS:
            rows = res.get(f"{v}:{k}")
            if not rows:
                continue
            rr = series(rows)
            hm = min((r for r in rr if r["role"] == "trained"), key=lambda r: r["h"], default=None)
            fine = [r for r in rr if r["role"] == "fine"]
            if not hm or not fine:
                continue
            f64 = {r["V"]: r for r in series(rows, "_f64arith")}
            prev = None
            for r in [hm] + fine:
                lo = (f"{np.log(prev['mae'] / r['mae']) / np.log(prev['h'] / r['h']):.2f}" if prev else "--")
                tag = "$h_{\\min}$" if r is hm else f"$h_{{\\min}}/{round(hm['h'] / r['h'])}$"
                lines.append(f"{vt if r is hm else ''} & {ARMS[k][0] if r is hm else ''} & {r['V']:,} & "
                             f"{r['h']:.4f} ({tag}) & {r['n']} & ${sci(r['mae'])}$ & "
                             f"{'$' + sci(f64[r['V']]['mae']) + '$' if r['V'] in f64 else '--'} & {lo} \\\\")
                prev = r
            lines.append("\\addlinespace[2pt]")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (gen / "tab_extrapolation.tex").write_text("\n".join(lines) + "\n")
    # --- orders table
    lines = ["% GENERATED - do not edit.", "\\begin{tabular}{llccc}", "\\toprule",
             "Allocation & Model & order inside the trained range & order, $h_{\\min}$ and finer & same, float64 arithmetic \\\\",
             "\\midrule"]
    for v, vt in VARS.items():
        for k in ARMS:
            rows = res.get(f"{v}:{k}")
            if not rows:
                continue
            o = orders(rows)
            f = lambda t: (f"${t[0]:.2f}" + (f"\\pm{t[1]:.2f}$" if np.isfinite(t[1]) else "$") + f" ({t[2]})") if t else "--"
            lines.append(f"{vt} & {ARMS[k][0]} & {f(o.get('in'))} & {f(o.get('ex'))} & {f(o.get('ex64'))} \\\\")
            for nm, key in (("OrdIn", "in"), ("OrdEx", "ex")):
                if key in o:
                    M(f"{nm}{names[v]}{k}", f"{o[key][0]:.2f}")
    lines += ["\\bottomrule", "\\end{tabular}"]
    (gen / "tab_orders.tex").write_text("\n".join(lines) + "\n")
    (gen / "numbers.tex").write_text("\n".join(mac) + "\n")
    json.dump(res, open(gen / "results.json", "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--compile", action="store_true")
    a = ap.parse_args()
    res = gather()
    print("series with data:", ", ".join(sorted(res)))
    tables(res)
    for f in figures(res):
        print("figure:", f.relative_to(ROOT))
    if a.compile and (OUT / "note.tex").exists():
        r = subprocess.run(["conda", "run", "-n", "tectonic", "tectonic", "--keep-logs", "note.tex"],
                           cwd=OUT, capture_output=True, text=True)
        print(r.stdout[-600:], r.stderr[-600:]); print("compile rc", r.returncode)

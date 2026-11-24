"""Paper-style figures of the geodesic-paper-report skill (PDF vector + 300-dpi PNG).

Style layer (plan Q22/Q23): ICML column width 3.25 in (two-panel figures 6.75 in), serif
8 pt text, no in-image title (the LaTeX caption carries it), recessive grid, thin lines.
Colors/markers are FIXED per entity in the registry (`styles`, `k_styles`) — the same
Okabe-Ito assignments as the geodesic-viz-report-mesh skill, so the paper and the report
never disagree — and identity is never color-only (every series has its own marker and a
legend entry). Fitted orders use the report skill's `auto_asymptotic_mask` rule.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

import paper_data as D

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

COL_W, FULL_W = 3.25, 6.75
RC = {
    "font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.5,
    "axes.linewidth": 0.6, "lines.linewidth": 1.3, "lines.markersize": 3.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "mathtext.fontset": "cm",
    "axes.spines.top": False, "axes.spines.right": False,
}


def _graphs():
    return D.mit._skill_graphs()


def _ax_loglog(ax, xlabel, ylabel):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, which="major", linestyle=":", linewidth=0.4, alpha=0.5)
    ax.tick_params(width=0.5, length=2.5, which="both")


def _curve(ts: dict, row: dict, metric: str = "mae"):
    lv = [l for l in ts["levels"] if f"{metric}_mean" in row["stats"][l]]
    x = np.array([ts["h"][l] for l in lv])
    y = np.array([row["stats"][l][f"{metric}_mean"] for l in lv])
    e = np.array([row["stats"][l][f"{metric}_std"] for l in lv])
    return np.array(lv), x, y, e


def _draw(ax, x, y, e, color, marker, label, fit=True, ls="-", alpha=1.0, bars=True):
    order = np.argsort(x)
    x, y, e = x[order], y[order], e[order]
    if not bars:
        e = np.zeros_like(y)        # same artist type (legend handles stay uniform), no whiskers
    lo = np.minimum(e, y * 0.999)
    ax.errorbar(x, y, yerr=[lo, e], color=color, marker=marker, ls=ls, alpha=alpha,
                capsize=1.5 if bars else 0, elinewidth=0.5, capthick=0.5, markeredgewidth=0,
                label=label, zorder=3)
    if fit and len(x) >= 3:
        g = _graphs()
        sel = g.auto_asymptotic_mask(x, y)
        p, c = g._fit_order(x[sel], y[sel])
        if p is not None:
            xs = np.array([x[sel].min(), x[sel].max()])
            ax.plot(xs, np.exp(c) * xs ** p, ls=(0, (3, 2)), lw=0.7, color=color, alpha=0.8, zorder=2)
            return p
    return None


def _save(fig, out_dir: Path, name: str) -> list:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4)
    paths = [out_dir / f"{name}.pdf", out_dir / f"{name}.png"]
    # no creation dates / software strings: identical data => byte-identical files
    fig.savefig(paths[0], metadata={"CreationDate": None, "ModDate": None, "Producer": None, "Creator": None})
    fig.savefig(paths[1], dpi=300, metadata={"Software": None})
    plt.close(fig)
    return paths


def _label(row: dict, p) -> str:
    base = row.get("fig_label") or _plain(row["label"])
    return f"{base} ($p{{=}}{p:.2f}$)" if p is not None else base


def _plain(label: str) -> str:
    return (label.replace(r"$^\dagger$", "").replace(r"\quad + ", "").replace("~", " ")
            .replace(r"Alg. 1", "Alg. 1").strip())


def convergence(ts: dict, keys: list, styles: dict, out_dir: Path, name: str) -> list:
    """Error vs mean edge length for the main rows, with fitted asymptotic orders."""
    rows = [r for r in D.visible_rows(ts, keys) if r["has_data"]]
    if not rows:
        return []
    with plt.rc_context(RC):
        fig, ax = plt.subplots(figsize=(COL_W, 2.75))
        _ax_loglog(ax, r"mean edge length $\bar h$", "mean absolute error")
        handles = []
        for r in rows:
            _lv, x, y, e = _curve(ts, r)
            st = styles[r["style"]]
            p = _draw(ax, x, y, e, st["color"], st["marker"], "tmp",
                      bars=ts["ds"].get("error_bars", True))
            handles.append((ax.containers[-1], _label(r, p)))
        ax.legend([h for h, _ in handles], [l for _, l in handles], frameon=False,
                  loc="lower right", handlelength=1.6, borderaxespad=0.2)
        return _save(fig, out_dir, name)


def allocation(ts: dict, k_styles: dict, out_dir: Path, name: str, huberman_ring: int = 4) -> list:
    """Different training-data allocations V^k: left = ours, right = the Huberman baseline."""
    fams = {
        "ours": [r for r in ts["rows"] if r.get("family") == "ours" and r["has_data"] and "k" in r],
        "huberman": [r for r in ts["rows"] if r.get("family") == "huberman" and r["has_data"]
                     and "k" in r and r.get("ring") == huberman_ring and not r.get("nofloor")],
    }
    panels = [(k, v) for k, v in fams.items() if v]
    if not panels:
        return []
    titles = {"ours": "Ours", "huberman": f"Huberman et al. ({huberman_ring}-ring)"}
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(panels), figsize=(FULL_W if len(panels) > 1 else COL_W, 2.6),
                                 sharey=True, squeeze=False)
        for ax, (fam, rows) in zip(axes[0], panels):
            _ax_loglog(ax, r"mean edge length $\bar h$", "mean absolute error" if ax is axes[0][0] else "")
            hs = []
            for r in sorted(rows, key=lambda r: r["k"]):
                st = k_styles[r["k"]] if r["k"] in k_styles else k_styles[str(r["k"])]
                _lv, x, y, e = _curve(ts, r)
                _draw(ax, x, y, e, st["color"], st["marker"], st["label"], fit=False)
                hs.append((ax.containers[-1], st["label"]))
            ax.set_title(titles[fam], pad=3)
            # curves rise towards the upper right, so the upper-left corner is always free
            ax.legend([h for h, _ in hs], [l for _, l in hs], frameon=False, loc="upper left",
                      title="examples per level", title_fontsize=6.5, handlelength=1.6,
                      borderaxespad=0.2)
        return _save(fig, out_dir, name)


def datasize(dz: dict, styles: dict, out_dir: Path, name: str, levels=(1,), also_macro=True) -> list:
    """Propagation (fast-marching) MAE vs number of training examples (Q24)."""
    quantities = [("fm", l, f"finest resolution" if l == 1 else f"level {l}") for l in levels]
    if also_macro:
        quantities.append(("fm_macro", None, "mean over all resolutions"))
    series = {}
    for f in dz["families"]:
        for q, lvl, _t in quantities:
            pts = []
            for n in dz["sizes"]:
                c = f["cells"][n]
                v = c.get("fm_macro") if q == "fm_macro" else (c.get("fm") or {}).get(lvl)
                if v is not None:
                    pts.append((dz["full_pool"] if n < 0 else n, v))
            series[(f["key"], q, lvl)] = pts
    if not any(len(v) >= 2 for v in series.values()):
        return []
    fam_style = {"transformer": ("ours", "Ours"), "deep_solver": ("huberman", "Huberman et al.")}
    with plt.rc_context(RC):
        fig, axes = plt.subplots(1, len(quantities), figsize=(FULL_W if len(quantities) > 1 else COL_W, 2.5),
                                 squeeze=False)
        for ax, (q, lvl, title) in zip(axes[0], quantities):
            _ax_loglog(ax, r"training examples $N$", "mean absolute error" if ax is axes[0][0] else "")
            for f in dz["families"]:
                pts = series[(f["key"], q, lvl)]
                if len(pts) < 1:
                    continue
                sk, lab = fam_style.get(f["key"], ("ours", f["key"]))
                st = styles[sk]
                xs, ys = zip(*sorted(pts))
                ax.plot(xs, ys, color=st["color"], marker=st["marker"], markeredgewidth=0, label=lab)
            ax.set_title(title, pad=3)
            ax.legend(frameon=False, loc="upper right", handlelength=1.6)
        return _save(fig, out_dir, name)

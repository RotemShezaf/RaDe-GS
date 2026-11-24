"""Convergence graphs (report items 2-5) from report_mesh/metrics.csv.

All graphs: X = mean edge length (log), Y = MAE in raw geodesic units (log),
one point per level connected by lines, macro aggregation (per-shape MAE ->
mean across shapes). Error bars (std across shapes; per-shape graphs: std of
|err| across points) on every point EXCEPT the all-animals-lines graph
(item 4), which would be too crowded.

Outputs (into <eval_dir>/report_mesh/graphs/):
  item2_all_animals_mine.png / item2_all_animals_with_baselines.png
  per_animal/item3_<animal>_{mine,with_baselines}.png
  item4_animals_lines_mine.png
  per_shape/item5_<shape>_{mine,with_baselines}.png
  itemA_convergence_slopes_{allfit,asymptotic}.png   (fitted order p per METHOD)
  itemB_shapes_lines_mine_{allfit,asymptotic}.png    (fitted order p per SHAPE)
  itemC_arms_{allfit,asymptotic}.png                 (fitted order p per ARM,
                                                      only with --arms)

Convergence-rate graphs (2026-08-05): itemA/itemB/itemC annotate the fitted
order p of MAE ~ C h^p (least squares on log MAE vs log h) and draw the fit as
a dashed line. Each comes in TWO fit variants:
  * allfit     — fit over EVERY level present (honest but blends regimes when
                 the coarse end saturates).
  * asymptotic — fit over the AUTO-DETECTED asymptotic range: the longest
                 contiguous run of level intervals whose LOCAL order
                 p_i = dlog(MAE)/dlog(h) is >= max(rate_floor,
                 keep_frac x median(p_i)). This drops a saturated coarse tail
                 (error plateaus, p_i -> 0) and any flattened fine end.
                 Range is chosen PER METHOD/SHAPE/ARM and printed in the label;
                 --fit_levels forces one shared range instead.

Colors: fixed-order published CVD-safe palettes (Okabe-Ito for methods,
Petroff-10 for animals) with distinct markers as secondary encoding — hues are
assigned to entities alphabetically and never re-cycled when subsets are drawn.

Usage:
    python graphs.py --eval_dir <eval_output_dir> [--methods vtp,fmm,heat]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_report_lib as lib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Okabe-Ito (CVD-safe): fixed method -> color/marker. GT never appears here
# (its error is identically 0); black is reserved for the overall-mean line.
METHOD_STYLE = {
    "ours":  {"color": "#0072B2", "marker": "o", "label": "Ours"},
    "vtp":   {"color": "#D55E00", "marker": "s", "label": "VTP"},
    "fmm":   {"color": "#009E73", "marker": "^", "label": "FMM"},
    "heat":  {"color": "#CC79A7", "marker": "D", "label": "Heat"},
    "gdist": {"color": "#E69F00", "marker": "v", "label": "MMP (gdist)"},
}

# Petroff 10-color CVD-friendly palette; assigned to animals ALPHABETICALLY
# (fixed identity mapping — a filtered graph never repaints survivors).
PETROFF10 = ["#3f90da", "#ffa90e", "#bd1f01", "#94a4a2", "#832db6",
             "#a96b59", "#e76300", "#b9ac70", "#717581", "#92dadd"]
ANIMAL_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*", "<", ">"]


def animal_style(all_animals):
    ordered = sorted(set(all_animals))
    return {a: {"color": PETROFF10[i % len(PETROFF10)],
                "marker": ANIMAL_MARKERS[i % len(ANIMAL_MARKERS)],
                "label": a}
            for i, a in enumerate(ordered)}


def _new_ax(title):
    fig, ax = plt.subplots(figsize=(7.2, 5.2), dpi=200)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Mean edge length (log)")
    ax.set_ylabel("MAE — geodesic units (log)")
    ax.set_title(title, fontsize=11)
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    return fig, ax


def _series(ax, x, y, yerr, style, lw=1.8, ms=5.5, alpha=1.0, zorder=3):
    """One connected per-level series; error bars clipped for the log axis."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    order = np.argsort(x)
    x, y = x[order], y[order]
    if yerr is not None:
        e = np.asarray(yerr, float)[order]
        lo = np.minimum(e, y * 0.999)  # keep lower bar positive on log scale
        ax.errorbar(x, y, yerr=[lo, e], color=style["color"], marker=style["marker"],
                    lw=lw, ms=ms, capsize=2.5, elinewidth=0.9, alpha=alpha,
                    label=style["label"], zorder=zorder)
    else:
        ax.plot(x, y, color=style["color"], marker=style["marker"], lw=lw, ms=ms,
                alpha=alpha, label=style["label"], zorder=zorder)


def _macro(df):
    """Per (method, level): mean/std across shapes of per-shape MAE + mean edge."""
    g = df.groupby(["method", "level"])
    return g.agg(mae=("mae", "mean"), std=("mae", "std"),
                 x=("mean_edge", "mean"), n=("mae", "size")).reset_index().fillna(0.0)


def _plot_macro(df, methods, path, title, errbars=True):
    agg = _macro(df)
    fig, ax = _new_ax(title)
    for m in methods:
        sub = agg[agg.method == m]
        if not len(sub):
            continue
        _series(ax, sub.x, sub.mae, sub["std"] if errbars else None, METHOD_STYLE[m])
    if len(methods) > 1 or True:
        ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def item2_all_animals(df, methods, out_dir):
    _plot_macro(df, ["ours"], out_dir / "item2_all_animals_mine.png",
                "All animals — mean MAE per level (Ours)")
    _plot_macro(df, ["ours"] + methods,
                out_dir / "item2_all_animals_with_baselines.png",
                "All animals — mean MAE per level (Ours vs baselines)")


def item3_per_animal(df, methods, out_dir):
    d = out_dir / "per_animal"
    d.mkdir(exist_ok=True)
    for animal, sub in df.groupby("animal"):
        n_shapes = sub["shape"].nunique()
        _plot_macro(sub, ["ours"], d / f"item3_{animal}_mine.png",
                    f"{animal} — mean MAE per level (Ours, {n_shapes} shapes)")
        _plot_macro(sub, ["ours"] + methods,
                    d / f"item3_{animal}_with_baselines.png",
                    f"{animal} — mean MAE per level (Ours vs baselines)")


def item4_animal_lines(df, out_dir):
    ours = df[df.method == "ours"]
    styles = animal_style(ours["animal"].unique())
    fig, ax = _new_ax("All animals — mean MAE per level (Ours)")
    for animal, sub in ours.groupby("animal"):
        agg = _macro(sub)
        _series(ax, agg.x, agg.mae, None, styles[animal], lw=1.4, ms=4.5, alpha=0.9)
    overall = _macro(ours)
    _series(ax, overall.x, overall.mae, None,
            {"color": "black", "marker": "", "label": "overall mean"},
            lw=2.4, zorder=5)
    ax.lines[-1].set_linestyle("--")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    path = out_dir / "item4_animals_lines_mine.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def item5_per_shape(df, methods, out_dir):
    d = out_dir / "per_shape"
    d.mkdir(exist_ok=True)
    for shape, sub in df.groupby("shape"):
        for suffix, ms in (("mine", ["ours"]), ("with_baselines", ["ours"] + methods)):
            fig, ax = _new_ax(f"{shape} — MAE per level"
                              + ("" if suffix == "mine" else " (vs baselines)"))
            for m in ms:
                s = sub[sub.method == m].sort_values("mean_edge")
                if not len(s):
                    continue
                # single-shape: error bar = std of |err| across points
                _series(ax, s.mean_edge, s.mae, s.std_abs, METHOD_STYLE[m])
            ax.legend(frameon=False, fontsize=9)
            path = d / f"item5_{shape}_{suffix}.png"
            fig.tight_layout()
            fig.savefig(path, bbox_inches="tight")
            plt.close(fig)
    print(f"  wrote per-shape graphs for {df['shape'].nunique()} shapes -> {d}")


# ----------------------------------------------------------------------------
#  Convergence-order fits (itemA / itemB / itemC, 2026-08-05)
# ----------------------------------------------------------------------------
# Auto asymptotic-range defaults. Validated on the sphere_iso_log k4 eval
# (16 log levels 6800->14): local orders are ~3.2-4.3 across levels 2-13, drop
# to 0.1-0.6 at the saturated coarse tail (levels 14-16, where MAE plateaus
# because a 14-48 vertex polyhedron cannot represent the analytic sphere
# geodesic) and to ~2.0 at the finest interval -> the rule selects levels 2-13.
AUTO_KEEP_FRAC = 0.6    # keep intervals with local order >= frac x median
AUTO_RATE_FLOOR = 0.5   # ...but never below this absolute order
AUTO_FINE_TRIM = 1      # drop N points off the run's FINE end when a roll-off
                        # interval sits below it (see auto_asymptotic_mask)
# Collapse-jump exclusion (2026-11-17). A learned solver evaluated far outside its
# training resolutions does not degrade smoothly: between two adjacent coarse levels
# the error can jump by an order of magnitude (sphere_iso_log k4: 4e-2 -> 2e-1 between
# levels 12 and 13, local order 7.6; k2: local orders 8.0 and 12.3). Such an interval
# clears the LOWER threshold, so it used to sit inside the "asymptotic" run and inflate
# the fitted order (k4 3.83 instead of 3.63; k2 4.30 instead of 2.68). An interval is
# now also dropped when its local order is a HIGH outlier among the candidate intervals:
#     p_i > median + max(AUTO_JUMP_K x 1.4826 x MAD, AUTO_JUMP_MIN_FRAC x median).
# The MIN_FRAC floor keeps a clean power law (tiny MAD) from being cut by noise.
# AUTO_JUMP_K = 0 disables the exclusion (the pre-2026-11-17 rule).
AUTO_JUMP_K = 3.0
AUTO_JUMP_MIN_FRAC = 0.5
ARM_PALETTE = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
ARM_MARKERS = ["o", "s", "^", "D", "v", "P"]


def _fit_order(x, y):
    """Least-squares convergence order p of MAE ~ C h^p (log-log slope)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y) & (x > 0) & (y > 0)
    if ok.sum() < 2:
        return None, None
    p, c = np.polyfit(np.log(x[ok]), np.log(y[ok]), 1)
    return float(p), float(c)


def local_orders(x, y):
    """Local order per consecutive interval, in x-ascending order.

    Returns (x_sorted, y_sorted, p) with len(p) == len(x) - 1.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    o = np.argsort(x)
    xs, ys = x[o], y[o]
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.diff(np.log(ys)) / np.diff(np.log(xs))
    return xs, ys, p


def jump_ceiling(p_candidates, jump_k=None, jump_min_frac=None):
    """Upper bound on the local order of an interval that may enter the asymptotic
    run (None = no bound). See the AUTO_JUMP_K comment above."""
    jump_k = AUTO_JUMP_K if jump_k is None else jump_k
    jump_min_frac = AUTO_JUMP_MIN_FRAC if jump_min_frac is None else jump_min_frac
    kp = np.asarray(p_candidates, float)
    if not jump_k or len(kp) < 3:
        return None
    med = float(np.median(kp))
    mad = 1.4826 * float(np.median(np.abs(kp - med)))
    return med + max(float(jump_k) * mad, float(jump_min_frac) * med)


def interval_classes(x, y, keep_frac=AUTO_KEEP_FRAC, rate_floor=AUTO_RATE_FLOOR,
                     jump_k=None):
    """Classify the level intervals (x-ascending order, len(x) - 1 of them).

    Returns (keep, jump): `keep[i]` = the interval converges steadily (local order
    above the lower threshold and not a collapse jump), `jump[i]` = the interval
    clears the lower threshold but is a high outlier (see AUTO_JUMP_K). Both are
    None when the data is degenerate.
    """
    _, _, p = local_orders(x, y)
    finite = p[np.isfinite(p)]
    if not len(finite):
        return None, None
    thr = max(float(rate_floor), float(keep_frac) * float(np.median(finite)))
    keep = np.isfinite(p) & (p >= thr)
    jump = np.zeros(len(p), bool)
    ceil = jump_ceiling(p[keep], jump_k)
    if ceil is not None:
        jump = keep & (p > ceil)
        keep = keep & ~jump
    return keep, jump


def auto_asymptotic_mask(x, y, keep_frac=AUTO_KEEP_FRAC,
                         rate_floor=AUTO_RATE_FLOOR,
                         fine_trim=AUTO_FINE_TRIM, jump_k=None):
    """Boolean mask (over the INPUT order) of the auto-detected asymptotic run.

    Keeps the longest contiguous run of intervals whose local order clears
    max(rate_floor, keep_frac x median(local order)) — i.e. the stretch where
    the method actually converges — and returns the points spanning it.
    Falls back to "keep everything" when the data is too short/degenerate.

    `fine_trim` (default 1) drops that many points from the FINE end of the
    run, but ONLY when the run is bounded below by a degraded interval — i.e.
    a floor is already forming at the fine end (model accuracy limit, float
    precision, FM error accumulation), which partly contaminates the run's own
    finest point. A run that reaches the finest level with no roll-off below it
    is a clean power law and is never trimmed. Set 0 to disable.

    `jump_k` (default: module AUTO_JUMP_K) additionally drops intervals whose
    local order is a high outlier — the collapse jump of a learned solver
    outside its training resolutions — so the jump can neither sit inside the
    run nor bridge two runs. 0 disables.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    if n < 3:
        return np.ones(n, bool)
    order = np.argsort(x)
    keep, _jump = interval_classes(x, y, keep_frac, rate_floor, jump_k)
    if keep is None:
        return np.ones(n, bool)
    best_len = best_start = -1
    i = 0
    while i < len(keep):
        if not keep[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(keep) and keep[j + 1]:
            j += 1
        if (j - i + 1) > best_len:
            best_len, best_start = j - i + 1, i
        i = j + 1
    if best_len <= 0:
        return np.ones(n, bool)
    lo, hi = best_start, best_start + best_len          # point span [lo, hi]
    # Fine-end roll-off present (run does not start at the finest point)?
    if fine_trim and lo > 0:
        lo = min(lo + int(fine_trim), hi - 1)           # never collapse the run
    sel_sorted = np.zeros(n, bool)
    sel_sorted[lo:hi + 1] = True
    out = np.zeros(n, bool)
    out[order] = sel_sorted
    return out


def _select_fit(x, y, levels, fit_mode, fit_levels=None, fine_trim=None):
    """Mask of points entering the fit + a human label for the range.

    `fit_levels` pins the range explicitly (applies to whichever variant it is
    passed for); otherwise `allfit` uses every level and `asymptotic`
    auto-detects.
    """
    x = np.asarray(x, float)
    levels = np.asarray(levels)
    if fit_levels:
        sel = np.isin(levels, list(fit_levels))
    elif fit_mode == "asymptotic":
        sel = auto_asymptotic_mask(
            x, y, fine_trim=AUTO_FINE_TRIM if fine_trim is None else fine_trim)
    else:
        sel = np.ones(len(x), bool)
    if sel.sum() >= 2:
        lv = np.sort(levels[sel])
        rng = f"L{lv[0]}-{lv[-1]}" if len(lv) > 1 else f"L{lv[0]}"
    else:
        rng = "n/a"
    return sel, rng


def _draw_fit(ax, x, y, sel, color):
    """Dashed least-squares fit line spanning the full x range."""
    p, c = _fit_order(np.asarray(x)[sel], np.asarray(y)[sel])
    if p is None:
        return None
    xs = np.asarray(sorted(np.asarray(x, float)))
    ax.plot(xs, np.exp(c) * xs ** p, ls="--", lw=1.0, color=color,
            alpha=0.75, zorder=2)
    return p


def _fmt_levels(levels):
    """Compact level spec: [2,3,4] -> 'L2-4'; [2,5,6] -> 'L2,5-6'."""
    lv = sorted(set(int(v) for v in levels))
    if not lv:
        return "n/a"
    parts, start, prev = [], lv[0], lv[0]
    for v in lv[1:] + [None]:
        if v == prev + 1:
            prev = v
            continue
        parts.append(f"{start}-{prev}" if prev > start else f"{start}")
        start = prev = v
    return "L" + ",".join(parts)


def _fit_title(base, fit_mode, fit_levels):
    if fit_levels:
        return (f"{base}\ndashed = least-squares fit over "
                f"{_fmt_levels(fit_levels)}")
    if fit_mode == "asymptotic":
        return (f"{base}\ndashed = least-squares fit over the AUTO-DETECTED "
                f"asymptotic range (per curve)")
    return f"{base}\ndashed = least-squares fit over ALL levels"


def _annotate_right(ax, items):
    """Right-edge 'p=…' labels without collisions (2026-11-16).

    `items` = [(x, y, text, color)], each anchored at its curve's coarsest
    point. Labels are spread vertically (log space) so that neighbours never
    overlap — needed once several learned methods share the plot.
    """
    if not items:
        return
    lo, hi = ax.get_ylim()
    gap = (np.log10(hi) - np.log10(lo)) / 26.0          # ~one text line
    items = sorted(items, key=lambda t: t[1])
    ys = []
    for _x, y, _t, _c in items:
        ly = np.log10(y)
        if ys and ly < ys[-1] + gap:
            ly = ys[-1] + gap
        ys.append(ly)
    for (x, y, text, color), ly in zip(items, ys):
        moved = abs(ly - np.log10(y)) > 1e-9
        ax.annotate(text, xy=(x, y), xytext=(x * 1.06, 10 ** ly),
                    textcoords="data", color=color, fontsize=8.5,
                    fontweight="bold", va="center", annotation_clip=False,
                    arrowprops=(dict(arrowstyle="-", color=color, lw=0.6, alpha=0.6)
                                if moved else None))


def itemA_convergence_slopes(df, methods, out_dir, fit_mode, fit_levels=None,
                             suffix=""):
    """MAE vs h with the fitted convergence order p annotated PER METHOD."""
    agg = _macro(df)
    all_methods = ["ours"] + [m for m in methods if m != "ours"]
    fig, ax = _new_ax(_fit_title("Convergence and fitted order — per method",
                                 fit_mode, fit_levels))
    ymax = 0.0
    notes = []
    for m in all_methods:
        sub = agg[agg.method == m].sort_values("x")
        if len(sub) < 2:
            continue
        style = METHOD_STYLE[m]
        _series(ax, sub.x, sub.mae, sub["std"], style)
        sel, rng = _select_fit(sub.x.values, sub.mae.values, sub.level.values,
                               fit_mode, fit_levels)
        p = _draw_fit(ax, sub.x.values, sub.mae.values, sel, style["color"])
        if p is not None:
            notes.append((float(sub.x.values[-1]), float(sub.mae.values[-1]),
                          f"p={p:.2f} ({rng})", style["color"]))
            ymax = max(ymax, float(sub.mae.values[-1]))
    _annotate_right(ax, notes)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    path = out_dir / f"itemA_convergence_slopes_{suffix}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def itemB_shape_lines(df, out_dir, fit_mode, fit_levels=None, suffix=""):
    """Per-SHAPE convergence of Ours, each labelled with its own fitted p."""
    ours = df[df.method == "ours"]
    shapes = sorted(ours["shape"].unique())
    if len(shapes) < 2:
        return
    cmap = plt.get_cmap("tab20")
    fig, ax = _new_ax(_fit_title("Per-shape convergence of Ours",
                                 fit_mode, fit_levels))
    for i, shape in enumerate(shapes):
        sub = _macro(ours[ours["shape"] == shape]).sort_values("x")
        if len(sub) < 2:
            continue
        color = cmap(i % 20)
        sel, _ = _select_fit(sub.x.values, sub.mae.values, sub.level.values,
                             fit_mode, fit_levels)
        p, _c = _fit_order(sub.x.values[sel], sub.mae.values[sel])
        lbl = f"{shape} (p={p:.2f})" if p is not None else shape
        ax.plot(sub.x, sub.mae, color=color, lw=1.1, ms=3.5, marker="o",
                alpha=0.85, label=lbl, zorder=3)
    overall = _macro(ours).sort_values("x")
    sel, rng = _select_fit(overall.x.values, overall.mae.values,
                           overall.level.values, fit_mode, fit_levels)
    p, _c = _fit_order(overall.x.values[sel], overall.mae.values[sel])
    ax.plot(overall.x, overall.mae, color="black", lw=2.4, ls="--",
            label=f"mean (p={p:.2f}, {rng})" if p is not None else "mean",
            zorder=5)
    ax.legend(frameon=False, fontsize=7, ncol=3)
    path = out_dir / f"itemB_shapes_lines_mine_{suffix}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def itemC_arms(arm_dfs, out_dir, fit_mode, fit_levels=None, suffix=""):
    """Cross-ARM convergence: one curve per training variant, fitted p each.

    `arm_dfs` maps an arm label -> that arm's metrics dataframe. Only the
    "ours" rows are used, so the curves are directly comparable.
    """
    if len(arm_dfs) < 2:
        return
    fig, ax = _new_ax(_fit_title("Convergence and fitted order — per training arm",
                                 fit_mode, fit_levels))
    notes = []
    for i, (label, adf) in enumerate(arm_dfs.items()):
        sub = _macro(adf[adf.method == "ours"]).sort_values("x")
        if len(sub) < 2:
            continue
        style = {"color": ARM_PALETTE[i % len(ARM_PALETTE)],
                 "marker": ARM_MARKERS[i % len(ARM_MARKERS)], "label": label}
        _series(ax, sub.x, sub.mae, sub["std"], style)
        sel, rng = _select_fit(sub.x.values, sub.mae.values, sub.level.values,
                               fit_mode, fit_levels)
        p = _draw_fit(ax, sub.x.values, sub.mae.values, sel, style["color"])
        if p is not None:
            notes.append((float(sub.x.values[-1]), float(sub.mae.values[-1]),
                          f"p={p:.2f} ({rng})", style["color"]))
    _annotate_right(ax, notes)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    path = out_dir / f"itemC_arms_{suffix}.png"
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print(f"  wrote {path}")


def write_rate_table(df, arm_dfs, out_dir, fit_levels=None, asym_levels=None):
    """CSV of local + fitted orders behind itemA/itemC (auditable numbers)."""
    import pandas as pd
    rows = []
    sources = [("solver", m, df[df.method == m]) for m in sorted(df.method.unique())]
    sources += [("arm", lbl, adf[adf.method == "ours"])
                for lbl, adf in (arm_dfs or {}).items()]
    for kind, label, sub in sources:
        agg = _macro(sub).sort_values("x")
        if len(agg) < 2:
            continue
        x, y, lv = agg.x.values, agg.mae.values, agg.level.values
        xs, ys, p_loc = local_orders(x, y)
        order = np.argsort(x)
        lv_sorted = lv[order]
        for i, p in enumerate(p_loc):
            rows.append({"kind": kind, "label": label,
                         "level_from": int(lv_sorted[i]),
                         "level_to": int(lv_sorted[i + 1]),
                         "h_from": xs[i], "h_to": xs[i + 1],
                         "mae_from": ys[i], "mae_to": ys[i + 1],
                         "local_order": p})
        for mode, sfx in (("allfit", "all"), ("asymptotic", "asym")):
            lvls = (asym_levels or fit_levels) if mode == "asymptotic" else fit_levels
            sel, rng = _select_fit(x, y, lv, mode, lvls)
            fp, _c = _fit_order(x[sel], y[sel])
            rows.append({"kind": kind, "label": label, "level_from": None,
                         "level_to": None, "h_from": None, "h_to": None,
                         "mae_from": None, "mae_to": None,
                         "local_order": None,
                         "fit_mode": sfx, "fit_range": rng, "fitted_order": fp})
    if not rows:
        return
    path = out_dir / "convergence_rates.csv"
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"  wrote {path}")


def main(argv=None) -> int:
    global AUTO_FINE_TRIM, AUTO_JUMP_K
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--metrics", default=None,
                    help="Default: <eval_dir>/report_mesh/metrics.csv")
    ap.add_argument("--methods", default="vtp,fmm,heat",
                    help="Baselines to include in the *_with_baselines variants")
    ap.add_argument("--arms", default="",
                    help="Cross-arm comparison (itemC): comma-separated "
                         "label=<eval_dir_or_metrics.csv> pairs, e.g. "
                         "'uniform=/a/eval,k1=/b/eval'. Needs >=2 to render.")
    ap.add_argument("--fit_levels", default="",
                    help="Force ONE shared fit range for BOTH variants of "
                         "itemA/B/C, e.g. '3-13' or '3,4,5'.")
    ap.add_argument("--asymptotic_levels", default="",
                    help="Pin the range of the ASYMPTOTIC variant only "
                         "(allfit still uses every level). Overrides the "
                         "auto-detection; same syntax as --fit_levels.")
    ap.add_argument("--auto_fine_trim", type=int, default=AUTO_FINE_TRIM,
                    help="Points dropped from the FINE end of an auto-detected "
                         "asymptotic run when a roll-off interval sits below it "
                         f"(default {AUTO_FINE_TRIM}; 0 disables)")
    ap.add_argument("--auto_jump_k", type=float, default=AUTO_JUMP_K,
                    help="Collapse-jump exclusion for the auto-detected asymptotic "
                         "range: drop intervals whose local order exceeds median + "
                         "max(K x MAD, 0.5 x median) of the candidate intervals "
                         f"(default {AUTO_JUMP_K}; 0 = old rule, jump kept)")
    a = ap.parse_args(argv)

    import pandas as pd
    metrics = Path(a.metrics) if a.metrics else \
        Path(a.eval_dir) / "report_mesh" / "metrics.csv"
    df = pd.read_csv(metrics)
    df = df[np.isfinite(df["mae"]) & np.isfinite(df["mean_edge"])]
    methods = [m for m in lib.parse_methods_arg(a.methods)
               if m in set(df.method.unique())] if a.methods.strip() else []
    # Extra learned methods (aggregate_metrics.py --extra_model): appended after
    # the baselines, fixed color slots in flag order (never cycled).
    extras = lib.extra_methods_present(df, metrics)
    slots = [sl for sl in lib.EXTRA_STYLE_SLOTS
             if not ("gdist" in methods and sl[0] == METHOD_STYLE["gdist"]["color"])]
    if len(extras) > len(slots):
        raise SystemExit(
            f"{len(extras)} extra models but only {len(slots)} color slots — "
            f"split them over several reports (aggregate with fewer --extra_model).")
    for key, (color, marker) in zip(extras, slots):
        METHOD_STYLE[key] = {"color": color, "marker": marker,
                             "label": lib.METHOD_LABELS.get(key, key)}
    methods = methods + extras

    def _parse_levels(spec):
        if not spec.strip():
            return None
        out = []
        for tok in spec.replace(" ", "").split(","):
            if "-" in tok:
                lo, hi = tok.split("-")
                out.extend(range(int(lo), int(hi) + 1))
            elif tok:
                out.append(int(tok))
        return out

    fit_levels = _parse_levels(a.fit_levels)
    asym_levels = _parse_levels(a.asymptotic_levels)

    arm_dfs = {}
    for tok in [t for t in a.arms.split(",") if t.strip()]:
        label, _, p = tok.partition("=")
        p = Path(p)
        if p.is_dir():
            p = p / "report_mesh" / "metrics.csv"
        if not p.exists():
            print(f"  WARNING: arm '{label}' metrics not found at {p} — skipped")
            continue
        adf = pd.read_csv(p)
        arm_dfs[label] = adf[np.isfinite(adf["mae"]) & np.isfinite(adf["mean_edge"])]

    out_dir = metrics.parent / "graphs"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"graphs from {metrics} ({len(df)} rows) -> {out_dir}")

    item2_all_animals(df, methods, out_dir)
    item3_per_animal(df, methods, out_dir)
    item4_animal_lines(df, out_dir)
    item5_per_shape(df, methods, out_dir)

    # Convergence-rate graphs: two fit variants each (all levels / asymptotic).
    AUTO_FINE_TRIM = a.auto_fine_trim
    AUTO_JUMP_K = a.auto_jump_k
    for mode, sfx in (("allfit", "allfit"), ("asymptotic", "asymptotic")):
        lv = fit_levels
        if mode == "asymptotic" and asym_levels:
            lv = asym_levels
        itemA_convergence_slopes(df, methods, out_dir, mode, lv, sfx)
        itemB_shape_lines(df, out_dir, mode, lv, sfx)
        itemC_arms(arm_dfs, out_dir, mode, lv, sfx)
    if len(arm_dfs) < 2 and a.arms.strip():
        print("  (itemC skipped — needs >=2 arms)")
    write_rate_table(df, arm_dfs, out_dir, fit_levels, asym_levels)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

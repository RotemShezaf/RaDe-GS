"""LaTeX writers of the geodesic-paper-report skill (tables + numbers.tex).

All tables are booktabs tables wrapped in \\resizebox so they fit an ICML column
(`table`) or the full width (`table*`). Conventions (plan Q7/Q15/Q16/Q34):
  * per-level tables: mantissa with a per-COLUMN power of ten (header row), best entry of
    each column in bold, `--` for a cell without a complete result;
  * rows without any result are not printed (the caller filters), except rows flagged
    show_when_empty;
  * a starred dataset (TOSCA) carries `*` in the caption and on its pending rows.
"""
from __future__ import annotations

import math
import re

import numpy as np

import paper_data as D

mit = D.mit
PENDING = D.PENDING
DAGGER_NOTE = (r"$^\dagger$Our reimplementation of Huberman et al.\ (2026), trained on our data.")
STAR_NOTE = r"$^*$TOSCA experiments are in progress; these numbers are preliminary."


def header(provenance: str) -> str:
    return "".join(f"% {line}\n" for line in provenance.splitlines())


def _notes(ts: dict, rows: list) -> str:
    out = []
    if any("dagger" in r["label"] for r in rows):
        out.append(DAGGER_NOTE)
    if ts["ds"].get("star"):
        out.append(STAR_NOTE)
    return " ".join(out)


def _star(ts: dict) -> str:
    return "$^*$" if ts["ds"].get("star") else ""


def error_table(ts: dict, rows: list, metric: str, label: str, wide: bool = True,
                extra_caption: str = "") -> str:
    """Per-level error table (rows = methods, columns = mesh levels)."""
    sub = D.subset(ts, rows)
    ds = ts["ds"]
    name = {"mae": "Mean absolute error", "linf": r"Maximum error ($L_\infty$)"}[metric]
    levels = ts["levels"]
    if len(levels) > 10:
        half = (len(levels) + 1) // 2
        panels = [levels[:half], levels[half:]]
    else:
        panels = [levels]
    ncol = max(len(p) for p in panels)
    env = "table*" if wide else "table"
    width = r"\textwidth" if wide else r"\columnwidth"
    L = [rf"\begin{{{env}}}[t]", r"\centering",
         rf"\caption{{{name} of the computed geodesic distances on {ds['name_tex']}{_star(ts)} "
         rf"per mesh resolution (mean $\pm$ standard deviation over {ds['shapes_tex']}; reference: "
         rf"{ds['gt_tex']}). $V$: number of vertices, $\bar h$: mean edge length. Every column is "
         r"scaled by the power of ten in its header row; the best entry per column is in bold. "
         rf"{extra_caption}{_notes(ts, rows)}}}",
         rf"\label{{{label}}}", r"\begin{small}", r"\setlength{\tabcolsep}{3pt}",
         rf"\resizebox{{{width}}}{{!}}{{%", r"\begin{tabular}{l" + "c" * ncol + "}", r"\toprule"]
    for pi, pl in enumerate(panels):
        pad = [""] * (ncol - len(pl))
        L.append("Level & " + " & ".join([str(l) for l in pl] + pad) + r" \\")
        L.append("$V$ & " + " & ".join([str(ts["V"][l]) for l in pl] + pad) + r" \\")
        L.append(r"$\bar h$ & " + " & ".join([f"{ts['h'][l]:.3g}" for l in pl] + pad) + r" \\")
        exps = [mit.column_exp(sub, l, metric) for l in pl]
        L.append("scale & " + " & ".join(
            [(rf"$\times10^{{{-k}}}$" if k is not None else PENDING) for k in exps] + pad) + r" \\")
        L.append(r"\midrule")
        prev = None
        for r in rows:
            if prev is not None and r["group"] != prev:
                L.append(r"\addlinespace[2pt]")
            prev = r["group"]
            cells = []
            for l, k in zip(pl, exps):
                s = r["stats"][l]
                if f"{metric}_mean" not in s:
                    cells.append(PENDING + (_star(ts) if not r["has_data"] else ""))
                    continue
                m = mit._mant(s[f"{metric}_mean"], k)
                sd = mit._mant(s[f"{metric}_std"], k)
                if mit.best_key(sub, l, metric) == r["key"]:
                    m = rf"\textbf{{{m}}}"
                cells.append(rf"{m}{{\tiny$\pm${sd}}}")
            L.append(r["label"] + " & " + " & ".join(cells + pad) + r" \\")
        L.append(r"\midrule" if pi + 1 < len(panels) else r"\bottomrule")
    L += [r"\end{tabular}}", r"\end{small}", rf"\end{{{env}}}", ""]
    return "\n".join(L)


def order_table(ts: dict, rows: list, label: str, extra_caption: str = "") -> str:
    """Order-of-accuracy table (all / asymptotic / pre-asymptotic, MAE and L-inf)."""
    ds = ts["ds"]
    p = mit._p
    L = [r"\begin{table}[t]", r"\centering",
         rf"\caption{{Empirical order of accuracy $p$ (error $\propto \bar h^{{\,p}}$; least-squares fit "
         rf"in log--log space) on {ds['name_tex']}{_star(ts)}. \emph{{All}}: every resolution; "
         r"\emph{asympt.}: the automatically detected convergent range (the longest run of resolution "
         r"intervals whose local order is at least $0.6\times$ the median local order, detected on the "
         r"MAE curve); \emph{pre-as.}: the resolutions coarser than that range. Level ranges in "
         rf"parentheses (1 = finest). {extra_caption}{_notes(ts, rows)}}}",
         rf"\label{{{label}}}", r"\begin{small}", r"\setlength{\tabcolsep}{4pt}",
         r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{MAE} & \multicolumn{3}{c}{$L_\infty$} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Method & all & asympt. & pre-as. & all & asympt. & pre-as. \\", r"\midrule"]
    prev = None
    for r in rows:
        o = ts["orders"].get(r["key"], {})
        if prev is not None and r["group"] != prev:
            L.append(r"\addlinespace[2pt]")
        prev = r["group"]
        if "mae_all" not in o:
            L.append(r["label"] + " & " + " & ".join([PENDING + _star(ts)] * 6) + r" \\")
            continue
        ra, rp = o["range_asym"], o["range_pre"]
        cells = [p(o["mae_all"]), f"{p(o['mae_asym'])} {{\\tiny({ra})}}",
                 f"{p(o['mae_pre'])} {{\\tiny({rp})}}" if rp != PENDING else PENDING,
                 p(o["linf_all"]), p(o["linf_asym"]),
                 p(o["linf_pre"]) if rp != PENDING else PENDING]
        L.append(r["label"] + " & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{small}", r"\end{table}", ""]
    return "\n".join(L)


def sci(v) -> str:
    """1.41e-05 -> '$1.41\\times10^{-5}$' (-- when missing)."""
    if v is None or not np.isfinite(v) or v <= 0:
        return PENDING
    e = int(math.floor(math.log10(v)))
    m = v / 10 ** e
    if round(m, 2) >= 10:
        m, e = m / 10, e + 1
    return rf"${m:.2f}\times10^{{{e}}}$"


def per_animal_table(ts: dict, label: str) -> str:
    """TOSCA appendix table: MAE per animal category, rows = animal x method."""
    ds = ts["ds"]
    levels = ts["levels"]
    methods = [("ours", "Ours"), ("vtp", "Exact polyhedral"), ("fmm", "FMM"), ("heat", "Heat method")]
    L = [r"\begin{table*}[t]", r"\centering",
         rf"\caption{{Mean absolute error on {ds['name_tex']}{_star(ts)} per shape category and mesh "
         r"resolution (mean over the shapes of the category; $n$: number of shapes). A cell is given only "
         rf"when every shape of the category has the result. {STAR_NOTE if ds.get('star') else ''}}}",
         rf"\label{{{label}}}", r"\begin{small}", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{ll" + "c" * len(levels) + "}", r"\toprule",
         "Category ($n$) & Method & " + " & ".join(f"$V{{=}}{ts['V'][l]}$" for l in levels) + r" \\",
         r"\midrule"]
    for ai, (animal, rec) in enumerate(sorted(ts["animals"].items())):
        if ai:
            L.append(r"\addlinespace[2pt]")
        first = True
        for key, name in methods:
            if key not in rec:
                continue
            cells = [sci(rec[key][l][0]) if rec[key][l] else PENDING for l in levels]
            L.append((f"{animal} ({rec['n']})" if first else "") + f" & {name} & " + " & ".join(cells) + r" \\")
            first = False
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{small}", r"\end{table*}", ""]
    return "\n".join(L)


def datasize_table(dz: dict, label: str, appendix: bool = False) -> str:
    """Dataset-size scaling. Main = propagation (FM) error only (Q24); the appendix variant
    adds the local solver's validation error and the no-floor propagation of the baseline."""
    sl = dz["show_levels"]
    fams = dz["families"]
    cols_main = ["all"] + [f"$L{l}$" for l in sl]
    per = len(cols_main) + (2 if appendix else 0)
    cap_extra = (r" Val: best validation MAE of the local solver on single held-out patches; "
                 r"no fl.: propagation without the floors (Algorithm~1 of Huberman et al.)."
                 if appendix else "")
    L = [r"\begin{table*}[t]" if appendix else r"\begin{table}[t]", r"\centering",
         r"\caption{Effect of the training-set size $N$ (number of training patches; nested random "
         r"subsets of one fixed pool, identical validation set and optimizer-step budget for every $N$). "
         r"Entries are the MAE of the full fast-marching solve on the 20 held-out spheres: \emph{all} "
         r"= mean over the 16 resolutions, $L\ell$ = resolution level $\ell$ (1 = finest)."
         rf"{cap_extra} {DAGGER_NOTE}}}",
         rf"\label{{{label}}}", r"\begin{small}", r"\setlength{\tabcolsep}{4pt}",
         r"\resizebox{" + (r"\textwidth" if appendix else r"\columnwidth") + r"}{!}{%",
         r"\begin{tabular}{l" + "c" * (per * len(fams)) + "}", r"\toprule",
         " & " + " & ".join(rf"\multicolumn{{{per}}}{{c}}{{{f['label']}}}" for f in fams) + r" \\",
         "".join(rf"\cmidrule(lr){{{2 + i * per}-{1 + (i + 1) * per}}}" for i in range(len(fams))),
         "$N$ & " + " & ".join([" & ".join((["Val"] if appendix else []) + cols_main
                                           + (["no fl."] if appendix else []))] * len(fams)) + r" \\",
         r"\midrule"]
    any_row = False
    for n in dz["sizes"]:
        cells, has = [], False
        for f in fams:
            c = f["cells"][n]
            vals = ([c.get("val_mae")] if appendix else []) + [c.get("fm_macro")] \
                + [(c.get("fm") or {}).get(l) for l in sl] \
                + ([c.get("fm_nofloor_macro")] if appendix else [])
            has = has or any(v is not None for v in vals)
            cells += [sci(v) for v in vals]
        if has:
            any_row = True
            L.append(mit._n_label(n, dz["full_pool"], True) + " & " + " & ".join(cells) + r" \\")
    if not any_row:
        return ""
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{small}",
          r"\end{table*}" if appendix else r"\end{table}", ""]
    return "\n".join(L)


def hparam_tables(hp: dict) -> dict:
    hdr = ["", *[m["label"] for m in hp["models"]]]
    return {
        "tab_hparams_training": mit.tex_kv(
            hp["training"], r"Training hyper-parameters of the two learned local solvers (identical "
            r"patches, normalization and augmentation). $^\dagger$Our reimplementation; the original "
            r"paper states no optimization recipe and uses 100{,}000 examples, double precision and "
            r"unit-mean-norm patch scaling.", "tab:hparams_training", header=hdr, star=True),
        "tab_hparams_data": mit.tex_kv(hp["data"], r"Sphere training data.", "tab:hparams_data"),
        "tab_hparams_inference": mit.tex_kv(
            hp["inference"], r"Inference (fast-marching) and evaluation settings.", "tab:hparams_inference"),
    }


# ───────────────────────────── numbers.tex ─────────────────────────────

def _macro_name(*parts) -> str:
    """LaTeX control words may contain letters only: digits are spelled out."""
    digits = {"0": "Zero", "1": "One", "2": "Two", "3": "Three", "4": "Four", "5": "Five",
              "6": "Six", "7": "Seven", "8": "Eight", "9": "Nine"}
    name = "".join(p[:1].upper() + p[1:] for p in parts if p)
    name = "".join(digits.get(ch, ch) for ch in name)
    return re.sub(r"[^A-Za-z]", "", name)


def numbers(all_ts: dict, dz: dict | None) -> tuple[str, dict]:
    """\\newcommand macros for headline numbers (Q28). Returns (tex, {macro: value})."""
    vals: dict[str, str] = {}
    for dsid, ts in all_ts.items():
        if ts is None:
            continue
        pre = {"sphere": "Sphere", "tosca": "Tosca", "sphere_doubling": "SphereDbl"}.get(dsid, dsid)
        by = {r["key"]: r for r in ts["rows"]}
        pick = {"Ours": next((k for k in D.resolve_main_rows(ts) if by.get(k, {}).get("family") == "ours"), None),
                "Huberman": ts["ds"].get("main_huberman"), "Polyhedral": "vtp", "FMM": "fmm", "Heat": "heat"}
        finest = ts["levels"][0]
        for name, key in pick.items():
            r = by.get(key)
            if not r or not r["has_data"]:
                continue
            s = r["stats"][finest]
            if "mae_mean" in s:
                vals[_macro_name(pre, name, "FinestMAE")] = sci(s["mae_mean"])
                vals[_macro_name(pre, name, "FinestLinf")] = sci(s["linf_mean"])
            o = ts["orders"].get(key, {})
            if "mae_asym" in o and o["mae_asym"] is not None:
                vals[_macro_name(pre, name, "Order")] = f"{o['mae_asym']:.2f}"
                vals[_macro_name(pre, name, "OrderAll")] = f"{o['mae_all']:.2f}"
        ro, rh = by.get(pick["Ours"]), by.get(pick["Huberman"])
        if ro and rh and "mae_mean" in ro["stats"][finest] and "mae_mean" in rh["stats"][finest]:
            ratio = rh["stats"][finest]["mae_mean"] / ro["stats"][finest]["mae_mean"]
            vals[_macro_name(pre, "HubermanOverOursFinest")] = f"{ratio:.1f}"
        vals[_macro_name(pre, "NumShapes")] = str(ts["expected"])
        vals[_macro_name(pre, "NumLevels")] = str(len(ts["levels"]))
    lines = [rf"\providecommand{{\{k}}}{{}}\renewcommand{{\{k}}}{{{v}}}" for k, v in sorted(vals.items())]
    return "\n".join(lines) + "\n", vals

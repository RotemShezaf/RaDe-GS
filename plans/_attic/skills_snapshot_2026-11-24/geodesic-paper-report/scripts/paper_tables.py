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


def _partial_note(ts: dict, rows: list) -> str:
    """Caption sentence for rows that have results on part of the ladder only."""
    part = [r for r in rows if r["has_data"] and any("mae_mean" not in r["stats"][l] for l in ts["levels"])]
    return (r"A \texttt{--} marks a resolution that is not fully evaluated yet. " if part else "")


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
         rf"{extra_caption}{_partial_note(ts, rows)}{_notes(ts, rows)}}}",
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


RANGE_RULE = (r"the automatically detected convergent range (the longest run of resolution intervals "
              r"whose local order is at least $0.6\times$ the median local order and is not an outlier above "
              r"it, which excludes the one-level error jump of a learned solver outside the resolutions it "
              r"was trained on; detected on the MAE curve)")


def _order_cells(ts: dict, r: dict) -> list:
    """The six cells of one order-table row (`--` when the row has no fit yet)."""
    o = ts["orders"].get(r["key"], {})
    if "mae_all" not in o:
        return [PENDING + _star(ts)] * 6
    p = lambda key: mit._pm(o, key)                  # value ± standard error of the slope
    ra, rp = o["range_asym"], o["range_pre"]
    full = f"{ts['levels'][0]}--{ts['levels'][-1]}"
    # a row evaluated on part of the ladder says which levels its "all" fit covers
    all_rng = f" {{\\tiny({o['range_all']})}}" if o["range_all"] != full else ""
    return [p("mae_all") + all_rng, f"{p('mae_asym')} {{\\tiny({ra})}}",
            f"{p('mae_pre')} {{\\tiny({rp})}}" if rp != PENDING else PENDING,
            p("linf_all"), p("linf_asym"),
            p("linf_pre") if rp != PENDING else PENDING]


def order_table(ts: dict, rows: list, label: str, extra_caption: str = "", extra: list | None = None) -> str:
    """Order-of-accuracy table (all levels / asymptotic / pre-asymptotic, MAE and L-inf).

    `extra`: [{"heading": tex, "ts": other_ts, "rows": [...]}] — rows of ANOTHER dataset,
    appended under an italic heading (their level numbers refer to that dataset's ladder)."""
    ds = ts["ds"]
    extra = [e for e in (extra or []) if e["rows"]]
    every = rows + [r for e in extra for r in e["rows"]]
    partial = any(ts_["orders"].get(r["key"], {}).get("range_all") not in
                  (None, f"{ts_['levels'][0]}--{ts_['levels'][-1]}")
                  for ts_, rr in [(ts, rows)] + [(e["ts"], e["rows"]) for e in extra] for r in rr)
    L = [r"\begin{table}[t]", r"\centering",
         rf"\caption{{Empirical order of accuracy $p$ (error $\propto \bar h^{{\,p}}$; least-squares fit "
         rf"in log--log space) on {ds['name_tex']}{_star(ts)}. \emph{{All levels}}: every evaluated "
         rf"resolution; \emph{{asymptotic}}: {RANGE_RULE}; \emph{{pre-asympt.}}: the resolutions coarser "
         r"than that range (beyond the excluded jump, if there is one). Level ranges in parentheses "
         r"(1 = finest). $\pm$: standard error of the fitted slope; it is large when a single power "
         r"law describes the curve poorly. "
         + (r"A range after an \emph{all levels} value marks a row that is evaluated on part of the "
            r"ladder so far. " if partial else "")
         + (r"Rows under an italic heading are measured on a different set of spheres, and their level "
            r"numbers refer to that ladder. " if extra else "")
         + rf"{extra_caption}{_notes(ts, every)}}}",
         rf"\label{{{label}}}", r"\begin{small}", r"\setlength{\tabcolsep}{4pt}",
         r"\resizebox{\columnwidth}{!}{%", r"\begin{tabular}{lcccccc}", r"\toprule",
         r" & \multicolumn{3}{c}{MAE} & \multicolumn{3}{c}{$L_\infty$} \\",
         r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
         r"Method & all levels & asymptotic & pre-asympt. & all levels & asymptotic & pre-asympt. \\",
         r"\midrule"]
    prev = None
    for r in rows:
        if prev is not None and r["group"] != prev:
            L.append(r"\addlinespace[2pt]")
        prev = r["group"]
        L.append(r["label"] + " & " + " & ".join(_order_cells(ts, r)) + r" \\")
    for e in extra:
        L += [r"\midrule", rf"\multicolumn{{7}}{{l}}{{\emph{{{e['heading']}}}}} \\"]
        for r in e["rows"]:
            L.append(r["label"] + " & " + " & ".join(_order_cells(e["ts"], r)) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}}", r"\end{small}", r"\end{table}", ""]
    return "\n".join(L)


def precision_table(ts: dict, rows: list, label: str, ratio_label: str = "") -> str:
    """Two (or more) runs that differ in ONE setting, side by side: MAE and L-inf per level
    in one table, plus the ratio second / first when exactly two rows are given. Cells of a
    level that is not evaluated yet stay `--` (the table fills in by itself)."""
    ds = ts["ds"]
    levels = ts["levels"]
    half = (len(levels) + 1) // 2 if len(levels) > 10 else len(levels)
    panels = [levels[:half]] + ([levels[half:]] if half < len(levels) else [])
    ncol = max(len(p) for p in panels)
    sub = D.subset(ts, rows)
    L = [r"\begin{table*}[t]", r"\centering",
         rf"\caption{{Effect of the floating-point precision of the pipeline on {ds['name_tex']}{_star(ts)}: "
         r"error of the computed geodesic distances per mesh resolution for two otherwise identical "
         r"trainings (same examples, same hyper-parameters). \emph{float64 pipeline}: data, normalization, "
         r"loss and propagation bookkeeping in double precision, network in single precision; "
         r"\emph{float32 pipeline}: everything in single precision. Mean $\pm$ standard deviation over "
         rf"{ds['shapes_tex']}; reference: {ds['gt_tex']}. Every column is scaled by the power of ten in "
         rf"its \emph{{scale}} row. {_partial_note(ts, rows)}{_notes(ts, rows)}}}",
         rf"\label{{{label}}}", r"\begin{small}", r"\setlength{\tabcolsep}{3pt}",
         r"\resizebox{\textwidth}{!}{%", r"\begin{tabular}{l" + "c" * ncol + "}", r"\toprule"]
    for pi, pl in enumerate(panels):
        pad = [""] * (ncol - len(pl))
        L.append("Level & " + " & ".join([str(l) for l in pl] + pad) + r" \\")
        L.append("$V$ & " + " & ".join([str(ts["V"][l]) for l in pl] + pad) + r" \\")
        L.append(r"$\bar h$ & " + " & ".join([f"{ts['h'][l]:.3g}" for l in pl] + pad) + r" \\")
        for mi, (metric, name) in enumerate((("mae", "Mean absolute error"),
                                             ("linf", r"Maximum error ($L_\infty$)"))):
            L.append(r"\midrule" if mi == 0 else r"\addlinespace[3pt]")
            L.append(rf"\multicolumn{{{ncol + 1}}}{{l}}{{\emph{{{name}}}}} \\")
            exps = [mit.column_exp(sub, l, metric) for l in pl]
            L.append("scale & " + " & ".join(
                [(rf"$\times10^{{{-k}}}$" if k is not None else PENDING) for k in exps] + pad) + r" \\")
            for r in rows:
                cells = []
                for l, k in zip(pl, exps):
                    s = r["stats"][l]
                    if f"{metric}_mean" not in s:
                        cells.append(PENDING)
                        continue
                    cells.append(rf"{mit._mant(s[f'{metric}_mean'], k)}"
                                 rf"{{\tiny$\pm${mit._mant(s[f'{metric}_std'], k)}}}")
                L.append(r["label"] + " & " + " & ".join(cells + pad) + r" \\")
            if len(rows) == 2:
                cells = []
                for l in pl:
                    a, b = (r["stats"][l].get(f"{metric}_mean") for r in rows)
                    cells.append(f"{b / a:.2f}" if a and b else PENDING)
                L.append((ratio_label or "ratio (second / first)") + " & " + " & ".join(cells + pad) + r" \\")
        L.append(r"\midrule" if pi + 1 < len(panels) else r"\bottomrule")
    L += [r"\end{tabular}}", r"\end{small}", r"\end{table*}", ""]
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


# ───────────────────────────── model-parameter tables ─────────────────────────────

def _count(n) -> str:
    return f"{n:,}".replace(",", "{,}")


def _short(n) -> str:
    """6398976 -> '6.40M', 100000 -> '100k'."""
    if n is None:
        return PENDING
    return f"{n / 1e6:.2f}M" if n >= 1e6 else (f"{n / 1e3:g}k" if n >= 1e3 else str(n))


def _arch_tex(r: dict) -> str:
    a = r["arch"]
    if r["family"] == "deep_solver":
        widths = "-".join(str(w) for w in [a["in_dim"]] + a["stage_widths"] + [a["latent"]])
        return f"point-MLP {widths}, head " + "-".join(str(w) for w in a["head_dims"])
    return f"transformer, {a['layers']} layers, width {a['width']}, {a['heads']} heads, FF {a['ff_width']}"


def _pe_tex(r: dict) -> str:
    a = r["arch"]
    if r["family"] == "deep_solver" or a.get("pe") in (None, "none"):
        return "none"
    if a["pe"] == "geodesic_center":
        return "geodesic, " + ("learned scale" if a.get("pe_learnable_scale") else "fixed scale")
    return str(a["pe"]).replace("_", r"\_")


def _es_tex(r: dict) -> str:
    if not r["early_stopping"]:
        return "off"
    return f"patience {r['patience']}" + (f", stopped at {r['stopped_epoch']}" if r.get("stopped_epoch") else "")


def _table_open(caption: str, label: str, spec: str) -> list:
    return [r"\begin{table*}[t]", r"\centering", rf"\caption{{{caption}}}", rf"\label{{{label}}}",
            r"\begin{small}", r"\setlength{\tabcolsep}{3pt}", r"\resizebox{\textwidth}{!}{%",
            rf"\begin{{tabular}}{{{spec}}}", r"\toprule"]


def model_tables(rows: list, label: str = "tab:models", note: str = "") -> dict:
    """Two tables, one row per trained configuration: (a) architecture + input,
    (b) training recipe + outcome. Every entry is measured on the checkpoint
    (collect_models.py); a row whose checkpoint could not be read prints `--`."""
    ok = [r for r in rows if "error" not in r]
    if not ok:
        return {}
    dag = DAGGER_NOTE + " " if any("dagger" in r["group"] or "dagger" in r["label"] for r in ok) else ""
    star = STAR_NOTE + " " if any("TOSCA" in r["group"] for r in ok) else ""
    A = _table_open(
        "Architecture and input of every trained model. \\emph{Network}: transformer encoder (FF = "
        "feed-forward width; readout = class token concatenated with a max pool over the neighbours) or "
        "residual point-MLP with max pooling and a regression head (layer widths). \\emph{Parameters}: "
        "trainable parameters, counted on the network rebuilt from each checkpoint (they equal the number "
        "of values stored in the checkpoint minus the non-trainable table of the \\emph{Fixed table} column). "
        "\\emph{Neighbours}: largest neighbourhood the network receives (in parentheses: largest "
        "neighbourhood stored in the dataset). \\emph{Positional encoding}: `geodesic' = a 64-dimensional "
        "sinusoid of the geodesic distance from the patch centre, multiplied by a learned or fixed scale and "
        "mapped linearly to the model width. \\emph{Precision}: of the data, normalization and loss / of "
        "the network. " + note + dag + star,
        f"{label}_arch", "llrcclrl")
    A += [r"Model & Network & Parameters & Ring & Neighbours & Positional encoding & Fixed table & Precision \\",
          r"\midrule"]
    def common(key, fmt):
        vals = {r.get(key) for r in ok}
        return fmt.format(next(iter(vals))) if len(vals) == 1 and None not in vals else None
    shared = ", ".join(x for x in ("AdamW", "cosine learning-rate schedule",
                                   common("loss", "{} loss"), common("grad_clip", "gradient clipping {:g}"),
                                   common("seed", "seed {}")) if x)
    B = _table_open(
        f"Training recipe and outcome of every trained model (all: {shared}). "
        "\\emph{Examples}: training examples per "
        "epoch. \\emph{Epochs}: run / maximum (epoch of the best validation error). \\emph{Val.\\ MAE}: best "
        "validation error of the local solver, in normalized patch units. \\emph{Learning rate}: peak "
        "value and number of linear warm-up epochs; the cosine schedule ends at $5\\times10^{-7}$ "
        "(transformers on spheres) or $10^{-6}$ (all others). \\emph{Finest MAE}: "
        "fast-marching error on the finest evaluated resolution of the held-out shapes. Training hours are "
        "wall-clock on shared GPUs and are not comparable between rows. " + note + dag + star,
        f"{label}_train", "lllrrlllrrr")
    B += [r"Model & Data & Allocation & Examples & Batch & Learning rate & Epochs & Early stopping & "
          r"Val.\ MAE & Finest MAE & Hours \\", r"\midrule"]
    prev = None
    for r in ok:
        if r["group"] != prev:
            if prev is not None:
                A.append(r"\addlinespace[2pt]")
                B.append(r"\addlinespace[2pt]")
            A.append(rf"\multicolumn{{8}}{{l}}{{\emph{{{r['group']}}}}} \\")
            B.append(rf"\multicolumn{{11}}{{l}}{{\emph{{{r['group']}}}}} \\")
            prev = r["group"]
        name = r"\quad " + r["label"]
        cap = f"{r['model_cap']}" + (f" ({r['saved_cap']})" if r.get("saved_cap") else "")
        prec = f"{r['data_dtype']} / {'+'.join(r['weights_dtype'])}"
        A.append(" & ".join([name, _arch_tex(r), _count(r["n_params"]), str(r["ring"]), cap, _pe_tex(r),
                             _count(r["n_buffers"]) if r["n_buffers"] else PENDING, prec]) + r" \\")
        lr = f"{r['lr']:g}" + (f", warm-up {r['warmup_epochs']}" if r["warmup_epochs"] else "")
        alloc = D.ALLOC_TEX.get(r.get("allocation_power"), "per shape")
        if r.get("is_family"):
            sizes = [s_ for s_ in r["sizes"] if s_]
            ex = f"{_short(min(sizes))}--{_short(r['train_examples_per_epoch'])} ({r['n_trials']} nested sets)"
            lo_, hi_ = min(r["epochs_runs"]), max(r["epochs_runs"])
            ep = (f"{lo_}" if lo_ == hi_ else f"{lo_}--{hi_}") + f" / {r['epochs_max']}"
            val = f"{sci(r['val_range'][0])} -- {sci(r['val_range'][1])}"
            fin = (f"{sci(r['finest_range'][0])} -- {sci(r['finest_range'][1])}" if r.get("finest_range") else PENDING)
            hours = PENDING
        else:
            ex = _short(r["train_examples_per_epoch"])
            ep = f"{r['epochs_run']} / {r['epochs_max']} ({(r['best_epoch'] or 0) + 1})"
            val = sci(r["best_val_mae"])
            f_ = r.get("finest")
            fin = PENDING if not f_ else sci(f_[1]) + (rf" {{\tiny(level {f_[0]})}}" if f_[0] != f_[2] else "")
            hours = f"{r['train_hours']:.0f}" if r.get("train_hours") else PENDING
        B.append(" & ".join([name, r["data_tex"], alloc, ex, str(r["batch_size"]), lr, ep, _es_tex(r), val, fin,
                             hours]) + r" \\")
    for T_ in (A, B):
        T_ += [r"\bottomrule", r"\end{tabular}}", r"\end{small}", r"\end{table*}", ""]
    return {"tab_models_arch": "\n".join(A), "tab_models_train": "\n".join(B)}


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
                if o.get("mae_all_se") is not None:
                    vals[_macro_name(pre, name, "OrderAllErr")] = f"{o['mae_all_se']:.2f}"
                if o.get("mae_asym_se") is not None:
                    vals[_macro_name(pre, name, "OrderErr")] = f"{o['mae_asym_se']:.2f}"
        ro, rh = by.get(pick["Ours"]), by.get(pick["Huberman"])
        if ro and rh and "mae_mean" in ro["stats"][finest] and "mae_mean" in rh["stats"][finest]:
            ratio = rh["stats"][finest]["mae_mean"] / ro["stats"][finest]["mae_mean"]
            vals[_macro_name(pre, "HubermanOverOursFinest")] = f"{ratio:.1f}"
        vals[_macro_name(pre, "NumShapes")] = str(ts["expected"])
        vals[_macro_name(pre, "NumLevels")] = str(len(ts["levels"]))
    lines = [rf"\providecommand{{\{k}}}{{}}\renewcommand{{\{k}}}{{{v}}}" for k, v in sorted(vals.items())]
    return "\n".join(lines) + "\n", vals

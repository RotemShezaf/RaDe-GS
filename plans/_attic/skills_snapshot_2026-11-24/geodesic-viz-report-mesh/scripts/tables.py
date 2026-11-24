"""Summary tables (report items 10-12) from report_mesh/metrics.csv.

Aggregation per (animal, level, method), across the animal's shapes:
  MAE  -> mean ± std of per-shape MAE            (item 10)
  L∞   -> mean ± std of per-shape max-|err|      (item 11, "mean of maxes")
plus an ALL row (macro across every shape). Item 12 = one combined table,
rows = animals, columns = methods, each cell split by level:
"L<k>: MAE±std / L∞".

Outputs: report_mesh/tables/{mae_by_animal_level.csv, linf_by_animal_level.csv,
summary_by_animal_level.csv, tables.docx}. The docx builders are also imported
by compile_report.py to embed the same tables in the final report.

Usage:
    python tables.py --eval_dir <eval_output_dir> [--methods vtp,fmm,heat]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_report_lib as lib


def aggregate(df):
    """Per (animal, level, method) mean/std of per-shape MAE and L∞ (+ ALL)."""
    import pandas as pd

    def _agg(sub):
        return pd.Series({
            "mae_mean": sub["mae"].mean(), "mae_std": sub["mae"].std(ddof=0),
            "linf_mean": sub["linf"].mean(), "linf_std": sub["linf"].std(ddof=0),
            "n_shapes": sub["shape"].nunique(),
        })

    per_animal = (df.groupby(["animal", "level", "method"])[df.columns]
                    .apply(_agg).reset_index())
    overall = (df.groupby(["level", "method"])[df.columns]
                 .apply(_agg).reset_index())
    overall.insert(0, "animal", "ALL")
    import pandas as pd
    return pd.concat([per_animal, overall], ignore_index=True)


def _fmt(mean, std):
    if not np.isfinite(mean):
        return "—"
    return f"{mean:.3g}±{std:.2g}" if np.isfinite(std) else f"{mean:.3g}"


def cell_lines(agg, animal, method, metric):
    """One 'L<k>: value' line per level for a (animal, method) cell."""
    sub = agg[(agg.animal == animal) & (agg.method == method)].sort_values("level")
    lines = []
    for _, r in sub.iterrows():
        if metric == "combined":
            val = (f"{_fmt(r.mae_mean, r.mae_std)} / {r.linf_mean:.3g}")
        else:
            val = _fmt(r[f"{metric}_mean"], r[f"{metric}_std"])
        lines.append(f"L{int(r.level)}: {val}")
    return lines


def add_split_table(doc, agg, methods, metric, header_note=""):
    """docx table: rows = animals (+ALL), cols = methods, cell split by level."""
    from docx.shared import Pt
    animals = sorted(a for a in agg.animal.unique() if a != "ALL") + ["ALL"]
    cols = ["ours"] + [m for m in methods if m in set(agg.method.unique())]
    table = doc.add_table(rows=1 + len(animals), cols=1 + len(cols))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    hdr[0].text = "animal"
    for j, m in enumerate(cols):
        hdr[j + 1].text = lib.METHOD_LABELS.get(m, m) + (f" {header_note}" if header_note else "")
    for i, animal in enumerate(animals):
        row = table.rows[i + 1].cells
        row[0].text = animal
        for j, m in enumerate(cols):
            cell = row[j + 1]
            cell.text = ""
            lines = cell_lines(agg, animal, m, metric) or ["—"]
            for k, line in enumerate(lines):
                p = cell.paragraphs[0] if k == 0 else cell.add_paragraph()
                run = p.add_run(line)
                run.font.size = Pt(7.5)
    for row in (table.rows[0],):
        for c in row.cells:
            for p in c.paragraphs:
                for r in p.runs or [p.add_run("")]:
                    r.font.bold = True
    return table


def write_csvs(agg, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    cols_mae = ["animal", "level", "method", "mae_mean", "mae_std", "n_shapes"]
    cols_linf = ["animal", "level", "method", "linf_mean", "linf_std", "n_shapes"]
    agg[cols_mae].to_csv(out_dir / "mae_by_animal_level.csv", index=False)
    agg[cols_linf].to_csv(out_dir / "linf_by_animal_level.csv", index=False)
    agg.to_csv(out_dir / "summary_by_animal_level.csv", index=False)
    print(f"  wrote 3 CSVs -> {out_dir}")


def build_tables_docx(agg, methods, path):
    import docx
    from docx.shared import Pt
    doc = docx.Document()
    doc.add_heading("Geodesic mesh report — summary tables", level=1)

    def cap(text):
        p = doc.add_paragraph()
        run = p.add_run(text)
        run.font.size = Pt(8.5)
        run.italic = True

    cap("Table 1: MAE (geodesic units) per method, per animal, split by level. "
        "Cell lines: L<level>: mean±std of per-shape MAE across the animal's shapes.")
    add_split_table(doc, agg, methods, "mae")
    doc.add_paragraph()
    cap("Table 2: L∞ (max |error|) per method, per animal, split by level. "
        "Cell lines: L<level>: mean±std of per-shape max-|err| across shapes.")
    add_split_table(doc, agg, methods, "linf")
    doc.add_paragraph()
    cap("Table 3: combined — each cell line is 'L<level>: MAE±std / L∞(mean)'.")
    add_split_table(doc, agg, methods, "combined")
    doc.save(path)
    print(f"  wrote {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--metrics", default=None)
    ap.add_argument("--methods", default="vtp,fmm,heat")
    a = ap.parse_args(argv)

    import pandas as pd
    metrics = Path(a.metrics) if a.metrics else \
        Path(a.eval_dir) / "report_mesh" / "metrics.csv"
    df = pd.read_csv(metrics)
    methods = lib.parse_methods_arg(a.methods) if a.methods.strip() else []
    methods = methods + lib.extra_methods_present(df, metrics)   # --extra_model rows
    agg = aggregate(df)
    out_dir = metrics.parent / "tables"
    write_csvs(agg, out_dir)
    build_tables_docx(agg, methods, out_dir / "tables.docx")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

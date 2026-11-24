"""Assemble the final Word document (report item 13).

Contents (all plots at --doc_level, default level 3 ≈ 54k vertices):
  1. Title page: title, date, eval dir, dataset, methods, coverage summary
  2. Figure 1: item-2 convergence graph WITH baselines (all animals)
  3. Figure 2: item-4 per-animal lines graph (Ours only)
  4. Figure 3: item-8 value grid   |  Figure 4: item-9 signed grid
  5. Figures: item-6 value heatmaps (with zoom) for --doc_shapes (cat2, horse8)
  6. Tables 1-3: MAE / L∞ / combined, split by level (items 10-12)

Every figure/table gets an article-style caption ("Figure N: …" / "Table N: …").
Missing artifacts are skipped with a printed warning — the document always builds.

Usage:
    python compile_report.py --eval_dir <eval_output_dir> \
        [--methods vtp,fmm,heat] [--doc_level 3] [--doc_shapes cat2,horse8]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_report_lib as lib
import tables as tables_mod


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--mesh_root", default=str(lib.DEFAULT_MESH_ROOT))
    ap.add_argument("--methods", default="vtp,fmm,heat")
    ap.add_argument("--metrics", default=None,
                    help="Metrics CSV for the tables (default: "
                         "<eval_dir>/report_mesh/metrics.csv); pass a filtered "
                         "CSV to restrict the document to a subset of shapes")
    ap.add_argument("--doc_level", type=int, default=3)
    ap.add_argument("--doc_shapes", default="cat2,horse8")
    ap.add_argument("--title", default="Geodesic Prediction on TOSCA Mesh "
                                       "Multilevel — Evaluation Report")
    ap.add_argument("--out", default=None,
                    help="Default: <eval_dir>/report_mesh/geodesic_mesh_report.docx")
    a = ap.parse_args(argv)

    import pandas as pd
    import docx
    from docx.shared import Inches, Pt

    rm = Path(a.eval_dir) / "report_mesh"
    out = Path(a.out) if a.out else rm / "geodesic_mesh_report.docx"
    methods = lib.parse_methods_arg(a.methods) if a.methods.strip() else []
    _metrics_csv = Path(a.metrics) if a.metrics else rm / "metrics.csv"
    if _metrics_csv.exists():                       # --extra_model learned methods
        methods = methods + lib.extra_methods_present(pd.read_csv(_metrics_csv), _metrics_csv)
    doc_shapes = [s.strip() for s in a.doc_shapes.split(",") if s.strip()]

    doc = docx.Document()
    fig_n, tab_n = [0], [0]

    def caption(kind, counter, text):
        counter[0] += 1
        p = doc.add_paragraph()
        run = p.add_run(f"{kind} {counter[0]}: {text}")
        run.font.size = Pt(8.5)
        run.italic = True
        return counter[0]

    def add_figure(png, text, width=6.3):
        png = Path(png)
        if not png.exists():
            print(f"  WARNING: missing figure {png} — skipped")
            return
        doc.add_picture(str(png), width=Inches(width))
        caption("Figure", fig_n, text)

    # ── Title page ──
    doc.add_heading(a.title, level=0)
    doc.add_paragraph(f"Generated: {time.strftime('%Y-%m-%d %H:%M')}")
    doc.add_paragraph(f"Eval results: {a.eval_dir}")
    doc.add_paragraph(f"Dataset: {a.mesh_root}")
    doc.add_paragraph(
        f"Methods: Ours vs {', '.join(lib.METHOD_LABELS[m] for m in methods)}. "
        f"Document plots at level {a.doc_level} (~54k vertices for the clrf "
        f"dataset). Metrics on the eval CSV point set; baseline fields = min "
        f"over the same eval sources, computed per level on that level's mesh; "
        f"GT computed on level 0 and transferred by index subsetting.")
    missing = rm / "missing_report.txt"
    if missing.exists():
        lines = [ln for ln in missing.read_text().splitlines() if ln.strip()]
        if lines:
            doc.add_paragraph(f"Coverage warnings: {len(lines)} "
                              f"(see missing_report.txt). Missing combos are "
                              f"excluded from all statistics.")
    doc.add_page_break()

    # ── Graphs ──
    doc.add_heading("Convergence graphs", level=1)
    add_figure(rm / "graphs" / "item2_all_animals_with_baselines.png",
               "Log–log convergence of mean MAE vs mean edge length across all "
               "animals (macro: per-shape MAE averaged over shapes; error bars "
               "= ±1 std across shapes; one point per level). Ours vs baseline "
               "solvers computed per level mesh.")
    add_figure(rm / "graphs" / "item4_animals_lines_mine.png",
               "Per-animal convergence of Ours (mean MAE per level, log–log); "
               "black dashed line = overall mean across all shapes.")

    # ── Grids ──
    doc.add_heading("Method comparison grids", level=1)
    add_figure(rm / f"grid_value_level{a.doc_level}.png",
               f"Geodesic-distance heatmaps at level {a.doc_level}: rows = GT, "
               f"Ours and baseline solvers; columns = cat0, centaur1, horse0, "
               f"david0, dog0. Thin dark curves are isolines of equal geodesic "
               f"distance; color scale shared per column (viridis).")
    add_figure(rm / f"grid_signed_level{a.doc_level}.png",
               f"Signed error (prediction − GT) at level {a.doc_level}, same "
               f"layout without the GT row; diverging coolwarm scale symmetric "
               f"at ±max per column, no isolines.")

    # ── Per-shape heatmaps ──
    doc.add_heading("Challenging-shape heatmaps", level=1)
    for shape in doc_shapes:
        levels = lib.discover_dataset_levels(a.mesh_root, shape)
        lvl_name = next((n for n in levels
                         if lib.parse_level(n)[0] == a.doc_level), None)
        if lvl_name is None:
            print(f"  WARNING: {shape} has no level {a.doc_level}")
            continue
        add_figure(rm / "heatmaps" / shape / lvl_name / "value.png",
                   f"{shape} at level {a.doc_level}: geodesic distance for GT, "
                   f"Ours and baselines (shared viridis scale, 20 thin "
                   f"isolines). Bottom row zooms on the automatically selected "
                   f"worst-Ours-error region.")

    # ── Tables ──
    doc.add_page_break()
    doc.add_heading("Summary tables", level=1)
    df = pd.read_csv(Path(a.metrics) if a.metrics else rm / "metrics.csv")
    agg = tables_mod.aggregate(df)

    caption("Table", tab_n,
            "MAE (geodesic units) per method per animal, cells split by level: "
            "'L<level>: mean±std' of per-shape MAE across the animal's shapes; "
            "ALL row = macro average over every shape.")
    tables_mod.add_split_table(doc, agg, methods, "mae")
    doc.add_paragraph()
    caption("Table", tab_n,
            "L∞ per method per animal, cells split by level: 'L<level>: "
            "mean±std' of per-shape max-|error| across the animal's shapes "
            "(mean-of-maxes aggregation).")
    tables_mod.add_split_table(doc, agg, methods, "linf")
    doc.add_paragraph()
    caption("Table", tab_n,
            "Combined summary — each cell line is 'L<level>: MAE±std / "
            "L∞(mean)'.")
    tables_mod.add_split_table(doc, agg, methods, "combined")

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"report -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

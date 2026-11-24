"""Aggregate per-(shape, level, method) error metrics into report_mesh/metrics.csv.

For every (shape, level) with an eval CSV: resolves the eval's source rows,
computes my-method metrics straight from the CSV, and — for each requested
baseline whose per-source cache covers those rows — the baseline's error
against the same gt_dist on exactly the same point set (apples-to-apples).

Missing eval combos, unresolvable sources, and uncovered baselines are never
fatal: they are skipped and listed in report_mesh/missing_report.txt.

Usage:
    python aggregate_metrics.py --eval_dir <eval_output_dir> \
        [--mesh_root ...] [--methods vtp,fmm,heat] [--num_sources 4] \
        [--seed 42] [--out .../metrics.csv] [--force] \
        [--extra_model "LABEL=<other_eval_dir>[@_nofloor]" ...]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mesh_report_lib as lib


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eval_dir", required=True)
    ap.add_argument("--mesh_root", default=str(lib.DEFAULT_MESH_ROOT))
    ap.add_argument("--methods", default="vtp,fmm,heat",
                    help="Baselines to include (comma-separated; may be empty)")
    ap.add_argument("--num_sources", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None,
                    help="Default: <eval_dir>/report_mesh/metrics.csv")
    ap.add_argument("--force", action="store_true", help="Rebuild even if up to date")
    ap.add_argument("--extra_model", action="append", default=[],
                    metavar="LABEL=EVAL_DIR[@SUFFIX]",
                    help="Extra LEARNED method evaluated on the same (shape, level, "
                         "sources) grid, e.g. 'Huberman et al.=<eval_dir>' or "
                         "'Huberman (no floor)=<eval_dir>@_nofloor'. Repeatable; "
                         "absent => metrics.csv unchanged.")
    a = ap.parse_args(argv)

    import pandas as pd

    methods = lib.parse_methods_arg(a.methods) if a.methods.strip() else []
    out_csv = Path(a.out) if a.out else Path(a.eval_dir) / "report_mesh" / "metrics.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    missing_txt = out_csv.parent / "missing_report.txt"

    eval_tree = lib.discover_eval(a.eval_dir)
    if not eval_tree:
        print(f"ERROR: no eval CSVs found under {a.eval_dir}")
        return 1

    extras = lib.parse_extra_models(a.extra_model)
    for ex in extras:
        ex["tree"] = lib.discover_eval(ex["eval_dir"], ex["suffix"])
        if not ex["tree"]:
            print(f"WARNING: extra model '{ex['label']}': no eval CSVs under "
                  f"{ex['eval_dir']} (suffix '{ex['suffix']}') — all cells missing")

    rows_out, missing = [], []
    all_level_names = sorted({ln for lv in eval_tree.values() for ln in lv},
                             key=lambda n: lib.parse_level(n)[0])

    # Eval-coverage gaps (shape has some levels but not others)
    for shape, levels in eval_tree.items():
        for ln in all_level_names:
            if ln not in levels:
                missing.append(f"eval missing: {shape}/{ln}")

    for shape, levels in eval_tree.items():
        for level_name, csv_path in levels.items():
            lvl_dir = Path(a.mesh_root) / shape / level_name
            if not lvl_dir.is_dir():
                missing.append(f"dataset missing: {shape}/{level_name}")
                continue
            try:
                df = lib.load_eval_csv(csv_path)
                rows, how = lib.resolve_source_rows(
                    lvl_dir, df, a.num_sources, a.seed)
            except (lib.SourceResolveError, ValueError) as e:
                missing.append(f"sources unresolved: {shape}/{level_name}: {e}")
                continue

            n_level, v_count = lib.parse_level(level_name)
            base = {
                "shape": shape, "animal": lib.animal_of(shape),
                "level": n_level, "level_name": level_name,
                "n_vertices": v_count,
                "mean_edge": lib.mean_edge_length(lvl_dir),
                "source_rows": ";".join(str(int(r)) for r in rows),
                "resolve_how": how,
            }

            m = lib.metric_summary(df["abs_err"].to_numpy())
            rows_out.append({**base, "method": "ours", **m})

            pts = df["point_idx"].to_numpy()
            gt = df["gt_dist"].to_numpy(dtype=np.float64)
            for ex in extras:
                ex_csv = ex["tree"].get(shape, {}).get(level_name)
                if ex_csv is None:
                    missing.append(f"extra missing: {shape}/{level_name}/{ex['key']}")
                    continue
                try:
                    edf = lib.load_eval_csv(ex_csv)
                except ValueError as e:
                    missing.append(f"extra unreadable: {shape}/{level_name}/{ex['key']}: {e}")
                    continue
                # apples-to-apples: same point set and the same GT (= same sources)
                if (len(edf) != len(df)
                        or not np.array_equal(edf["point_idx"].to_numpy(), pts)
                        or not np.allclose(edf["gt_dist"].to_numpy(dtype=np.float64),
                                           gt, rtol=1e-5, atol=1e-6)):
                    missing.append(f"extra mismatch (points/GT differ from the primary "
                                   f"eval): {shape}/{level_name}/{ex['key']}")
                    continue
                m = lib.metric_summary(edf["abs_err"].to_numpy())
                if m["n_nonfinite"]:
                    missing.append(f"nonfinite: {shape}/{level_name}/{ex['key']}: "
                                   f"{m['n_nonfinite']} points excluded")
                rows_out.append({**base, "method": ex["key"], **m})
            for method in methods:
                bl = lib.load_baseline(lvl_dir, method)
                field = lib.baseline_min_field(bl, rows)
                if field is None:
                    missing.append(
                        f"baseline missing: {shape}/{level_name}/{method}"
                        + ("" if bl is None else
                           f" (cached rows {bl['source_rows'].tolist()},"
                           f" need {rows.tolist()})"))
                    continue
                m = lib.metric_summary(np.abs(field[pts] - gt))
                if m["n_nonfinite"]:
                    missing.append(f"nonfinite: {shape}/{level_name}/{method}: "
                                   f"{m['n_nonfinite']} points excluded")
                rows_out.append({**base, "method": method, **m})

    df_out = pd.DataFrame(rows_out)
    df_out.to_csv(out_csv, index=False)
    missing_txt.write_text("\n".join(missing) + ("\n" if missing else ""))
    side = out_csv.parent / lib.METHOD_LABELS_FILE
    if extras:
        import json
        side.write_text(json.dumps({ex["key"]: ex["label"] for ex in extras}, indent=1))
    elif side.exists():
        side.unlink()          # stale labels from an earlier --extra_model run

    n_combos = len({(r['shape'], r['level']) for r in rows_out})
    print(f"metrics.csv: {len(df_out)} rows over {n_combos} (shape,level) combos "
          f"-> {out_csv}")
    for method in ["ours"] + methods + [ex["key"] for ex in extras]:
        sub = df_out[df_out.method == method] if len(df_out) else []
        print(f"  {method:6s}: {len(sub)} combos")
    print(f"missing_report.txt: {len(missing)} entries -> {missing_txt}")
    if missing:
        print("  (first 10)")
        for line in missing[:10]:
            print(f"    {line}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

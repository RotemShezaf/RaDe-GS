"""Phase 6 — Aggregate per-mode test_sdf_accuracy JSONs into one summary table.

Scans iteration_<N>/sdf_accuracy_<tag>.json files and prints + saves a
side-by-side comparison (CSV + Markdown).  Designed to follow
``run_phase6_endtoend.sh`` but works on any model with multiple per-mode JSONs.

Usage::

    /home/rotem.shezaf/miniconda3/envs/geo_splat/bin/python \\
        run_phase6_aggregate.py -m <model_path> --iteration -1
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def _resolve_iteration(model_path, iteration):
    pc = Path(model_path) / "point_cloud"
    iters = [int(d.name.split("_", 1)[1]) for d in pc.iterdir()
             if d.is_dir() and d.name.startswith("iteration_")]
    if not iters: raise FileNotFoundError(f"No iteration_* under {pc}")
    return max(iters) if iteration < 0 else iteration


# Metric keys we care about (others are kept as raw dict in the CSV).
METRIC_KEYS = [
    ("global", "rmse"),
    ("global", "mae"),
    ("global", "pearson_r"),
    ("global", "spearman_rho"),
    ("global", "sign_accuracy"),
    ("near_surface", "rmse"),
    ("near_surface", "mae"),
    ("near_surface", "sign_accuracy"),
    ("floater_detection", "f1_at_thresh"),
    ("counts", "n_finite"),
    ("counts", "n_floater_pred"),
    ("counts", "n_floater_gt"),
]


def _flatten(d, key_path=()):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, key_path + (str(k),)))
    else:
        out[".".join(key_path)] = d
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-m", "--model_path", required=True)
    p.add_argument("--iteration", type=int, default=-1)
    args = p.parse_args()

    iter_n = _resolve_iteration(args.model_path, args.iteration)
    iter_dir = Path(args.model_path) / "point_cloud" / f"iteration_{iter_n}"
    json_files = sorted(iter_dir.glob("sdf_accuracy_*.json"))
    if not json_files:
        print(f"No sdf_accuracy_*.json under {iter_dir}")
        return

    print(f"Aggregating {len(json_files)} JSONs from {iter_dir}\n")

    rows = []
    for jp in json_files:
        tag = jp.stem.replace("sdf_accuracy_", "")
        data = json.loads(jp.read_text())
        flat = _flatten(data)
        rows.append({"tag": tag, **flat})

    # Metric keys union, sorted
    all_keys = set()
    for r in rows: all_keys.update(r.keys())
    all_keys.discard("tag")
    keys_sorted = sorted(all_keys)

    # ---- CSV -------------------------------------------------------------
    csv_path = iter_dir / "phase6_summary.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["tag", *keys_sorted])
        w.writeheader()
        for r in rows:
            w.writerow({"tag": r["tag"], **{k: r.get(k, "") for k in keys_sorted}})
    print(f"Wrote {csv_path}")

    # ---- Markdown ---------------------------------------------------------
    md = ["# Phase 6 — search-mode comparison",
          f"Model: `{args.model_path}`  iteration: `{iter_n}`",
          ""]
    headline = ["tag",
                "global.rmse", "global.mae",
                "global.sign_accuracy",
                "near_surface.rmse", "near_surface.mae",
                "near_surface.sign_accuracy",
                "counts.n_floater_pred", "counts.n_floater_gt"]
    md.append("| " + " | ".join(headline) + " |")
    md.append("|" + "|".join("---" for _ in headline) + "|")
    for r in rows:
        cells = [r["tag"]]
        for k in headline[1:]:
            v = r.get(k, "")
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            else:
                cells.append(str(v))
        md.append("| " + " | ".join(cells) + " |")
    md_path = iter_dir / "phase6_summary.md"
    md_path.write_text("\n".join(md))
    print(f"Wrote {md_path}")

    print("\n=== Summary ===")
    for line in md[3:]:
        print(line)


if __name__ == "__main__":
    main()

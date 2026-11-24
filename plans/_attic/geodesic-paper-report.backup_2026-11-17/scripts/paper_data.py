"""Data layer of the geodesic-paper-report skill.

Loads the paper registry, makes sure each dataset has an aggregated metrics.csv (by
calling the geodesic-viz-report-mesh skill's aggregate_metrics.py — the single source of
metric definitions), and turns eval trees into the per-(method, level) macro statistics
and fitted orders the tables / figures / number macros are built from.

It deliberately reuses the helper functions of the repo's
scripts/sphere_mesh/iso_log/tables/make_icml_tables.py (`mit`), so the Markdown mirror in
EXPERIMENTS.md and the paper output can never drift apart.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(os.environ.get("RADEGS_ROOT", "/home/rotem.shezaf/RaDe-GS"))
MESH_SKILL = Path(os.environ.get(
    "GEODESIC_MESH_SKILL_DIR", Path.home() / ".claude/skills/geodesic-viz-report-mesh")) / "scripts"
DEFAULT_REGISTRY = REPO / "report_presentation" / "paper_registry.yaml"

sys.path.insert(0, str(REPO / "scripts/sphere_mesh/iso_log/tables"))
import make_icml_tables as mit  # noqa: E402

PENDING = mit.PENDING
BASELINE_KEYS = ("vtp", "fmm", "heat", "gdist")


def rpath(p) -> Path:
    """Registry path -> absolute Path (relative paths are under the repo root)."""
    p = Path(os.path.expanduser(str(p)))
    return p if p.is_absolute() else REPO / p


def load_registry(path=None) -> dict:
    reg = yaml.safe_load(Path(path or DEFAULT_REGISTRY).read_text())
    reg["_path"] = str(path or DEFAULT_REGISTRY)
    sph = yaml.safe_load(rpath(reg["sphere_registry"]).read_text())
    reg["_sphere"] = sph                      # datasize + hparams sections live there
    return reg


# ───────────────────────────── metrics.csv ─────────────────────────────

def metrics_path(reg: dict, ds: dict) -> Path:
    return rpath(reg["eval_base"]) / ds["primary_eval"] / "report_mesh" / "metrics.csv"


def aggregate(reg: dict, ds: dict, force: bool = False) -> int:
    """Build the dataset's metrics.csv with the mesh-report skill's aggregator.

    Runs when the file is missing, or (force) when classical baselines were reported
    missing and may have been computed since. A metrics.csv that the report skill built
    with --extra_model rows (sidecar method_labels.json) is never rebuilt from here — the
    paper only needs its "ours" + classical rows, and rebuilding would drop the extras
    from the report's own graphs.
    """
    out = metrics_path(reg, ds)
    if out.exists() and not force:
        return 0
    if out.exists() and (out.parent / "method_labels.json").exists():
        return 0
    cmd = [sys.executable, str(MESH_SKILL / "aggregate_metrics.py"),
           "--eval_dir", str(rpath(reg["eval_base"]) / ds["primary_eval"]),
           "--mesh_root", str(rpath(ds["mesh_root"])),
           "--num_sources", str(ds.get("num_sources", 4))]
    return subprocess.call(cmd, cwd=REPO)


def baselines_newer_than_metrics(reg: dict, ds: dict) -> bool:
    """True when a baseline fleet finished AFTER metrics.csv was built — the only case in
    which re-aggregating can fill more classical cells (a solver failure stays missing
    forever and must not trigger a slow re-aggregation on every run)."""
    mp = metrics_path(reg, ds)
    if not mp.exists():
        return True
    logs = mp.parent / "_baseline_logs"
    marks = [logs / m / "_ALL_DONE" for m in ("vtp", "fmm", "heat")]
    return any(m.exists() and m.stat().st_mtime > mp.stat().st_mtime for m in marks)


def missing_baselines(reg: dict, ds: dict) -> list:
    """(shape, level, method) triples the aggregator reported as uncovered."""
    rep = metrics_path(reg, ds).parent / "missing_report.txt"
    if not rep.exists():
        return []
    out = []
    for line in rep.read_text().splitlines():
        if line.startswith("baseline missing:"):
            parts = line.split(":", 1)[1].strip().split()[0].split("/")
            if len(parts) == 3:
                out.append(tuple(parts))
    return out


def launch_baselines(reg: dict, ds: dict, session: str) -> int:
    """Start the mesh-report skill's CPU baseline launcher for this dataset (Q13)."""
    cmd = ["bash", str(MESH_SKILL / "launch_baselines.sh"),
           "--eval_dir", str(rpath(reg["eval_base"]) / ds["primary_eval"]),
           "--mesh_root", str(rpath(ds["mesh_root"])),
           "--num_sources", str(ds.get("num_sources", 4)), "--session", session,
           "--levels", _eval_level_range(reg, ds), "--cpus", "4"]
    return subprocess.call(cmd, cwd=REPO)


def _eval_level_range(reg: dict, ds: dict) -> str:
    """'lo-hi' of the level indices that actually have eval results."""
    lv = set()
    for csv in (rpath(reg["eval_base"]) / ds["primary_eval"]).rglob("propagation_debug.csv"):
        m = mit.LEVEL_RE.match(csv.parent.name)
        if m:
            lv.add(int(m.group(1)))
    return f"{min(lv)}-{max(lv)}" if lv else "1-16"


# ───────────────────────────── statistics ─────────────────────────────

def build_dataset(reg: dict, ds: dict) -> dict | None:
    """Per-row macro stats for one registry dataset (None if it has no metrics yet)."""
    mp = metrics_path(reg, ds)
    if not mp.exists():
        return None
    prim = pd.read_csv(mp)
    prim = prim[np.isfinite(prim.mae)]
    ours = prim[prim.method == "ours"]
    if not len(ours):
        return None
    levels = sorted(int(v) for v in ours.level.unique())
    exp = ds.get("expected_shapes", "auto")
    expected = int(ours["shape"].nunique()) if exp == "auto" else int(exp)
    geom = ours.groupby("level").agg(h=("mean_edge", "mean"), V=("n_vertices", "first"))
    main_hub = ds.get("main_huberman")
    rows = []
    for r in ds["rows"]:
        if r.get("source") == "primary":
            method = r["key"] if r["key"] in BASELINE_KEYS else "ours"
            df = prim[prim.method == method][["shape", "level", "mae", "linf", "n_points"]]
        else:
            ed = rpath(reg["eval_base"]) / r["eval_dir"] if r.get("eval_dir") else None
            df = mit.load_eval_tree(ed, r.get("suffix", ""))
        stats = mit.macro(df, levels, expected)
        n_any = int(df["shape"].nunique()) if len(df) else 0
        rows.append({**r, "md": r.get("md", r["label"]), "stats": stats,
                     "n_results": int(len(df)), "n_shapes_any": n_any,
                     "has_data": any("mae_mean" in s for s in stats.values()),
                     "is_main_huberman": r["key"] == main_hub})
    ts = {"id": ds["id"], "ds": ds, "levels": levels, "expected": expected,
          "h": {l: float(geom.h[l]) for l in levels},
          "V": {l: int(geom.V[l]) for l in levels}, "rows": rows, "prim": prim}
    ts["orders"] = {o["key"]: o for o in mit.orders(ts)}
    if ds.get("per_animal"):
        ts["animals"] = per_animal(prim, levels)
    return ts


def per_animal(prim: pd.DataFrame, levels) -> dict:
    """{animal: {"n": n_shapes, method: {level: (mean, std) | None}}} — a cell is filled
    only when every shape of that animal has the (method, level) result."""
    out = {}
    ours = prim[prim.method == "ours"]
    for animal, sub_o in ours.groupby("animal"):
        n = int(sub_o["shape"].nunique())
        rec = {"n": n}
        for method in ("ours",) + BASELINE_KEYS:
            sub = prim[(prim.method == method) & (prim.animal == animal)]
            if not len(sub):
                continue
            rec[method] = {}
            for l in levels:
                v = sub[sub.level == l].mae
                rec[method][l] = (float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0) \
                    if len(v) == n else None
        out[animal] = rec
    return out


def resolve_main_rows(ts: dict) -> list:
    """Row keys of the MAIN table / figure, with MAIN_HUBERMAN substituted."""
    ds = ts["ds"]
    keys = []
    for k in ds.get("main_rows", [r["key"] for r in ds["rows"]]):
        if k == "MAIN_HUBERMAN":
            if ds.get("main_huberman"):
                keys.append(ds["main_huberman"])
        else:
            keys.append(k)
    return keys


def visible_rows(ts: dict, keys=None) -> list:
    """Rows to print: those with data (Q34) or flagged show_when_empty (Q11/Q16)."""
    rows = ts["rows"] if keys is None else [r for k in keys for r in ts["rows"] if r["key"] == k]
    return [r for r in rows if r["has_data"] or r.get("show_when_empty")]


def subset(ts: dict, rows: list) -> dict:
    """A shallow copy of ts restricted to `rows` (best-per-column is then computed among
    the rows actually shown)."""
    return {**ts, "rows": rows}


def load_datasize(reg: dict) -> dict:
    sph = reg["_sphere"]
    return mit.load_datasize({"datasize": sph["datasize"], "expected_shapes": sph["expected_shapes"]})


def hparams(reg: dict) -> dict:
    return mit.hparam_rows({"hparams": reg["_sphere"]["hparams"]})


def coverage(reg: dict) -> list:
    """One record per (dataset, row): how complete it is. Drives `coverage` + STATUS.md."""
    out = []
    for ds in reg["datasets"]:
        ts = build_dataset(reg, ds)
        if ts is None:
            out.append({"dataset": ds["id"], "row": "(dataset)", "state": "no metrics.csv yet",
                        "levels_done": 0, "levels": 0, "detail": str(metrics_path(reg, ds))})
            continue
        nl = len(ts["levels"])
        for r in ts["rows"]:
            done = sum("mae_mean" in s for s in r["stats"].values())
            partial = [f"L{l}:{s['n']}/{ts['expected']}" for l, s in r["stats"].items()
                       if "mae_mean" not in s and s["n"] > 0]
            state = "complete" if done == nl else ("partial" if done or partial else "pending")
            out.append({"dataset": ds["id"], "row": r["key"], "state": state,
                        "levels_done": done, "levels": nl, "detail": ", ".join(partial),
                        "eval_dir": (r.get("eval_dir") or ("(primary) " + ds["primary_eval"]
                                                             if r.get("source") == "primary" else "(no eval run yet)")),
                        "suffix": r.get("suffix", "")})
        mb = missing_baselines(reg, ds)
        if mb:
            out.append({"dataset": ds["id"], "row": "(classical baselines)", "state": "partial",
                        "levels_done": 0, "levels": 0,
                        "detail": f"{len(mb)} (shape, level, method) baseline results missing"})
    return out

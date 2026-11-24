#!/usr/bin/env python3
"""Refresh the sphere_iso_log ICML tables + the report-skill plots as results land.

plan_sphere_icml_experiments_2026-11-16.md. Idempotent; run by hand or in a loop
(`--loop_minutes 30`). Each pass:

  1. `make_icml_tables.py`  — LaTeX + Markdown tables (pending cells stay `--`).
  2. For every transformer arm (uniform/k1/k2) whose 320-mesh eval is COMPLETE:
     build its `report_mesh/metrics.csv` (needed by the cross-arm graph itemC).
  3. Main report (k4 transformer tree, `report_mesh/`): re-aggregate with every
     COMPLETE Huberman run of REPORT_A as `--extra_model`, then graphs (+ `--arms`
     for the complete transformer arms), tables and the docx.
  4. Second Huberman report (`report_mesh_huberman_b/`, REPORT_B) the same way
     (the skill plots at most 4 extra learned methods per report).
  5. The `geodesic-paper-report` skill (`--stage all`): paper tables / figures / numbers
     into report_presentation/paper_generated/ (and the Overleaf branch once cloned).
Steps 3-4 only re-run when the set of complete inputs changed (stamp file).

Nothing here needs a GPU; it only reads eval CSVs.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SKILL = Path(os.environ.get("GEODESIC_MESH_SKILL_DIR",
                            Path.home() / ".claude/skills/geodesic-viz-report-mesh")) / "scripts"
EVAL = ROOT / "geodesic_propagation/eval_propagation_debug/sphere/mesh_multilevel_iso_log"
MESH_ROOT = ROOT / "TrainData/Sphere/mesh_multilevel_iso_log"
PRIMARY = EVAL / "sphere_iso_log_mm_80_k4_geo_ring4"
N_EXPECTED = 320
HUB = "Huberman et al. (our reimpl.)"
ARMS = {"uniform": "sphere_iso_log_mm_80_uniform_geo_ring4", "V^1": "sphere_iso_log_mm_80_k1_geo_ring4",
        "V^2": "sphere_iso_log_mm_80_k2_geo_ring4", "V^4": "sphere_iso_log_mm_80_k4_geo_ring4"}
# (label, eval dir name, level-dir suffix) — at most 4 per report.
# 2026-11-17 (user): ring 3 is the current Huberman baseline => the MAIN report shows the
# ring-3 runs; the ring-4 runs (V^4 one early-stopped at epoch 69) go to report B.
REPORT_A = [(f"{HUB}, ring 3, V^4 data", "sphere_iso_log_mm_80_k4_deep_ring3_f32c", ""),
            (f"{HUB}, ring 3, V^4 data, no floors", "sphere_iso_log_mm_80_k4_deep_ring3_f32c", "_nofloor"),
            (f"{HUB}, ring 3, uniform data", "sphere_iso_log_mm_80_uniform_deep_ring3_f32c", ""),
            (f"{HUB}, ring 3, uniform data, no floors", "sphere_iso_log_mm_80_uniform_deep_ring3_f32c", "_nofloor")]
REPORT_B = [(f"{HUB}, ring 4, V^4 data (early-stopped)", "sphere_iso_log_mm_80_k4_deep_ring4_f32c_earlystop69", ""),
            (f"{HUB}, ring 4, V^4 data (early-stopped), no floors", "sphere_iso_log_mm_80_k4_deep_ring4_f32c_earlystop69", "_nofloor"),
            (f"{HUB}, ring 4, uniform data", "sphere_iso_log_mm_80_uniform_deep_ring4_f32c", ""),
            (f"{HUB}, ring 4, uniform data, no floors", "sphere_iso_log_mm_80_uniform_deep_ring4_f32c", "_nofloor")]

def n_results(tree: Path, suffix: str = "") -> int:
    if not tree.is_dir():
        return 0
    n = 0
    for p in tree.rglob("propagation_debug.csv"):
        name = p.parent.name
        if suffix:
            n += name.endswith(suffix)
        else:
            n += name.startswith("level_") and name.split("_v")[-1].isdigit()
    return n


def run(cmd) -> int:
    print("  $ " + " ".join(str(c) for c in cmd), flush=True)
    return subprocess.call([str(c) for c in cmd], cwd=ROOT)


def skill(script: str, *args) -> int:
    return run([sys.executable, SKILL / script, *args])


def refresh_report(name: str, extras, arms_ok: dict) -> None:
    complete = [(lab, d, suf) for lab, d, suf in extras if n_results(EVAL / d, suf) >= N_EXPECTED]
    rm = PRIMARY / name
    stamp = rm / "_refresh_stamp.json"
    state = {"extras": [f"{d}{suf}" for _l, d, suf in complete], "arms": sorted(arms_ok)}
    if name != "report_mesh" and not complete:
        return
    if stamp.exists() and json.loads(stamp.read_text()) == state:
        print(f"[{name}] up to date ({len(complete)} Huberman rows, {len(arms_ok)} arms)")
        return
    print(f"[{name}] rebuilding: {len(complete)}/{len(extras)} Huberman rows complete, arms={sorted(arms_ok)}")
    rm.mkdir(parents=True, exist_ok=True)
    metrics = rm / "metrics.csv"
    agg = ["--eval_dir", PRIMARY, "--mesh_root", MESH_ROOT, "--num_sources", "1", "--out", metrics]
    for lab, d, suf in complete:
        agg += ["--extra_model", f"{lab}={EVAL / d}" + (f"@{suf}" if suf else "")]
    if skill("aggregate_metrics.py", *agg) != 0:
        return
    g = ["--eval_dir", PRIMARY, "--metrics", metrics]
    if len(arms_ok) >= 2:
        g += ["--arms", ",".join(f"{k}={v}" for k, v in arms_ok.items())]
    rc = skill("graphs.py", *g)
    rc |= skill("tables.py", "--eval_dir", PRIMARY, "--metrics", metrics)
    if name == "report_mesh":
        rc |= skill("compile_report.py", "--eval_dir", PRIMARY, "--mesh_root", MESH_ROOT,
                    "--doc_level", "6", "--doc_shapes", "sphere80,sphere81",
                    "--title", "Geodesic Prediction on sphere_iso_log — Evaluation Report")
    if rc == 0:
        stamp.write_text(json.dumps(state))


def one_pass() -> None:
    print(f"=== refresh {time.strftime('%F %T')} ===", flush=True)
    run([sys.executable, "scripts/sphere_mesh/iso_log/tables/make_icml_tables.py"])
    arms_ok = {}
    for label, d in ARMS.items():
        tree = EVAL / d
        if n_results(tree) < N_EXPECTED:
            continue
        m = tree / "report_mesh" / "metrics.csv"
        if not m.exists():
            skill("aggregate_metrics.py", "--eval_dir", tree, "--mesh_root", MESH_ROOT,
                  "--num_sources", "1")
        if m.exists():
            arms_ok[label] = m
    refresh_report("report_mesh", REPORT_A, arms_ok)
    refresh_report("report_mesh_huberman_b", REPORT_B, arms_ok)
    for d in sorted({d for _l, d, _s in REPORT_A + REPORT_B}):
        print(f"  {d}: floors {n_results(EVAL / d)}/{N_EXPECTED}, "
              f"no-floor {n_results(EVAL / d, '_nofloor')}/{N_EXPECTED}")
    # paper material (geodesic-paper-report skill): offline target + Overleaf branch if cloned
    paper = Path.home() / ".claude/skills/geodesic-paper-report/scripts/paper_report.py"
    if paper.exists():
        run([sys.executable, paper, "--stage", "all"])
    sw = ROOT / "checkpoints/sphere/mesh_multilevel_iso_log/sweep_datasize"
    done = sorted(p.parent.name for p in sw.glob("*/TRIAL_DONE")) if sw.is_dir() else []
    print(f"  sweep trials done: {len(done)}/14 {done}", flush=True)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--loop_minutes", type=float, default=0,
                    help="Repeat every N minutes (0 = one pass)")
    a = ap.parse_args(argv)
    while True:
        one_pass()
        if a.loop_minutes <= 0:
            return 0
        time.sleep(a.loop_minutes * 60)


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""One trial of the sphere_iso_log DATASET-SIZE sweep (W&B agent entry point).

plan_sphere_icml_experiments_2026-11-16.md (Q37-Q47). Called by `wandb agent`
with `--family {transformer,deep_solver} --max_examples N` (N = -1 ⇒ full train
pool), or by hand with the same flags (add --no_wandb for a dry run).

Steps
  1. Write <save_dir>/train_config.yaml = the family's k4 ring-4 base config +
     the sweep protocol (fixed_val_split, nested max_examples, epoch_train_examples
     = full pool) + per-trial save/log/run names.
  2. Train (subprocess of models/train_gaussian_patch_transformer.py; inside a
     wandb agent the trainer's wandb.init attaches to the sweep run via env).
  3. FM-evaluate best_model.pth on spheres 80..99 x 16 levels (with floors; the
     deep_solver family also --no_floor) via eval/eval_checkpoint_fleet.py.
  4. Write <save_dir>/fm_summary.json (macro MAE / L-inf per level) and, when a
     wandb run id is known, log the summary back to that run.
A finished trial leaves <save_dir>/TRIAL_DONE and is skipped on re-invocation.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
CFG_DIR = ROOT / "models/configs/sphere/mesh_multilevel_iso_log"
BASE = {
    "transformer": ("combined_sphere_iso_log_mm_80_k4_geo_ring4.yaml", "geo_ring4"),
    # 2026-11-17 (user): the Huberman family runs at RING 3 — the paper's own support and the
    # ring of the current baseline (the ring-4 baseline run was unstable / early-stopped).
    "deep_solver": ("combined_sphere_iso_log_mm_80_k4_deep_ring3_f32c.yaml", "deep_ring3_f32c"),
}
FAMILY_RING = {"transformer": 4, "deep_solver": 3}
SWEEP_REL = "sphere/mesh_multilevel_iso_log/sweep_datasize"


def size_tag(n: int) -> str:
    if n < 0:
        return "full"
    if n % 1_000_000 == 0:
        return f"{n // 1_000_000}M"
    if n % 1000 == 0:
        return f"{n // 1000}k"
    return str(n)


NAME_SUFFIX = ""          # set by --name_suffix (smoke tests)


def trial_name(family: str, n: int) -> str:
    return f"k4_{BASE[family][1]}_n{size_tag(n)}{NAME_SUFFIX}"


def build_config(family: str, n: int, num_workers: int, use_wandb: bool) -> tuple[dict, Path]:
    base_file, _ = BASE[family]
    cfg = copy.deepcopy(yaml.safe_load((CFG_DIR / base_file).read_text()))
    name = trial_name(family, n)
    save_dir = Path("checkpoints") / SWEEP_REL / name
    cfg["dataset"]["max_examples"] = None if n < 0 else int(n)
    cfg["dataset"]["fixed_val_split"] = True
    cfg["dataset"]["epoch_train_examples"] = -1
    cfg["dataset"]["subset_seed"] = 42
    if family == "deep_solver":
        # User decision 2026-11-17: the Huberman k4/ring-4 baseline was cut by early
        # stopping at epoch 69 during the noisy high-LR phase (loss spikes, best val
        # 2.1e-4 vs 7.0e-5 for the un-stopped ring-3 run), so every Huberman sweep
        # trial trains the full schedule; the best-validation checkpoint is still kept.
        cfg["early_stopping_cfg"]["early_stopping"] = False
    cfg["infrastructure"]["save_dir"] = f"./{save_dir}"
    cfg["infrastructure"]["num_workers"] = int(num_workers)
    cfg["logging"]["log_file"] = f"./{save_dir}/train.log"
    cfg["logging"]["use_wandb"] = bool(use_wandb)
    cfg["logging"]["wandb_run_name"] = f"sphisolog-datasize-{name.replace('_', '-')}"
    return cfg, save_dir


ACTIVE_WINDOW_MIN = 40.0     # a trial that wrote anything this recently is "running elsewhere"


def last_activity_minutes(save_dir: Path) -> float:
    """Minutes since the trial last wrote a file (train log / checkpoint / eval log).

    Used as a claim/heartbeat so a retry runner (run_missing_trials.py) or a
    late sweep agent never starts a trial that is still alive on another host:
    training writes train.log every epoch and the eval fleet writes a log per
    mesh. inf when the trial left no files at all.
    """
    import time
    newest = 0.0
    dirs = [save_dir] + list((ROOT / "geodesic_propagation/eval_propagation_debug").glob(
        f"_logs_sweep_datasize_{save_dir.name}*"))
    for d in dirs:
        if d.is_dir():
            for f in d.iterdir():
                try:
                    newest = max(newest, f.stat().st_mtime)
                except OSError:
                    pass
    return float("inf") if newest == 0.0 else (time.time() - newest) / 60.0


def fm_summary(save_dir: Path, suffix: str = "") -> dict:
    """Macro (mean over spheres) MAE / L-inf per level from the eval CSVs."""
    import numpy as np
    import pandas as pd
    eval_root = (ROOT / "geodesic_propagation/eval_propagation_debug" / SWEEP_REL
                 / save_dir.name)
    per_level: dict[int, list[tuple[float, float]]] = {}
    for csv in eval_root.glob(f"**/level_*_v*{suffix}/propagation_debug.csv"):
        lvl_dir = csv.parent.name
        if (suffix == "") != (not lvl_dir.endswith("_nofloor")):
            continue
        lvl = int(lvl_dir.split("_")[1])
        e = pd.read_csv(csv)["abs_err"].to_numpy()
        e = e[np.isfinite(e)]
        if len(e):
            per_level.setdefault(lvl, []).append((float(e.mean()), float(e.max())))
    out = {"n_results": sum(len(v) for v in per_level.values()), "levels": {}}
    for lvl in sorted(per_level):
        v = np.array(per_level[lvl])
        out["levels"][lvl] = {"mae_mean": float(v[:, 0].mean()), "mae_std": float(v[:, 0].std(ddof=1)) if len(v) > 1 else 0.0,
                              "linf_mean": float(v[:, 1].mean()), "n_shapes": int(len(v))}
    if out["levels"]:
        out["mae_macro_all_levels"] = float(np.mean([d["mae_mean"] for d in out["levels"].values()]))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--family", required=True, choices=sorted(BASE))
    ap.add_argument("--max_examples", type=int, required=True)
    ap.add_argument("--num_workers", type=int,
                    default=int(os.environ.get("SWEEP_NUM_WORKERS", 24)))
    ap.add_argument("--eval_parallel", type=int,
                    default=int(os.environ.get("SWEEP_EVAL_PARALLEL", 3)))
    ap.add_argument("--no_wandb", action="store_true")
    ap.add_argument("--skip_eval", action="store_true")
    ap.add_argument("--extra", default="", help="Extra trainer CLI args (smoke tests)")
    ap.add_argument("--print_only", action="store_true")
    ap.add_argument("--name_suffix", default="", help="Appended to the trial name (smoke tests)")
    ap.add_argument("--force", action="store_true",
                    help="Run even if the trial wrote files recently (see last_activity_minutes)")
    ap.add_argument("--eval_shapes", default="80-99")
    ap.add_argument("--eval_levels", default="1-16")
    a = ap.parse_args(argv)
    global NAME_SUFFIX
    NAME_SUFFIX = a.name_suffix

    os.chdir(ROOT)
    cfg, save_dir = build_config(a.family, a.max_examples, a.num_workers, not a.no_wandb)
    name = save_dir.name
    if a.print_only:
        print(yaml.safe_dump(cfg, sort_keys=False))
        return 0
    if (save_dir / "TRIAL_DONE").exists():
        print(f"[trial] {name}: TRIAL_DONE present — nothing to do")
        return 0
    idle = last_activity_minutes(save_dir)
    if idle < ACTIVE_WINDOW_MIN and not a.force:
        print(f"[trial] {name}: active elsewhere (last write {idle:.0f} min ago) — skipping")
        return 0
    save_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = save_dir / "train_config.yaml"
    cfg_path.write_text(
        f"# GENERATED by scripts/sphere_mesh/iso_log/sweep/run_datasize_trial.py "
        f"(family={a.family}, max_examples={a.max_examples}); base = {BASE[a.family][0]}\n"
        + yaml.safe_dump(cfg, sort_keys=False))
    print(f"[trial] {name}: config -> {cfg_path}", flush=True)

    cmd = [sys.executable, "models/train_gaussian_patch_transformer.py",
           "--train_config", str(cfg_path)] + a.extra.split()
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc != 0:
        print(f"[trial] {name}: TRAINING FAILED rc={rc}")
        return rc
    ckpt = save_dir / "best_model.pth"
    if not ckpt.exists():
        print(f"[trial] {name}: no best_model.pth")
        return 3
    if a.skip_eval:
        return 0

    fleet = [sys.executable, "scripts/sphere_mesh/iso_log/eval/eval_checkpoint_fleet.py",
             "--train_config", str(cfg_path), "--model_path", str(ckpt),
             "--ring", str(FAMILY_RING[a.family]), "--tag", f"sweep_datasize_{name}",
             "--parallel", str(a.eval_parallel),
             "--shapes", a.eval_shapes, "--levels", a.eval_levels]
    modes = [("", [])] + ([("_nofloor", ["--no_floor"])] if a.family == "deep_solver" else [])
    summary, ok = {"trial": name, "family": a.family, "max_examples": a.max_examples}, True
    for suffix, extra in modes:
        rc = subprocess.call(fleet + extra, cwd=ROOT)
        ok = ok and rc == 0
        summary["fm" + suffix] = fm_summary(save_dir, suffix)
    (save_dir / "fm_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"[trial] {name}: fm_summary.json written (eval ok={ok})", flush=True)

    run_id = os.environ.get("WANDB_RUN_ID")
    if run_id and not a.no_wandb:
        try:
            import wandb
            run = wandb.init(id=run_id, resume="allow",
                             project=cfg["logging"].get("wandb_project"))
            for key in ("fm", "fm_nofloor"):
                s = summary.get(key) or {}
                if "mae_macro_all_levels" in s:
                    run.summary[f"{key}/mae_macro_all_levels"] = s["mae_macro_all_levels"]
                for lvl, d in (s.get("levels") or {}).items():
                    run.summary[f"{key}/mae_level_{lvl}"] = d["mae_mean"]
            run.finish()
        except Exception as e:  # logging back is best-effort
            print(f"[trial] {name}: wandb summary update skipped ({e})")
    if ok:
        (save_dir / "TRIAL_DONE").write_text("ok\n")
    return 0 if ok else 4


if __name__ == "__main__":
    raise SystemExit(main())

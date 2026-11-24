#!/usr/bin/env python3
"""Collect VERIFIED facts about every trained model listed under `models:` in the paper
registry (report_presentation/paper_registry.yaml) -> one JSON the table writers read.

plan_sphere_experiments_report_2026-11-24.md (user: "really check the parameters").

Nothing here is copied from a config comment or a doc string. For every model:
  * the network is rebuilt by `ModelHandler` — the SAME loading path the evaluations used —
    from the checkpoint + its training YAML, and the weights are loaded into it;
  * parameters are COUNTED on that module (`sum(p.numel())` over trainable parameters),
    buffers are counted separately, and the two must add up to the number of elements
    stored in the checkpoint (`params + buffers == state-dict elements`, asserted);
  * structure (layers, width, heads, ...) is read from the module / its state-dict shapes;
  * epochs, best epoch and best validation MAE come from the checkpoint itself;
  * training time and early-stopping events come from the run's train.log.

This file imports torch and must NOT import pandas / matplotlib (importing torch after
them segfaults on the login node): the paper skill runs it as a subprocess.

Usage:
    python scripts/sphere_mesh/iso_log/tables/collect_models.py \
        [--registry report_presentation/paper_registry.yaml] [--out <json>] [--force]
A model whose checkpoint + config are unchanged since the last run is taken from the
previous JSON (loading ~30 checkpoints from NFS takes a minute otherwise).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
DEFAULT_REGISTRY = ROOT / "report_presentation/paper_registry.yaml"
DEFAULT_OUT = ROOT / "report_presentation/paper_generated/.cache/models_data.json"
TS = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")


def _rp(p) -> Path:
    p = Path(str(p)).expanduser()
    return p if p.is_absolute() else ROOT / p


def _signature(paths) -> str:
    return "|".join(f"{p}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in paths if p.exists())


def parse_train_log(log: Path) -> dict:
    """Wall-clock training time, loader sizes, epochs actually run and early stopping, from
    train.log. A run may consist of several segments (a resume after a stop): the time is
    the SUM of the segments and the early-stopping state is the LAST segment's."""
    out = {"train_batches": None, "val_batches": None, "early_stopped": False, "stopped_epoch": None,
           "train_hours": None, "last_epoch": None, "epoch_minutes": None, "segments": 0}
    if not log.exists():
        return out
    seconds, n_epochs = 0.0, 0
    seg_start = last_ts = None
    for line in log.read_text(errors="replace").splitlines():
        m = TS.match(line)
        if m:
            last_ts = datetime.fromisoformat(m.group(1))
        if "Train batches:" in line:
            out["train_batches"] = int(re.search(r"Train batches:\s*(\d+)", line).group(1))
        elif "Val batches:" in line:
            out["val_batches"] = int(re.search(r"Val batches:\s*(\d+)", line).group(1))
        elif "Starting training from epoch" in line:
            if seg_start and seg_end and seg_end > seg_start:
                seconds += (seg_end - seg_start).total_seconds()
            seg_start, seg_end = last_ts, last_ts                 # the message line itself has no timestamp
            out["segments"] += 1
            out["early_stopped"], out["stopped_epoch"] = False, None
        else:
            e = re.search(r"\[Training\] Epoch (\d+)/(\d+)", line)
            if e:
                out["last_epoch"] = int(e.group(1))
                n_epochs += 1
            s_ = re.search(r"Early stopping triggered at epoch (\d+)", line)
            if s_:
                out["early_stopped"], out["stopped_epoch"] = True, int(s_.group(1))
        if seg_start is not None and last_ts is not None:
            seg_end = last_ts
    if seg_start and seg_end and seg_end > seg_start:
        seconds += (seg_end - seg_start).total_seconds()
    if seconds > 0:
        out["train_hours"] = round(seconds / 3600.0, 2)
        if n_epochs:
            out["epoch_minutes"] = round(seconds / 60.0 / n_epochs, 2)
    return out


def describe(spec: dict) -> dict:
    """All verified facts for ONE checkpoint (see the module docstring)."""
    import torch
    from geodesic_propagation.utils.model_handler import ModelHandler

    cfg_path = _rp(spec["train_config"])
    cfg = yaml.safe_load(cfg_path.read_text())
    ckpt_dir = _rp(spec.get("checkpoint") or cfg["infrastructure"]["save_dir"])
    ckpt_path = ckpt_dir / "best_model.pth"
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    sd_elems = int(sum(t.numel() for t in sd.values()))

    import contextlib, io
    with contextlib.redirect_stdout(io.StringIO()):               # ModelHandler prints a model card
        handler = ModelHandler(model_path=str(ckpt_path), device="cpu", train_config_path=str(cfg_path))
    model = handler.model
    n_train = int(sum(p.numel() for p in model.parameters() if p.requires_grad))
    n_all = int(sum(p.numel() for p in model.parameters()))
    # "buffers" = the non-trainable tensors SAVED with the model (persistent buffers, e.g. a fixed
    # sinusoidal table). Non-persistent helper buffers are not weights and are not counted.
    param_names = {k for k, _ in model.named_parameters()}
    n_buf = int(sum(v.numel() for k, v in model.state_dict().items() if k not in param_names))
    # the rebuilt module must be exactly what the checkpoint stores
    missing = set(model.state_dict()) ^ set(sd)
    assert not missing, f"{ckpt_path}: state-dict keys differ from the rebuilt module: {sorted(missing)[:5]}"
    assert n_all + n_buf == sd_elems, f"{ckpt_path}: params {n_all} + buffers {n_buf} != checkpoint {sd_elems}"
    for k, v in model.state_dict().items():
        assert v.shape == sd[k].shape, f"{ckpt_path}: shape mismatch at {k}"

    mc, dc, tc = cfg.get("model", {}), cfg.get("dataset", {}), cfg.get("training", {})
    es = cfg.get("early_stopping_cfg", {})
    family = "deep_solver" if (mc.get("architecture") or "transformer") == "deep_solver" else "transformer"
    dcfg_path = _rp(dc["dataset_config"])
    dcfg = yaml.safe_load(dcfg_path.read_text())
    arch = {}
    if family == "transformer":
        blocks = sorted({int(k.split(".")[1]) for k in sd if k.startswith("encoder_blocks.")})
        width = int(sd["cls_token"].shape[-1]) if "cls_token" in sd else int(mc.get("embed_dim"))
        qkv = sd.get("encoder_blocks.0.attn.qkv.weight")
        ff = sd.get("encoder_blocks.0.mlp.net.0.weight")
        head_in = next((int(v.shape[1]) for k, v in sd.items() if k.startswith("prediction_head.") and v.dim() == 2), None)
        arch = {"layers": len(blocks), "width": width, "heads": int(getattr(model, "num_heads", mc.get("num_heads"))),
                "ff_width": int(ff.shape[0]) if ff is not None else None,
                "qkv_rows": int(qkv.shape[0]) if qkv is not None else None,
                "has_cls": "cls_token" in sd, "pool": mc.get("pool"), "head_in": head_in,
                "pe": mc.get("pos_encoding_type", "index"),
                "pe_sin_dim": int(sd["geo_center_pos_embed.proj.weight"].shape[1])
                if "geo_center_pos_embed.proj.weight" in sd else None,
                "pe_learnable_scale": "geo_center_pos_embed._scale_raw" in sd,
                "encoder_type": mc.get("encoder_type")}
        if "geo_center_pos_embed._scale_raw" in sd:
            arch["pe_scale_learned"] = round(float(torch.nn.functional.softplus(sd["geo_center_pos_embed._scale_raw"])), 4)
    else:
        lin = [(k, tuple(v.shape)) for k, v in sd.items() if v.dim() == 2]
        enc = [s for k, s in lin if k.startswith("encoder.")]
        head = [s for k, s in lin if k.startswith("head.")]
        arch = {"in_dim": enc[0][1], "stage_widths": sorted({s[0] for s in enc[:-1]}), "latent": enc[-1][0],
                "encoder_linear_layers": len(enc), "head_dims": [s[0] for s in head],
                "preset": mc.get("solver_preset", "model1"), "pool": "max", "pe": "none"}

    hist = ck.get("history", {}) or {}
    log = parse_train_log(ckpt_dir / "train.log")
    ring = int(dc["ring"])
    saved_cap = (dcfg.get("patch_max_neighbors", {}) or {}).get("euclidean", {}) or (dcfg.get("ring_size_mapping", {}) or {}).get("euclidean", {})
    batch = int(tc["batch_size"])
    weights_dtype = sorted({str(t.dtype).replace("torch.", "") for t in sd.values() if t.is_floating_point()})
    return {
        "key": spec["key"], "family": family, "arch": arch,
        "n_params": n_train, "n_params_all": n_all, "n_buffers": n_buf, "state_dict_elems": sd_elems,
        "ring": ring, "model_cap": int(handler.get_max_neighbors()),
        "saved_cap": int(saved_cap[ring]) if isinstance(saved_cap, dict) and ring in saved_cap else None,
        "attributes": list(handler.get_attributes()),
        "data_dtype": dcfg.get("dtype", "float32"), "weights_dtype": weights_dtype,
        "dataset_config": str(dc["dataset_config"]), "dataset_name": dcfg_path.stem.replace("combined_", ""),
        "allocation_power": dcfg.get("proportional_power"),
        "max_examples": dc.get("max_examples"), "train_split": dc.get("train_split"),
        "fixed_val_split": bool(dc.get("fixed_val_split")), "epoch_train_examples": dc.get("epoch_train_examples"),
        "train_examples_per_epoch": (log["train_batches"] * batch) if log["train_batches"] else None,
        "batch_size": batch, "lr": float(tc["learning_rate"]), "min_lr": float(tc.get("min_learning_rate", 0) or 0),
        "warmup_epochs": int(tc.get("warmup_epochs", 0) or 0), "weight_decay": float(tc.get("weight_decay", 0) or 0),
        "loss": tc.get("loss_type"), "epochs_max": int(tc["num_epochs"]),
        "seed": tc.get("seed"), "grad_clip": tc.get("gradient_clip_norm"),
        # the YAML may have been edited after the run: an early stop seen in the log wins
        "early_stopping": bool(es.get("early_stopping")) or log["early_stopped"], "patience": es.get("patience"),
        "best_epoch": int(ck.get("epoch")) if ck.get("epoch") is not None else None,
        "epochs_run": log["last_epoch"] or len(hist.get("train_loss", [])),
        "stopped_epoch": log["stopped_epoch"], "segments": log["segments"],
        "best_val_mae": float(ck["best_val_mae"]) if ck.get("best_val_mae") is not None else None,
        "max_train_loss": float(max(hist["train_loss"])) if hist.get("train_loss") else None,
        "early_stopped": log["early_stopped"], "train_hours": log["train_hours"],
        "epoch_minutes": log["epoch_minutes"],
        "checkpoint": str(ckpt_dir.relative_to(ROOT)) if ckpt_dir.is_relative_to(ROOT) else str(ckpt_dir),
        "train_config": str(cfg_path.relative_to(ROOT)) if cfg_path.is_relative_to(ROOT) else str(cfg_path),
    }


def expand(spec: dict) -> list:
    """A registry row is ONE checkpoint, or (`trials_glob`) a family of sweep trial dirs
    that each carry their own train_config.yaml + best_model.pth."""
    if "trials_glob" not in spec:
        return [spec]
    out = []
    for d in sorted(_rp(spec["trials_root"]).glob(spec["trials_glob"])):
        if (d / "best_model.pth").exists() and (d / "train_config.yaml").exists():
            out.append({"key": f"{spec['key']}::{d.name}", "train_config": str(d / "train_config.yaml"),
                        "checkpoint": str(d), "trial": d.name})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--registry", default=str(DEFAULT_REGISTRY))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--force", action="store_true", help="re-read every checkpoint")
    a = ap.parse_args(argv)
    reg = yaml.safe_load(Path(a.registry).read_text())
    out_path = Path(a.out)
    prev = json.loads(out_path.read_text()) if out_path.exists() and not a.force else {}
    data, n_new, failed = {}, 0, []
    for row in reg.get("models", []):
        for spec in expand(row):
            cfgp = _rp(spec["train_config"])
            try:
                cfg = yaml.safe_load(cfgp.read_text())
                cdir = _rp(spec.get("checkpoint") or cfg["infrastructure"]["save_dir"])
                sig = _signature([cfgp, cdir / "best_model.pth", cdir / "train.log"])
                old = prev.get(spec["key"])
                if old and old.get("_sig") == sig:
                    data[spec["key"]] = old
                    continue
                rec = describe(spec)
                rec["_sig"] = sig
                if spec.get("trial"):
                    rec["trial"] = spec["trial"]
                data[spec["key"]] = rec
                n_new += 1
                print(f"  {spec['key']}: {rec['n_params']:,} parameters (+{rec['n_buffers']:,} buffer elements) "
                      f"== checkpoint {rec['state_dict_elems']:,}  OK", flush=True)
            except Exception as e:                                   # one broken model must not hide the rest
                failed.append(spec["key"])
                data[spec["key"]] = {"key": spec["key"], "error": f"{type(e).__name__}: {e}"}
                print(f"  {spec['key']}: FAILED — {type(e).__name__}: {e}", flush=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(data, indent=1, sort_keys=True))
    print(f"models: {len(data)} entries ({n_new} re-read, {len(failed)} failed) -> {out_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

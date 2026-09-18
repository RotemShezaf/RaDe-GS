"""Quick dtype throughput/precision benchmark (plan_sphere_iso_f64_k4 D3).

Times full training steps (forward + backward + AdamW step) of the PRODUCTION
ring-4 model shape (embed 128, depth 4, heads 8, seq 1 CLS + 57, entry 5,
batch 512) in the three supported precision modes:

    f32/f32   float32 data + float32 model      (the historical default)
    f64/f32   float64 data + float32 model      (BOUNDARY-CAST mode)
    f64/f64   float64 data + float64 model      (FULL float64)

gipdeep GPUs (A40/A6000/L40S/3090) have 1/32-1/64 FP64:FP32 throughput, so
f64/f64 is expected to be several times slower — this benchmark quantifies it
so the train-config choice (compute_dtype) is informed, not guessed.

Also reports |pred_f32 - pred_f64| on identical weights as the numeric-
consistency sanity (should be ~1e-6, the f32 rounding scale).

Run on a GPU node:
    srun --nodelist=gipdeep10 --gres=gpu:1 --cpus-per-task=4 --time=00:20:00 \
      python scripts/sphere_mesh/iso_f64_k4/benchmark_dtype.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")

from models.GaussianPatchTransformer import create_gaussian_patch_transformer  # noqa: E402
from models.trainer import Trainer  # noqa: E402

SEQ = 57          # iso ring-4 model cap
ENTRY = 5         # xyz3 + geodesic_center + source_geo
PFEAT = 4


def make_model():
    return create_gaussian_patch_transformer(
        attributes=["xyz", "geodesic_center"], point_attributes=[],
        max_neighbors=SEQ, embed_dim=128, encoder_depth=4, num_heads=8,
        mlp_ratio=4.0, dropout=1e-4, attn_dropout=1e-4, drop_path_rate=1e-4,
        encoder_type="linear", pool="max",
        pos_encoding_type="geodesic_center", sort_by="geodesic",
        geo_center_mode="drop", geo_pe_scale=73.0)


def make_batch(bs, dtype, device, gen):
    nb = torch.rand((bs, SEQ, ENTRY), generator=gen).to(device=device, dtype=dtype)
    pf = torch.zeros((bs, PFEAT), device=device, dtype=dtype)
    tg = torch.rand((bs,), generator=gen).to(device=device, dtype=dtype)
    vm = torch.ones((bs, SEQ), dtype=torch.bool, device=device)
    return nb, pf, tg, vm


def bench_mode(name, data_dtype, model_dtype, device, bs, warmup, steps, seed=0):
    torch.manual_seed(seed)
    model = make_model()
    if model_dtype == torch.float64:
        model = model.double()
    tr = Trainer(model=model, device=device, loss_type="mse",
                 optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4))
    gen = torch.Generator().manual_seed(seed)
    batch = make_batch(bs, data_dtype, device, gen)
    for _ in range(warmup):
        tr.train_batch(*batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(steps):
        out = tr.train_batch(*batch)
    if device.type == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    sps = steps / dt
    print(f"  {name:8s}  {sps:8.2f} steps/s  ({1e3*dt/steps:7.2f} ms/step)  "
          f"loss {out['loss']:.6f}")
    return {"steps_per_s": sps, "ms_per_step": 1e3 * dt / steps,
            "loss": out["loss"]}


def numeric_consistency(device):
    """Same weights, f32 vs f64 forward: report max |diff| (expect ~1e-6)."""
    torch.manual_seed(0)
    m32 = make_model().to(device).eval()      # eval(): dropout OFF, else the
    m64 = make_model()                        # stochastic masks dominate the diff
    m64.load_state_dict({k: v for k, v in m32.state_dict().items()})
    m64 = m64.double().to(device).eval()
    gen = torch.Generator().manual_seed(1)
    nb, pf, tg, vm = make_batch(256, torch.float64, device, gen)
    with torch.no_grad():
        p32 = m32(nb.float(), pf.float(), vm).double()
        p64 = m64(nb, pf, vm)
    return float((p32 - p64).abs().max())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch_size", type=int, default=512)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--out", default=None, help="JSON report path")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_name = (torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu")
    print(f"device: {dev_name}  batch {args.batch_size}  "
          f"{args.warmup} warmup + {args.steps} timed steps")
    if device.type != "cuda":
        print("WARNING: no GPU visible — CPU numbers do not reflect the "
              "FP64:FP32 GPU throughput gap")

    res = {"device": dev_name, "batch_size": args.batch_size, "modes": {}}
    res["modes"]["f32/f32"] = bench_mode(
        "f32/f32", torch.float32, torch.float32, device,
        args.batch_size, args.warmup, args.steps)
    res["modes"]["f64/f32"] = bench_mode(
        "f64/f32", torch.float64, torch.float32, device,
        args.batch_size, args.warmup, args.steps)
    res["modes"]["f64/f64"] = bench_mode(
        "f64/f64", torch.float64, torch.float64, device,
        args.batch_size, args.warmup, args.steps)

    base = res["modes"]["f32/f32"]["steps_per_s"]
    for k, v in res["modes"].items():
        v["slowdown_vs_f32"] = base / v["steps_per_s"]
    res["max_abs_pred_diff_f32_vs_f64"] = numeric_consistency(device)

    print(f"\nslowdown vs f32/f32:  "
          f"f64/f32 = {res['modes']['f64/f32']['slowdown_vs_f32']:.2f}x   "
          f"f64/f64 = {res['modes']['f64/f64']['slowdown_vs_f32']:.2f}x")
    print(f"max |pred_f32 - pred_f64| (same weights): "
          f"{res['max_abs_pred_diff_f32_vs_f64']:.2e}")
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""One-step response of the h-embedding models to the FED mesh size. Patches: random rows of the
uniform hfmm dataset (all 16 levels, exact causal inputs, no dropout); for patches of level i
the embedded h is replaced by f * h_true. Prints the signed one-step error / h per level and f.
Usage: hemb_fed_h_response.py [N=4000] [comma-separated model-name filters]

Diagnostic of the h-embedding models (supervisor report, Section 6.3, point 5; 2026-12-22).
CPU only; run from the repository root in the geo_splat environment.
"""
import sys, math, yaml, torch, numpy as np
from pathlib import Path
import os
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
from DataSets.gaussian_dataset import CombinedGaussianPatchDataset
from models.const import build_transforms
from geodesic_propagation.utils.model_handler import ModelHandler
torch.manual_seed(0); np.random.seed(0)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
DCFG = "DataSets/configs/sphere/mesh_multilevel_iso_log_uniform_hfmm/combined_sphere_iso_log_mm_80_uniform_hfmm.yaml"
dc = yaml.safe_load(open(DCFG)); attrs = [a for a in dc["attributes"] if not a.startswith("_")]
tf = build_transforms([{"name": "GaussianPatchCanonicalRotate"}], attributes=attrs, mask_constant=dc.get("mask_constant", -10.0))
ds = CombinedGaussianPatchDataset(config=DCFG, attributes=attrs, ring=4, use_r1_min=True, transform=tf, lazy_loading=True)
idx = np.sort(np.random.choice(len(ds), N, replace=False))
items = [ds[int(i)] for i in idx]
nb = torch.stack([it[0] for it in items]); pf = torch.stack([it[1] for it in items])
tg = torch.stack([torch.as_tensor(it[2]).reshape(()) for it in items]); vm = torch.stack([it[3] for it in items])
print("shapes", nb.shape, pf.shape, tg.shape, vm.shape, nb.dtype)
# point features: xyz3, geodesic_center, fmm, h_local, h_rel
H_LOC, H_REL = 5, 6
h = pf[:, H_LOC].double(); s = h / pf[:, H_REL].double()          # s = label units -> mesh units
HMIN = 0.0465; lv = torch.round(torch.log(h / HMIN) / (0.5 * math.log(6800 / 4502))).long().clamp(0, 15) + 1
print("level counts:", torch.bincount(lv, minlength=17)[1:].tolist())
print("h per level (mean):", [round(float(h[lv == l].mean()), 4) for l in range(1, 17) if (lv == l).any()])
R = "checkpoints/sphere/"; C = "models/configs/sphere/"
MODELS = {
 "E1 hemb k4":   ("mesh_multilevel_iso_log_haber", "sphere_iso_log_mm_80_k4_hfmm_hemb_ring4"),
 "E1L hlin k4":  ("mesh_multilevel_iso_log_haber", "sphere_iso_log_mm_80_k4_hfmm_hlin_ring4"),
 "E1ft k4":      ("mesh_multilevel_iso_log_haber", "sphere_iso_log_mm_80_k4_hfmm_hemb_ft_ring4"),
 "E1 uniform":   ("mesh_multilevel_iso_log_haber", "sphere_iso_log_mm_80_uniform_hfmm_hemb_ring4"),
 "E2b k4f1 hemb":("mesh_multilevel_iso_log_plan",  "sphere_iso_log_mm_80_k4f1_hfmm_hemb_ring4"),
 "E2a k4f1 base (no h)":("mesh_multilevel_iso_log_plan",  "sphere_iso_log_mm_80_k4f1_hfmm_base_ring4"),
}
FAC = [1/8, 1/4, 1/2, 2**-0.5, 1.0, 2**0.5, 2.0, 4.0]
only = sys.argv[2].split(",") if len(sys.argv) > 2 else None
out = {}
J = {"n_patches": N, "factors": FAC, "models": {}}
for name, (grp, run) in MODELS.items():
    if only and not any(o in name for o in only): continue
    mh = ModelHandler(model_path=R+grp+"/"+run+"/best_model.pth", device="cpu",
                      train_config_path=C+grp+"/combined_"+run+".yaml")
    m = mh.model.eval(); dt = next(m.parameters()).dtype
    has_h = getattr(m, "h_embed", None) is not None
    res = {}
    tokn = {}
    hk = m.neighbor_encoder.register_forward_hook(lambda mod, i, o: tokn.__setitem__("nb", o.detach()))
    with torch.no_grad():
        m(nb[:1000].to(dt), pf[:1000].to(dt), vm[:1000])
        tn = tokn["nb"].norm(dim=-1)
        if tn.shape == vm[:1000].shape:
            # NOTE: the model sorts neighbours internally; the norm statistics over all rows are order-free
            print(f"  neighbour-token norm: mean {float(tn.mean()):.2f} (p5 {float(tn.quantile(0.05)):.2f}, p95 {float(tn.quantile(0.95)):.2f}); ||cls|| {float(m.cls_token.norm()):.2f}", end="")
        if has_h:
            e = m.h_embed(pf[:1000, H_LOC].to(dt)); print(f"; ||e(h)|| mean {float(e.norm(dim=-1).mean()):.2f} (min {float(e.norm(dim=-1).min()):.2f}, max {float(e.norm(dim=-1).max()):.2f})")
        else: print()
    hk.remove()
    J["models"][name] = dict(token_norm_mean=float(tn.mean()), cls_norm=float(m.cls_token.norm()),
                             e_norm_mean=(float(e.norm(dim=-1).mean()) if has_h else None), levels={})
    with torch.no_grad():
        for f in (FAC if has_h else [1.0]):
            p2 = pf.clone(); p2[:, H_LOC] = pf[:, H_LOC] * f
            pr = torch.cat([m(nb[i:i+1000].to(dt), p2[i:i+1000].to(dt), vm[i:i+1000]).reshape(-1).double()
                            for i in range(0, N, 1000)])
            res[f] = ((pr - tg.double()) * s)            # signed one-step error, mesh units
    out[name] = res
    print(f"\n=== {name}: one-step signed error / h  (mean over patches of the level; x1e-4).  MAE/h at the true h in the last column")
    print("  level  h_true   " + "".join(f"h x{f:<6.3g}" for f in res) + "   MAE/h @ true")
    for l in range(1, 17):
        k = lv == l
        if k.sum() < 20: continue
        row = "".join(f"{float((res[f][k] / h[k]).mean()) * 1e4:+9.2f}" for f in res)
        print(f"  {l:3d}   {float(h[k].mean()):.4f}  {row}     {float((res[1.0][k].abs() / h[k]).mean()) * 1e4:7.2f}")
        J["models"][name]["levels"][str(l)] = dict(
            h=float(h[k].mean()), n=int(k.sum()), mae_over_h=float((res[1.0][k].abs() / h[k]).mean()),
            bias_over_h={f"{f:.6g}": float((res[f][k] / h[k]).mean()) for f in res})
import json
OUT = ROOT / "report_presentation/experiments_report_2026-11-24/analysis/hemb_fed_h.json"
OUT.write_text(json.dumps(J, indent=1)); print("wrote", OUT)

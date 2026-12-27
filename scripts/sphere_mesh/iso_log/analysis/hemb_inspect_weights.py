#!/usr/bin/env python3
"""Trained weights of the h-embedding: sizes, regime of the hidden layer, and the vector e(h)
inside and below the trained range (rank, affinity in ln h, distance from e(h_min)).

Diagnostic of the h-embedding models (supervisor report, Section 6.3, point 5; 2026-12-22).
CPU only; run from the repository root in the geo_splat environment.
"""
import sys, math, torch, numpy as np
torch.set_printoptions(precision=4, linewidth=200)
R = "checkpoints/sphere/"
CK = {
 "E1 k4 hemb":      R+"mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_k4_hfmm_hemb_ring4/best_model.pth",
 "E1L k4 hlin":     R+"mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_k4_hfmm_hlin_ring4/best_model.pth",
 "E1ft k4":         R+"mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_k4_hfmm_hemb_ft_ring4/best_model.pth",
 "E1 uniform":      R+"mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_uniform_hfmm_hemb_ring4/best_model.pth",
 "E1ft uniform":    R+"mesh_multilevel_iso_log_haber/sphere_iso_log_mm_80_uniform_hfmm_hemb_ft_ring4/best_model.pth",
 "E2b k4f1 hemb":   R+"mesh_multilevel_iso_log_plan/sphere_iso_log_mm_80_k4f1_hfmm_hemb_ring4/best_model.pth",
}
HMIN = 0.0465
def feats(h, omega, mode):
    h = h.reshape(-1,1)
    if mode == "linear": return h
    x = torch.log(h)
    a = x*omega.unsqueeze(0)
    return torch.cat([(x+1.5)/1.5, torch.sin(a), torch.cos(a)], 1)
JS = {}
for name, p in CK.items():
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck.get("model_state_dict", ck.get("state_dict", ck))
    if name.startswith("E1 k4"):
        print("ckpt keys:", [k for k in ck.keys()][:12])
        print("epoch:", ck.get("epoch"), "best:", {k:v for k,v in ck.items() if "best" in k or "val" in k and not hasattr(v,'keys')})
        print("h_embed keys:", [(k, tuple(v.shape)) for k,v in sd.items() if k.startswith("h_embed")])
        print("other first keys:", [(k, tuple(v.shape)) for k,v in sd.items() if not k.startswith("h_embed")][:8])
    W1, b1 = sd["h_embed.mlp.0.weight"].double(), sd["h_embed.mlp.0.bias"].double()
    W2, b2 = sd["h_embed.mlp.2.weight"].double(), sd["h_embed.mlp.2.bias"].double()
    omega = sd["h_embed.omega"].double()
    mode = "linear" if W1.shape[1]==1 else "sin"
    print(f"\n=== {name}  (epoch {ck.get('epoch')})  mode={mode}")
    print(f"  W1 std {W1.std():.4f} (init 0.02)  |b1| mean {b1.abs().mean():.4f}   W2 std {W2.std():.4f} (init 0)  |b2| mean {b2.abs().mean():.4f}  ||b2|| {b2.norm():.3f}")
    if mode=="sin":
        print("  W1 column norms (raw, sin x8, cos x8):", np.round(W1.norm(dim=0).numpy(),3))
    cls = sd.get("cls_token")
    if cls is not None: print(f"  ||cls_token|| {cls.norm():.3f}")
    hs = HMIN*torch.tensor([2.0**k for k in (6.5, 5,4,3,2.5,2,1.5,1,0.5,0,-1,-2,-3,-4)], dtype=torch.double)
    f = feats(hs, omega, mode)
    pre = f@W1.T + b1
    hid = torch.nn.functional.silu(pre)
    e = hid@W2.T + b2
    e0 = e[9]  # at h_min
    print("  h/hmin   ln h   |pre| mean  max|pre|  ||e||   ||e-e(hmin)||  cos(e,e(hmin))")
    for i,h in enumerate(hs):
        print(f"  {h/HMIN:7.3f} {math.log(h):6.2f}  {pre[i].abs().mean():8.3f} {pre[i].abs().max():8.3f} {e[i].norm():7.3f}  {(e[i]-e0).norm():8.3f}   {torch.nn.functional.cosine_similarity(e[i],e0,dim=0):.4f}")
    # effective dimension of e(h) over trained range vs extrapolated
    grid = torch.exp(torch.linspace(math.log(HMIN/16), math.log(HMIN*2**6.5), 400, dtype=torch.double))
    E = torch.nn.functional.silu(feats(grid, omega, mode)@W1.T+b1)@W2.T+b2
    Ec = E-E.mean(0)
    s = torch.linalg.svdvals(Ec); print("  singular-value share of e(h) curve (top 4):", np.round((s**2/(s**2).sum())[:4].numpy(),4))
    # linearity of e in ln h: fit affine in ln h on the trained k4 range, check extrapolation
    tr = (grid>=HMIN)&(grid<=HMIN*2.8)
    X = torch.stack([torch.ones_like(grid), torch.log(grid)],1)
    coef = torch.linalg.lstsq(X[tr], E[tr]).solution
    res_in = (X[tr]@coef-E[tr]).norm()/ (E[tr]-E[tr].mean(0)).norm()
    lo = grid<HMIN
    res_out = (X[lo]@coef-E[lo]).norm()/ (E[lo]-E[tr].mean(0)).norm()
    print(f"  affine-in-ln(h) fit of e(h) on [hmin, 2.8 hmin]: rel. residual in-range {res_in:.3f}; the same line extrapolated below hmin: rel. residual {res_out:.3f}")
    JS[name] = dict(epoch=int(ck.get("epoch", -1)), mode=mode, W1_std=float(W1.std()), W2_std=float(W2.std()),
                    b2_norm=float(b2.norm()), cls_norm=float(cls.norm()) if cls is not None else None,
                    pre_abs_max_k4_range=float(pre[6:10].abs().max()), pre_abs_mean_k4_range=float(pre[6:10].abs().mean()),
                    rank1_share=float((s**2 / (s**2).sum())[0]), affine_resid_k4_range=float(res_in),
                    e_norm_hmin=float(e[9].norm()), d_e_span_k4=float((e[6] - e[9]).norm()),
                    d_e_half=float((e[10] - e[9]).norm()), d_e_quarter=float((e[11] - e[9]).norm()),
                    d_e_eighth=float((e[12] - e[9]).norm()))
import json
from pathlib import Path
OUT = Path(__file__).resolve().parents[4] / "report_presentation/experiments_report_2026-11-24/analysis/hemb_weights.json"
OUT.write_text(json.dumps(JS, indent=1)); print("wrote", OUT)

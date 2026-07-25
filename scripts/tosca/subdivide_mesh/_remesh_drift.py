"""_remesh_drift.py — Hausdorff drift of the remeshed L0 from the original butterfly L0
(cascade_ladder_rf_v2 Phase-3 analysis). Reads each experiment shape's remeshed L0
(level_0/mesh.ply) vs its saved butterfly L0 (level_0/mesh.orig.ply) and reports the
two-sided Hausdorff (% bbox-diag)."""
import sys, glob, json
sys.path.insert(0, "/home/rotem.shezaf/RaDe-GS")
import numpy as np, trimesh
from GenerateData.tosca_mesh.project_levels_onto_L0 import L0Projector

ROOT = "TrainData/TOSCA/mesh_multilevel_v2_exp_rem"
OUT = "TrainData/TOSCA/mesh_multilevel_v2_exp_rem/_remesh_drift.json"
SHAPES = ["cat0", "victoria0", "centaur0", "horse0", "shark0", "david3"]


def sample_faces(V, F, n=60000, seed=0):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(F), min(n, len(F)), replace=False)
    Fs = F[idx]; b = rng.random((len(Fs), 2)); flip = b.sum(1) > 1; b[flip] = 1 - b[flip]
    w = np.c_[b, 1 - b.sum(1)]; return (w[:, :, None] * V[Fs]).sum(1)


out = []
for sh in SHAPES:
    l0 = glob.glob(f"{ROOT}/{sh}/level_0_v*")[0]
    mr = trimesh.load(f"{l0}/mesh.ply", process=False)
    mb = trimesh.load(f"{l0}/mesh.orig.ply", process=False)
    Vr = np.asarray(mr.vertices, np.float64); Fr = np.asarray(mr.faces, np.int64)
    Vb = np.asarray(mb.vertices, np.float64); Fb = np.asarray(mb.faces, np.int64)
    diag = float(np.linalg.norm(Vb.max(0) - Vb.min(0)))
    pB = L0Projector(Vb, Fb, verbose=False)
    pR = L0Projector(Vr, Fr, verbose=False)
    _, dRB, _ = pB.project(sample_faces(Vr, Fr))   # remesh pts -> butterfly surface
    _, dBR, _ = pR.project(sample_faces(Vb, Fb))   # butterfly pts -> remesh surface
    r = {"shape": sh, "Vb": int(len(Vb)), "Vr": int(len(Vr)),
         "rem_to_but_max_pct": float(dRB.max() / diag * 100),
         "rem_to_but_mean_pct": float(dRB.mean() / diag * 100),
         "but_to_rem_max_pct": float(dBR.max() / diag * 100),
         "but_to_rem_mean_pct": float(dBR.mean() / diag * 100),
         "hausdorff_pct": float(max(dRB.max(), dBR.max()) / diag * 100)}
    out.append(r)
    print(f"{sh:10s} Vbut={len(Vb):>9,} Vrem={len(Vr):>9,} | rem->but max={r['rem_to_but_max_pct']:.4f}% "
          f"mean={r['rem_to_but_mean_pct']:.4f}% | but->rem max={r['but_to_rem_max_pct']:.4f}% | "
          f"HAUSDORFF={r['hausdorff_pct']:.4f}% bbox", flush=True)
json.dump(out, open(OUT, "w"), indent=1)
print(f"[wrote] {OUT}", flush=True)

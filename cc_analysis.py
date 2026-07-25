import numpy as np
from scipy.spatial import cKDTree
from GenerateData.utils.load_utils import load_gaussian_data_cpu
from pathlib import Path

rec = np.load('/tmp/recon_cc.npz')
recon_verts = rec['recon_verts']; labels = rec['labels']
g = load_gaussian_data_cpu(Path('TrainData/Polynomial/SyntheticColmapData/blue_texture/HyperbolicParaboloid/level_04/light_0/output'), iteration=None, load_sh_features=False)
positions = g.get_xyz()
tree = cKDTree(recon_verts)
d, nearest = tree.query(positions, k=1)
gaussian_label = labels[nearest]

ug, cg = np.unique(gaussian_label, return_counts=True)
size_per_label = dict(zip(ug, cg))
g_cc_size = np.array([size_per_label[l] for l in gaussian_label])

fm_fp = 'geodesic_propagation/eval_propagation_debug/full_stack_38k/new_dataset_1_source/combined_polynomial_ring3/blue_texture/HyperbolicParaboloid/level_04/light_0/propagation_debug.npz'
fm = np.load(fm_fp, allow_pickle=True)
fm_d = fm['distances']; gt_d = fm['gt_dists']; visited = fm['visited_mask']
mask = visited & np.isfinite(fm_d) & np.isfinite(gt_d) & (gt_d > 0)
e = fm_d - gt_d

print('Gaussian-to-recon-vert distance: q50/q90/q95/q99 =', np.percentile(d, [50, 90, 95, 99]))

print()
print('=== Bias vs Gaussian CC size ===')
for lo, hi in [(1, 1), (2, 50), (51, 500), (501, 5000), (5001, int(1e9))]:
    b = mask & (g_cc_size >= lo) & (g_cc_size <= hi)
    if b.sum() == 0: continue
    print(f'  CC size {lo:>5d}-{hi:>6d}:  N={int(b.sum()):6d}  MAE={np.abs(e[b]).mean():.6f}  bias={e[b].mean():+.6f}')

print()
print('=== Bias vs distance from recon mesh (off-mesh proxy) ===')
for lo, hi in [(0.0, 0.001), (0.001, 0.005), (0.005, 0.01), (0.01, 0.05), (0.05, 1.0)]:
    b = mask & (d >= lo) & (d < hi)
    if b.sum() == 0: continue
    print(f'  Gauss-recon dist {lo:.3f}-{hi:.3f}:  N={int(b.sum()):6d}  MAE={np.abs(e[b]).mean():.6f}  bias={e[b].mean():+.6f}')

print()
print('=== Per-GT-bin: bias by CC size ===')
print(f'{"GT_lo":>5}{"GT_hi":>6}  {"sml_N":>5} {"sml_bias":>10}  {"med_N":>5} {"med_bias":>10}  {"lrg_N":>5} {"lrg_bias":>10}')
edges = np.linspace(0, 2.0, 11)
for i in range(10):
    lo, hi = edges[i], edges[i+1]
    b = mask & (gt_d>=lo) & (gt_d<hi) if i < 9 else mask & (gt_d>=lo) & (gt_d<=hi)
    if b.sum() == 0: continue
    bs = b & (g_cc_size < 100)
    bm = b & (g_cc_size >= 100) & (g_cc_size < 5000)
    bl = b & (g_cc_size >= 5000)
    bsb = e[bs].mean() if bs.sum()>0 else float('nan')
    bmb = e[bm].mean() if bm.sum()>0 else float('nan')
    blb = e[bl].mean() if bl.sum()>0 else float('nan')
    print(f'{lo:5.2f}{hi:6.2f}  {int(bs.sum()):5d} {bsb:+10.6f}  {int(bm.sum()):5d} {bmb:+10.6f}  {int(bl.sum()):5d} {blb:+10.6f}')

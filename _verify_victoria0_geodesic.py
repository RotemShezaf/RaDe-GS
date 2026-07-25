"""Verify the new victoria0/u15 gt_geodesic.npz from the protected mesh."""
import numpy as np
from pathlib import Path

base = Path("TrainData/TOSCA/SyntheticColmapData/ncc_3d_texture/victoria0/high_res_subdivide_butterfly_3/light_0/sweep_u15/geodesic_distance")
new = np.load(base / "gt_geodesic.npz", allow_pickle=True)
old = np.load(base / "gt_geodesic.npz.bak_pre_protected", allow_pickle=True)

print("=== NEW (1 source, protected coarse mesh) ===")
for k in new.files:
    a = new[k]
    print(f"  {k}: shape={a.shape}  dtype={a.dtype}")
print()
print("=== OLD (64 sources, original mesh) ===")
for k in old.files:
    a = old[k]
    print(f"  {k}: shape={a.shape}  dtype={a.dtype}")

# Inspect new distances
gd = new['geodesic_distances']  # (1, 102112)
print(f"\nNEW geodesic distances shape: {gd.shape}")
print(f"  #inf: {np.isinf(gd).sum()} (expected ~36 for non-main-comp gaussians)")
finite = gd[np.isfinite(gd)]
print(f"  finite stats: min={finite.min():.4f} max={finite.max():.4f} "
      f"mean={finite.mean():.4f} median={np.median(finite):.4f}")

# Source identity
new_src_gidx = new['source_gaussian_indices']
old_src_gidx = old['source_gaussian_indices']
print(f"\nNEW source gaussian idx: {new_src_gidx}")
print(f"OLD source gaussian idxs (first 5): {old_src_gidx[:5]} ... (total {len(old_src_gidx)})")

# Is the new source in the old source list? If so, we can compare directly
if new_src_gidx[0] in old_src_gidx:
    old_pos = np.where(old_src_gidx == new_src_gidx[0])[0][0]
    print(f"\n*** New source {new_src_gidx[0]} is OLD source index {old_pos} → compare ***")
    new_d = gd[0]
    old_d = old['geodesic_distances'][old_pos]
    both_finite = np.isfinite(new_d) & np.isfinite(old_d)
    diff = np.abs(new_d[both_finite] - old_d[both_finite])
    rel = diff / np.maximum(old_d[both_finite], 1e-9)
    print(f"  #both_finite = {both_finite.sum()}/{len(new_d)}")
    print(f"  abs diff: max={diff.max():.4e}  median={np.median(diff):.4e}  mean={diff.mean():.4e}")
    print(f"  rel diff: max={rel.max():.4e}  median={np.median(rel):.4e}  mean={rel.mean():.4e}")
else:
    print(f"\nNew source {new_src_gidx[0]} not in old source list — can't compare directly.")
    # But can compare statistics
    old_d_for_src0 = old['geodesic_distances'][0]
    print(f"OLD source 0 distance stats (for reference): "
          f"finite max={old_d_for_src0[np.isfinite(old_d_for_src0)].max():.4f}, "
          f"mean={old_d_for_src0[np.isfinite(old_d_for_src0)].mean():.4f}")

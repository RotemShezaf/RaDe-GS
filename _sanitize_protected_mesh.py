"""Sanitize already-saved protected meshes by dropping degenerate faces
(repeated vertex indices, zero area). Same logic as the patched
protected_remesh_embedded.py. Updates both the .npz and the .ply, and
rebuilds the main_component_vertex_mask afterwards.
"""
import sys
import time
from pathlib import Path
import numpy as np
import trimesh


def sanitize_dir(d: Path):
    npz_p = d / "geodesic_mesh_data.npz"
    ply_p = d / "geodesic_mesh.ply"
    print(f"\n=== {d} ===")
    z = np.load(npz_p, allow_pickle=True)
    V = np.asarray(z["vertices"], dtype=np.float64)
    F = np.asarray(z["faces"], dtype=np.int64)
    gi = np.asarray(z["gaussian_vertex_indices"], dtype=np.int64)
    print(f"  before: V={len(V):,} F={len(F):,} gauss={len(gi):,}")

    dup = (F[:, 0] == F[:, 1]) | (F[:, 1] == F[:, 2]) | (F[:, 0] == F[:, 2])
    p0, p1, p2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    zero = area <= 0.0
    bad = dup | zero
    n_dup = int(dup.sum())
    n_zero = int(zero.sum())
    n_bad = int(bad.sum())
    print(f"  dup-idx={n_dup}  zero-area={n_zero}  bad-total={n_bad}")
    if n_bad == 0:
        print("  nothing to do.")
        return

    F2 = F[~bad]
    # Rebuild main component mask
    t0 = time.time()
    m = trimesh.Trimesh(vertices=V, faces=F2, process=False)
    comps = trimesh.graph.connected_components(m.edges_unique)
    main = max(comps, key=len)
    mask = np.zeros(len(V), dtype=bool)
    mask[main] = True
    print(f"  main_comp rebuilt in {time.time()-t0:.1f}s: {int(mask.sum()):,}/{len(V):,}")

    # Verify gaussians still in main component
    gauss_in_main = int(mask[gi].sum())
    print(f"  gaussians in main comp: {gauss_in_main}/{len(gi)} "
          f"(was {int(np.asarray(z['main_component_vertex_mask'])[gi].sum())})")

    # Save backups
    bak_npz = npz_p.with_suffix(".npz.bak_pre_sanitize")
    bak_ply = ply_p.with_suffix(".ply.bak_pre_sanitize")
    if not bak_npz.exists():
        npz_p.rename(bak_npz)
        ply_p.rename(bak_ply)
        print(f"  backed up → {bak_npz.name}, {bak_ply.name}")

    np.savez_compressed(
        npz_p,
        vertices=V.astype(np.float64),
        faces=F2.astype(np.int32),
        gaussian_vertex_indices=gi,
        main_component_vertex_mask=mask,
    )
    trimesh.Trimesh(vertices=V, faces=F2, process=False).export(ply_p)
    print(f"  saved sanitized: V={len(V):,} F={len(F2):,}")


if __name__ == "__main__":
    for path in sys.argv[1:]:
        sanitize_dir(Path(path))

"""DIAGNOSTIC wrapper around run_eval_propagation.py (nothing in geodesic_propagation/ is edited): make the random padding of every patch a function of the patch
itself (sphere vertex id of the point + number of visited neighbours), so that a cap and
its sphere draw the SAME padding for the same patch. Any remaining difference between the
two runs is then an effect of the cap border alone.

    python _eval_patch_seeded_padding.py <cap_map.npz | none> <run_eval_propagation.py arguments ...>
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))
map_path = sys.argv[1]; sys.argv = ["run_eval_propagation.py"] + sys.argv[2:]
c2f = np.load(map_path)["cap_to_full"] if map_path != "none" else None
import geodesic_propagation.input_builder as ib
_orig = ib.GaussianInputBuilder.build_input
def _patched(self, point_idx, all_neighbor_indices, neighbor_distances, ring1_neighbor_indices=None,
             visited_mask=None, visited_set=None, estimated_distance=None):
    an = np.asarray(all_neighbor_indices)
    nvis = int(visited_mask[an].sum()) if visited_mask is not None else sum(int(i in visited_set) for i in an)
    full_id = int(c2f[point_idx]) if c2f is not None else int(point_idx)
    np.random.seed((full_id * 1000003 + nvis) % (2 ** 32))
    return _orig(self, point_idx, all_neighbor_indices, neighbor_distances, ring1_neighbor_indices,
                 visited_mask, visited_set, estimated_distance)
ib.GaussianInputBuilder.build_input = _patched
import geodesic_propagation.run_eval_propagation as rep
rep.main()

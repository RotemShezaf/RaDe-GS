"""DIAGNOSTIC wrapper around run_eval_propagation.py (nothing in geodesic_propagation/ is edited): same mesh, same source, but the global numpy RNG is re-seeded just
before the first model input is built, so only the random padding rows of the patches
(training_patches_helpers.py: np.random.choice duplicates) differ between runs.

    python _eval_reseeded_padding.py <seed> <run_eval_propagation.py arguments ...>
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[4]; sys.path.insert(0, str(ROOT))
seed = int(sys.argv[1]); sys.argv = ["run_eval_propagation.py"] + sys.argv[2:]
import geodesic_propagation.input_builder as ib
_orig = ib.GaussianInputBuilder.build_input
state = {"done": False}
def _patched(self, *a, **k):
    if not state["done"]:
        np.random.seed(seed); state["done"] = True
        print(f"    [reseed] numpy global RNG re-seeded with {seed} before the first patch", flush=True)
    return _orig(self, *a, **k)
ib.GaussianInputBuilder.build_input = _patched
import geodesic_propagation.run_eval_propagation as rep
rep.main()

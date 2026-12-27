#!/usr/bin/env python3
"""DIAGNOSTIC wrapper (check_cap_inference.py --norm_factor): run
geodesic_propagation/run_eval_propagation.py with the Stage-1 normalization factor of the
mesh track FORCED to a given value instead of the mean over the vertices of the evaluated
mesh. Nothing in geodesic_propagation/ is edited; the override is applied in this process.

    python _eval_with_norm_factor.py <factor> <run_eval_propagation.py arguments ...>
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
factor = float(sys.argv[1])
sys.argv = ["run_eval_propagation.py"] + sys.argv[2:]

import geodesic_propagation.input_builder as ib          # noqa: E402

_orig = ib.GaussianInputBuilder._compute_mesh_neighborhoods


def _patched(self):
    _orig(self)
    print(f"    [norm_factor override] {self.normalization_factor!r} -> {factor!r}", flush=True)
    self.normalization_factor = factor


ib.GaussianInputBuilder._compute_mesh_neighborhoods = _patched

import geodesic_propagation.run_eval_propagation as rep   # noqa: E402

rep.main()

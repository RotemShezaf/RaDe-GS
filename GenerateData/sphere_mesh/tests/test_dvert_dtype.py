"""dvert float64 storage + in-place f32->f64 upgrade (2026-07-31).

plan_sphere_iso_f64_k4_2026-07-31 D2: the analytic GT is always computed in
float64; the ``dvert_dtype`` option controls STORAGE (default float32 =
byte-identical historical behavior), and ``upgrade_dvert_f64.py`` recomputes
float64 dvert in place from the float64 mesh + the same source indices.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

from GenerateData.sphere_mesh import sphere_mesh_lib as sml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "scripts/sphere_mesh/iso"))
from upgrade_dvert_f64 import upgrade_level  # noqa: E402

TINY = (200, 100)
NSRC = 16


def _build(root, dvert_dtype):
    sml.build_shape(0, root, targets=TINY, num_sources=NSRC,
                    base_mode="iso_force_rand", iso_iters=60,
                    dvert_dtype=dvert_dtype, verbose=False)
    return sorted((root / "sphere0").glob("level_*_v*"),
                  key=lambda p: int(p.name.split("_")[1]))


def test_default_dvert_is_float32(tmp_path):
    levels = _build(tmp_path / "f32", "float32")
    for lv in levels:
        with np.load(lv / "gt_geodesic.npz") as z:
            assert z["dvert"].dtype == np.float32


def test_dvert_dtype_float64_storage_and_values(tmp_path):
    """float64 storage; identical geometry; values equal to the analytic
    formula recomputed from the saved float64 mesh (machine exact)."""
    import trimesh
    lv32 = _build(tmp_path / "f32", "float32")
    lv64 = _build(tmp_path / "f64", "float64")
    for a, b in zip(lv32, lv64):
        assert a.name == b.name          # geometry identical (same seeds)
        with np.load(a / "gt_geodesic.npz") as za, \
                np.load(b / "gt_geodesic.npz") as zb:
            d32, d64 = za["dvert"], zb["dvert"]
            assert d64.dtype == np.float64
            assert np.array_equal(za["source_vertex_indices"],
                                  zb["source_vertex_indices"])
            # f32 file is exactly the f32 rounding of the f64 one
            assert np.array_equal(d64.astype(np.float32), d32)
            # recompute from the saved float64 mesh -> bit-identical
            V = np.asarray(trimesh.load(str(b / "mesh.ply"),
                                        process=False).vertices, np.float64)
            src = zb["source_vertex_indices"]
            ref = sml.analytic_geodesic(V[src], V, out_dtype=np.float64)
            ref[np.arange(len(src)), src] = 0.0
            assert np.array_equal(d64, ref)
            assert np.isfinite(d64).all()


def test_upgrade_level_f32_to_f64(tmp_path):
    levels = _build(tmp_path / "up", "float32")
    lv = levels[0]
    r = upgrade_level(lv, tol=2e-7, dry_run=False)
    assert r["status"] == "upgraded"
    assert r["max_f32_diff"] == 0.0      # same formula, same math -> exact
    with np.load(lv / "gt_geodesic.npz") as z:
        assert z["dvert"].dtype == np.float64
        # other keys preserved
        for k in ("source_vertex_indices", "source_positions",
                  "source_level0_indices", "all_source_level0_indices"):
            assert k in z.files
    # resumable: second run is a no-op
    assert upgrade_level(lv, tol=2e-7, dry_run=False)["status"] == "already_f64"


def test_upgrade_refuses_on_mismatch(tmp_path):
    """A dvert that does not match the analytic recompute must NOT be
    overwritten (suspicious-data policy)."""
    levels = _build(tmp_path / "bad", "float32")
    lv = levels[0]
    npz = lv / "gt_geodesic.npz"
    with np.load(npz) as z:
        data = {k: z[k] for k in z.files}
    data["dvert"] = data["dvert"] + 0.01          # corrupt
    np.savez(npz, **data)
    r = upgrade_level(lv, tol=2e-7, dry_run=False)
    assert r["status"] == "MISMATCH"
    with np.load(npz) as z:
        assert z["dvert"].dtype == np.float32     # untouched

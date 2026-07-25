"""sphere_iso proportional patch allocation tests (Q46c: allocation math)."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[3]
                       / "scripts/sphere_mesh/iso"))
from compute_proportional_iters import allocate, scan_levels  # noqa: E402

LADDER = (435200, 217600, 108800, 54400, 27200, 13600, 6800, 3400,
          1700, 850, 425, 212)


def _counts(n_shapes=80):
    return {f"sphere{i}/level_{j+1}_v{t}": t
            for i in range(n_shapes) for j, t in enumerate(LADDER)}


def test_exact_total():
    iters = allocate(_counts(), 8_000_000, 20)
    assert sum(iters.values()) * 20 == 8_000_000


def test_proportionality():
    iters = allocate(_counts(), 8_000_000, 20)
    # doubling ladder => iteration counts halve (within rounding of 1)
    per = [iters[f"sphere0/level_{j+1}_v{t}"] for j, t in enumerate(LADDER)]
    for a, b in zip(per, per[1:]):
        assert abs(a - 2 * b) <= 2
    assert per[-1] >= 1  # coarsest level still gets sampled (no 0 with 8M)


def test_no_floor():
    # tiny budget -> coarsest rounds to 0 (Q31: pure proportionality)
    iters = allocate(_counts(), 40_000, 20)
    assert iters["sphere0/level_12_v212"] == 0


def test_scan_levels(tmp_path):
    for tag, v in list(_counts(n_shapes=2).items()):
        d = tmp_path / tag
        d.mkdir(parents=True)
        (d / "gt_geodesic.npz").touch()
    (tmp_path / "sphere0/level_99_incomplete").mkdir()  # no npz -> ignored
    counts = scan_levels(tmp_path)
    assert len(counts) == 24
    assert counts["sphere1/level_12_v212"] == 212

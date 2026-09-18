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


# ---------------------------------------------------------------- power=k (2026-07-31)

LADDER16 = LADDER + (108, 54, 27, 14)


def _counts16(n_shapes=80):
    return {f"sphere{i}/level_{j+1}_v{t}": t
            for i in range(n_shapes) for j, t in enumerate(LADDER16)}


def test_power1_is_default_identical():
    """power=1.0 must reproduce the shipped k=1 allocation bit-for-bit."""
    base = allocate(_counts(), 8_000_000, 20)
    p1 = allocate(_counts(), 8_000_000, 20, power=1.0)
    assert base == p1


def test_power4_shares():
    """V^4 with doubling levels: adjacent-level ratio 16; level_1 takes
    15/16 = 93.75% of the budget; levels >= 5 round to 0 iterations."""
    iters = allocate(_counts16(), 8_000_000, 20, power=4.0)
    per = [iters[f"sphere0/level_{j+1}_v{t}"] for j, t in enumerate(LADDER16)]
    # analytic share of level_1 within one shape: 16^0 / sum(16^-i) ~ 0.9375
    total_examples = sum(iters.values()) * 20
    l1_examples = sum(iters[f"sphere{i}/level_1_v435200"] for i in range(80)) * 20
    assert l1_examples / total_examples == pytest.approx(0.9375, abs=0.002)
    # adjacent ratio ~16 where counts are big enough for rounding not to bite
    assert per[0] / per[1] == pytest.approx(16.0, rel=0.01)
    # D1: no floor -> everything from level_5 down is exactly 0
    assert all(p == 0 for p in per[4:])
    assert per[3] >= 1  # level_4 still gets ~1 iteration


def test_power4_total_close_to_budget():
    iters = allocate(_counts16(), 8_000_000, 20, power=4.0)
    realized = sum(iters.values()) * 20
    assert abs(realized - 8_000_000) / 8_000_000 < 0.001


def test_scan_levels_ranges(tmp_path):
    """shapes_range/levels_range fence out eval shapes + extra levels (D5)."""
    for i in (0, 1, 80, 99):
        for j, t in enumerate((3400, 1700, 850)):
            d = tmp_path / f"sphere{i}/level_{j+1}_v{t}"
            d.mkdir(parents=True)
            (d / "gt_geodesic.npz").touch()
    counts = scan_levels(tmp_path, shapes_range=(0, 79), levels_range=(1, 2))
    assert set(counts) == {"sphere0/level_1_v3400", "sphere0/level_2_v1700",
                           "sphere1/level_1_v3400", "sphere1/level_2_v1700"}


# ------------------------------------------- num_sources-aware eff-tpi (2026-08-05)

from compute_proportional_iters import effective_targets_per_iter  # noqa: E402

# sphere_iso_log ladder (plan_sphere_iso_log16_2026-08-04): 16 log-spaced
# levels, 6800 -> 14, ratio ~1.510.
LOG_LADDER = (6800, 4502, 2981, 1973, 1306, 865, 573, 379, 251, 166,
              110, 73, 48, 32, 21, 14)


def _counts_log(n_shapes=80):
    return {f"sphere{i}/level_{j+1}_v{t}": t
            for i in range(n_shapes) for j, t in enumerate(LOG_LADDER)}


def test_eff_tpi_none_is_flat():
    eff = effective_targets_per_iter(_counts_log(1), 20, None)
    assert set(eff.values()) == {20}


def test_eff_tpi_caps_tiny_levels():
    """min(tpi, V - num_sources): only levels with V - ns < tpi shrink."""
    eff = effective_targets_per_iter(_counts_log(1), 20, 1)
    assert eff["sphere0/level_16_v14"] == 13    # 14 - 1 source
    assert eff["sphere0/level_15_v21"] == 20    # 21 - 1 = 20 -> uncapped
    assert eff["sphere0/level_1_v6800"] == 20


def test_num_sources_none_is_legacy_identical():
    base = allocate(_counts16(), 8_000_000, 20, power=4.0)
    ns_none = allocate(_counts16(), 8_000_000, 20, power=4.0, num_sources=None)
    assert base == ns_none


def test_num_sources_no_change_when_levels_big():
    """With every V - ns >= tpi the correction is a no-op (old iso ladder)."""
    base = allocate(_counts(), 8_000_000, 20)
    corr = allocate(_counts(), 8_000_000, 20, num_sources=4)
    assert base == corr


def test_num_sources_tiny_level_hits_allocation():
    """Uniform (power=0) with num_sources=1: level_16 (13 examples/iter)
    gets ~tpi/13 MORE iterations so its realized examples match the equal
    per-cell share like every other level."""
    counts = _counts_log(80)
    iters = allocate(counts, 8_000_000, 20, power=0.0, num_sources=1)
    eff = effective_targets_per_iter(counts, 20, 1)
    share = 8_000_000 / len(counts)                       # 6250/cell
    ex16 = iters["sphere0/level_16_v14"] * eff["sphere0/level_16_v14"]
    ex1 = iters["sphere0/level_1_v6800"] * eff["sphere0/level_1_v6800"]
    assert ex16 == pytest.approx(share, rel=0.005)
    assert ex1 == pytest.approx(share, rel=0.005)
    # uniform is the rounding worst case: EVERY cell is 312.5 iters and
    # banker's-rounds down to 312, so the drift is systematic (-0.15%),
    # unlike proportional allocations where rounding errors cancel.
    realized = sum(iters[t] * eff[t] for t in counts)
    assert abs(realized - 8_000_000) / 8_000_000 < 0.002


def test_num_sources_power1_log_ladder_no_zero():
    """k=1 on the log ladder keeps every level non-zero (8M budget)."""
    counts = _counts_log(80)
    iters = allocate(counts, 8_000_000, 20, power=1.0, num_sources=1)
    assert all(n >= 1 for n in iters.values())

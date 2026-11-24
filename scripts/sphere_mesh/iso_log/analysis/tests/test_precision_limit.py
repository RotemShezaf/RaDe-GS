"""Tests of the pure parts of the precision-limit check (no data needed).
Run:  pytest scripts/sphere_mesh/iso_log/analysis/tests -q
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import precision_limit as PL          # noqa: E402


def test_formula_reproduces_the_article_number():
    # article: h_max = 0.984, h_min = 0.0464, eps = 1e-6  ->  p_max ~ 3.51
    assert abs(PL.p_max(0.0464, 0.984, 1e-6) - 3.51) < 0.01


def test_implied_eps_inverts_the_formula():
    for hmin, hmax, eps in ((0.0465, 0.985, 1e-6), (0.0082, 0.985, 3e-7)):
        assert PL.eps_implied(hmin, hmax, PL.p_max(hmin, hmax, eps)) == pytest.approx(eps, rel=1e-10)


def test_common_eps_is_exact_when_the_curves_agree():
    eps = 4e-7
    curves = [{"h_min": a, "h_max": b, "p": PL.p_max(a, b, eps)} for a, b in ((0.05, 1.0), (0.008, 1.0), (0.02, 0.5))]
    assert PL.common_eps(curves, "p") == pytest.approx(eps, rel=1e-10)


def test_common_eps_lies_between_the_implied_values():
    curves = [{"h_min": 0.05, "h_max": 1.0, "p": PL.p_max(0.05, 1.0, 1e-6)},
              {"h_min": 0.008, "h_max": 1.0, "p": PL.p_max(0.008, 1.0, 1e-7)}]
    assert 1e-7 < PL.common_eps(curves, "p") < 1e-6


def _curve(cid, alpha, p, beta, s, hmin, n=12, noise=0.0, seed=0):
    h = hmin * 1.6 ** np.arange(n)
    e = alpha * h ** p + beta * h ** (-s)
    e = e * np.exp(np.random.default_rng(seed).normal(0, noise, n)) if noise else e
    return {"id": cid, "h": h, "mae": e, "fit_mask": np.ones(n, bool), "levels": np.arange(n, 0, -1)}


def test_fit_recovers_a_shared_round_off_term():
    cs = [_curve("a", 0.8, 3.6, 8e-8, 1.0, 0.02), _curve("b", 0.3, 2.6, 8e-8, 1.0, 0.004)]
    f = PL.fit_error_model(cs, s_fixed=1.0)
    assert f["beta"] == pytest.approx(8e-8, rel=1e-3)
    assert [round(c["p"], 2) for c in f["curves"]] == [3.6, 2.6]
    assert f["rms_factor"] == pytest.approx(1.0, abs=1e-4)


def test_fit_tells_a_rising_floor_from_a_flat_one():
    cs = [_curve("a", 0.8, 3.6, 8e-8, 1.0, 0.004, n=14, noise=0.03, seed=1)]
    rising, flat = PL.fit_error_model(cs, s_fixed=1.0), PL.fit_error_model(cs, s_fixed=0.0)
    assert rising["aicc"] < flat["aicc"] - 10
    free = PL.fit_error_model(cs, s_fixed=None)
    assert 0.7 < free["s"] < 1.3


def test_windows_cover_every_contiguous_sub_range():
    c = _curve("a", 1.0, 3.0, 1e-9, 1.0, 0.05, n=8)
    w = PL.windows(c, 5)
    assert len(w) == 4 + 3 + 2 + 1                       # lengths 5..8
    assert all(abs(x["p_ls"] - 3.0) < 0.05 for x in w)   # floor negligible here

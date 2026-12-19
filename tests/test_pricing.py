import numpy as np
import pytest

from optlab import binomial as bn
from optlab import bs, hedging, montecarlo as mc

S, K, T, r, SIG = 100.0, 100.0, 1.0, 0.05, 0.2


def test_textbook_value():
    # Hull, Options, Futures and Other Derivatives: S=42, K=40, r=10 %, σ=20 %, T=0.5 → c = 4.76, p = 0.81
    assert float(bs.price(42, 40, 0.5, 0.10, 0.2)) == pytest.approx(4.7594, abs=1e-4)
    assert float(bs.price(42, 40, 0.5, 0.10, 0.2, kind="put")) == pytest.approx(0.8086, abs=1e-4)


@pytest.mark.parametrize("q", [0.0, 0.03])
def test_put_call_parity(q):
    for k in (80, 100, 120):
        c = bs.price(S, k, T, r, SIG, q)
        p = bs.price(S, k, T, r, SIG, q, kind="put")
        assert c - p == pytest.approx(S * np.exp(-q * T) - k * np.exp(-r * T), abs=1e-10)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    g = bs.greeks(S, 105, T, r, SIG, 0.01, kind)
    f = lambda **kw: float(bs.price(**{"S": S, "K": 105, "T": T, "r": r, "sigma": SIG, "q": 0.01, "kind": kind, **kw}))  # noqa: E731
    h = 1e-4
    assert g["delta"] == pytest.approx((f(S=S + h) - f(S=S - h)) / (2 * h), rel=1e-6)
    assert g["gamma"] == pytest.approx((f(S=S + 1e-2) - 2 * f() + f(S=S - 1e-2)) / 1e-4, rel=1e-4)
    assert g["vega"] == pytest.approx((f(sigma=SIG + h) - f(sigma=SIG - h)) / (2 * h), rel=1e-6)
    assert g["rho"] == pytest.approx((f(r=r + h) - f(r=r - h)) / (2 * h), rel=1e-6)
    assert g["theta"] == pytest.approx(-(f(T=T + h) - f(T=T - h)) / (2 * h), rel=1e-5)


def test_implied_vol_round_trip_and_bounds():
    for s in (0.05, 0.2, 0.8):
        assert bs.implied_vol(float(bs.price(S, 110, 0.5, r, s)), S, 110, 0.5, r) == pytest.approx(s, abs=1e-8)
    assert np.isnan(bs.implied_vol(150.0, S, K, T, r))      # above the stock price: impossible


def test_binomial_converges_and_american_put_exceeds_european():
    assert bn.crr_smoothed(S, K, T, r, SIG, steps=1000, kind="call") == pytest.approx(float(bs.price(S, K, T, r, SIG)), abs=1e-3)
    am = bn.crr(S, K, T, r, SIG, steps=500, american=True)
    assert am > float(bs.price(S, K, T, r, SIG, kind="put"))
    # without dividends an American call is never exercised early
    assert bn.crr(S, K, T, r, SIG, steps=500, kind="call", american=True) == pytest.approx(
        bn.crr(S, K, T, r, SIG, steps=500, kind="call"), abs=1e-10)


def test_monte_carlo_within_four_standard_errors():
    ref = float(bs.price(S, K, T, r, SIG))
    for m in ("plain", "antithetic", "control"):
        v, se = mc.european(S, K, T, r, SIG, method=m, n=100_000, seed=42)
        assert abs(v - ref) < 4 * se


def test_geometric_asian_closed_form_matches_simulation():
    rng = np.random.default_rng(0)
    paths = mc.gbm_paths(S, T, r, 0.0, SIG, 12, 400_000, rng)
    sim = np.exp(-r * T) * np.maximum(np.exp(np.log(paths).mean(axis=1)) - K, 0)
    assert sim.mean() == pytest.approx(mc.geometric_asian_call(S, K, T, r, SIG), abs=4 * sim.std() / np.sqrt(len(sim)))


def test_lsm_close_to_binomial():
    ref = bn.crr_smoothed(S, K, T, r, SIG, steps=2000, american=True)
    v, se = mc.lsm_american_put(S, K, T, r, SIG, n=60_000, seed=1)
    assert abs(v - ref) < 0.05


def test_hedging_error_shrinks_with_rebalancing():
    a = hedging.hedge_pnl(rebalances=10, n_paths=5000).std()
    b = hedging.hedge_pnl(rebalances=160, n_paths=5000).std()
    assert b < a / 3                                     # 1/√16 = 1/4 in theory

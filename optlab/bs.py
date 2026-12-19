"""Black–Scholes–Merton prices, Greeks and implied volatility (European options, continuous dividend yield q).

All functions are vectorised: S, K, T, r, q and sigma can be scalars or NumPy arrays.
Greeks are per unit change: vega per 1.00 of volatility (divide by 100 for "per vol point"),
theta per year (divide by 365 for "per calendar day").
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def _d1d2(S, K, T, r, q, sigma):
    S, K, T, sigma = map(np.asarray, (S, K, T, sigma))
    vs = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma ** 2) * T) / vs
    return d1, d1 - vs


def price(S, K, T, r, sigma, q=0.0, kind="call"):
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    df, dq = np.exp(-r * np.asarray(T)), np.exp(-q * np.asarray(T))
    if kind == "call":
        return S * dq * norm.cdf(d1) - K * df * norm.cdf(d2)
    return K * df * norm.cdf(-d2) - S * dq * norm.cdf(-d1)


def greeks(S, K, T, r, sigma, q=0.0, kind="call") -> dict:
    d1, d2 = _d1d2(S, K, T, r, q, sigma)
    T = np.asarray(T)
    df, dq = np.exp(-r * T), np.exp(-q * T)
    pdf = norm.pdf(d1)
    gamma = dq * pdf / (S * sigma * np.sqrt(T))
    vega = S * dq * pdf * np.sqrt(T)
    decay = -S * dq * pdf * sigma / (2 * np.sqrt(T))
    if kind == "call":
        delta = dq * norm.cdf(d1)
        theta = decay - r * K * df * norm.cdf(d2) + q * S * dq * norm.cdf(d1)
        rho = K * T * df * norm.cdf(d2)
    else:
        delta = -dq * norm.cdf(-d1)
        theta = decay + r * K * df * norm.cdf(-d2) - q * S * dq * norm.cdf(-d1)
        rho = -K * T * df * norm.cdf(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(target, S, K, T, r, q=0.0, kind="call", tol=1e-10) -> float:
    """Volatility that reproduces `target`. Newton steps from the Brenner–Subrahmanyam guess,
    falling back to Brent's method when Newton leaves the bracket. NaN if no volatility fits
    (price outside the no-arbitrage bounds)."""
    df, dq = np.exp(-r * T), np.exp(-q * T)
    lower = max(S * dq - K * df, 0.0) if kind == "call" else max(K * df - S * dq, 0.0)
    upper = S * dq if kind == "call" else K * df
    if not (lower - 1e-12 <= target < upper):
        return float("nan")
    f = lambda s: float(price(S, K, T, r, s, q, kind)) - target  # noqa: E731
    s = float(np.clip(np.sqrt(2 * np.pi / T) * target / S, 0.01, 3.0))
    for _ in range(50):
        diff = f(s)
        if abs(diff) < tol:
            return s
        v = float(greeks(S, K, T, r, s, q, kind)["vega"])
        if v < 1e-12:
            break
        s_new = s - diff / v
        if not 1e-6 < s_new < 5.0:
            break
        s = s_new
    return brentq(f, 1e-6, 5.0, xtol=tol)

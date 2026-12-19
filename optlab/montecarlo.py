"""Monte Carlo pricing under geometric Brownian motion, with variance reduction.

* European options: plain, antithetic variates, and a control variate on the discounted
  terminal stock price (whose risk-neutral mean S·e^(−qT) is known exactly).
* Arithmetic-average Asian calls: no closed form exists, so the *geometric* Asian call
  (which has one) is used as a control variate. The two payoffs are almost perfectly
  correlated, which cuts the standard error by roughly two orders of magnitude.
* American puts: Longstaff–Schwartz least-squares Monte Carlo. At each date, the
  continuation value is estimated by regressing discounted future cash flows on polynomials
  of the stock price, using in-the-money paths only.

Each function returns (price, standard error).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def _terminal(S, T, r, q, sigma, z):
    return S * np.exp((r - q - 0.5 * sigma ** 2) * T + sigma * np.sqrt(T) * z)


def european(S, K, T, r, sigma, q=0.0, kind="call", n=100_000, method="plain", seed=0):
    rng = np.random.default_rng(seed)
    pay = (lambda s: np.maximum(s - K, 0)) if kind == "call" else (lambda s: np.maximum(K - s, 0))
    df = np.exp(-r * T)
    if method == "antithetic":
        z = rng.standard_normal(n // 2)
        x = df * 0.5 * (pay(_terminal(S, T, r, q, sigma, z)) + pay(_terminal(S, T, r, q, sigma, -z)))
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    z = rng.standard_normal(n)
    st = _terminal(S, T, r, q, sigma, z)
    x = df * pay(st)
    if method == "control":
        c = df * st                                     # control variate, mean S·e^(−qT)
        beta = np.cov(x, c)[0, 1] / c.var(ddof=1)
        x = x - beta * (c - S * np.exp(-q * T))
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))


def gbm_paths(S, T, r, q, sigma, steps, n, rng, antithetic=False):
    dt = T / steps
    z = rng.standard_normal((n // 2 if antithetic else n, steps))
    if antithetic:
        z = np.vstack([z, -z])
    inc = (r - q - 0.5 * sigma ** 2) * dt + sigma * np.sqrt(dt) * z
    return S * np.exp(np.cumsum(inc, axis=1))           # prices at t_1 … t_steps


def geometric_asian_call(S, K, T, r, sigma, q=0.0, fixings=12) -> float:
    """Closed form for a discretely monitored geometric-average call (fixings at iT/n, i = 1…n)."""
    n = fixings
    mu = np.log(S) + (r - q - 0.5 * sigma ** 2) * T * (n + 1) / (2 * n)
    var = sigma ** 2 * T * (n + 1) * (2 * n + 1) / (6 * n ** 2)
    sd = np.sqrt(var)
    d2 = (mu - np.log(K)) / sd
    return float(np.exp(-r * T) * (np.exp(mu + 0.5 * var) * norm.cdf(d2 + sd) - K * norm.cdf(d2)))


def asian_call(S, K, T, r, sigma, q=0.0, fixings=12, n=100_000, control=True, seed=0):
    rng = np.random.default_rng(seed)
    paths = gbm_paths(S, T, r, q, sigma, fixings, n, rng)
    df = np.exp(-r * T)
    x = df * np.maximum(paths.mean(axis=1) - K, 0)
    if control:
        g = df * np.maximum(np.exp(np.log(paths).mean(axis=1)) - K, 0)
        beta = np.cov(x, g)[0, 1] / g.var(ddof=1)
        x = x - beta * (g - geometric_asian_call(S, K, T, r, sigma, q, fixings))
    return float(x.mean()), float(x.std(ddof=1) / np.sqrt(n))


def lsm_american_put(S, K, T, r, sigma, q=0.0, steps=50, n=100_000, degree=3, seed=0):
    """Longstaff–Schwartz (2001). Basis: 1, x, x², x³ with x = S/K."""
    rng = np.random.default_rng(seed)
    paths = gbm_paths(S, T, r, q, sigma, steps, n, rng, antithetic=True)
    dt = T / steps
    disc = np.exp(-r * dt)
    cash = np.maximum(K - paths[:, -1], 0)              # cash flow if held to maturity
    for t in range(steps - 2, -1, -1):
        cash *= disc
        s = paths[:, t]
        exercise = np.maximum(K - s, 0)
        itm = exercise > 0
        if itm.sum() > degree + 1:
            X = np.vander(s[itm] / K, degree + 1)
            coef, *_ = np.linalg.lstsq(X, cash[itm], rcond=None)
            cont = X @ coef
            ex = exercise[itm] > cont
            idx = np.where(itm)[0][ex]
            cash[idx] = exercise[itm][ex]
    x = cash * disc                                     # discount from t_1 to 0
    price = max(float(x.mean()), K - S)                 # exercising immediately is also allowed
    return price, float(x.std(ddof=1) / np.sqrt(len(x)))

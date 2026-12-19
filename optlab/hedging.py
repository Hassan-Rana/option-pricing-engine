"""Discrete delta hedging: what is left over when a trader sells a call and hedges it.

A trader sells a call at the Black–Scholes price for volatility `sigma_implied`, then holds
Δ shares, rebalanced `rebalances` times until expiry, financing everything at the risk-free
rate. The stock follows GBM with real-world drift `mu` and volatility `sigma_real`.

* If sigma_real = sigma_implied, the hedge is perfect in the limit. With discrete
  rebalancing the P&L spread shrinks like 1/√N (N = number of rebalances).
* If the option was sold at too low a volatility, the hedger loses on average roughly
  ½·∫Γ·S²·(σ_real² − σ_implied²) dt. This is the "gamma P&L" that options traders talk about.
"""
from __future__ import annotations

import numpy as np

from . import bs


def hedge_pnl(S0=100.0, K=100.0, T=0.25, r=0.03, mu=0.08, sigma_real=0.2, sigma_implied=0.2,
              rebalances=52, n_paths=20_000, seed=0) -> np.ndarray:
    """Final P&L of the short call + delta hedge, per path, in currency units."""
    rng = np.random.default_rng(seed)
    dt = T / rebalances
    S = np.full(n_paths, S0)
    premium = float(bs.price(S0, K, T, r, sigma_implied))
    delta = bs.greeks(S0, K, T, r, sigma_implied)["delta"] * np.ones(n_paths)
    cash = premium - delta * S
    for i in range(1, rebalances + 1):
        z = rng.standard_normal(n_paths)
        S = S * np.exp((mu - 0.5 * sigma_real ** 2) * dt + sigma_real * np.sqrt(dt) * z)
        cash = cash * np.exp(r * dt)
        if i < rebalances:
            new_delta = bs.greeks(S, K, T - i * dt, r, sigma_implied)["delta"]
            cash -= (new_delta - delta) * S
            delta = new_delta
    return cash + delta * S - np.maximum(S - K, 0)

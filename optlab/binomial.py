"""Cox–Ross–Rubinstein binomial tree for European and American options.

u = exp(σ√Δt), d = 1/u, risk-neutral up-probability p = (exp((r−q)Δt) − d) / (u − d).
American options compare continuation and exercise value at every node.

CRR prices oscillate between odd and even step counts as N grows, because the strike
falls at a different place relative to the nodes. Averaging N and N+1 steps removes most
of the oscillation (shown in the convergence chart).
"""
from __future__ import annotations

import numpy as np


def crr(S, K, T, r, sigma, q=0.0, steps=500, kind="put", american=False) -> float:
    dt = T / steps
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp((r - q) * dt) - d) / (u - d)
    if not 0 < p < 1:
        raise ValueError("risk-neutral probability outside (0, 1); use more steps")
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    s = S * u ** (steps - 2 * j)                       # terminal prices, highest first
    payoff = (lambda x: np.maximum(x - K, 0.0)) if kind == "call" else (lambda x: np.maximum(K - x, 0.0))
    v = payoff(s)
    for n in range(steps - 1, -1, -1):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        if american:
            s = s[:-1] / u                             # node prices one step earlier
            v = np.maximum(v, payoff(s))
    return float(v[0])


def crr_smoothed(S, K, T, r, sigma, q=0.0, steps=500, kind="put", american=False) -> float:
    """Average of N and N+1 steps: cancels the odd/even oscillation."""
    return 0.5 * (crr(S, K, T, r, sigma, q, steps, kind, american)
                  + crr(S, K, T, r, sigma, q, steps + 1, kind, american))

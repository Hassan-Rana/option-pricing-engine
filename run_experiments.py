"""Reproduce every number and chart in the README.  Usage:  python run_experiments.py

Writes results/metrics.json, results/summary.md and SVG charts to results/. Takes about a minute on a laptop.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from optlab import binomial as bn
from optlab import bs, hedging, montecarlo as mc, svgplot

OUT = Path(__file__).parent / "results"
OUT.mkdir(exist_ok=True)
S, K, T, r, SIG = 100.0, 100.0, 1.0, 0.05, 0.20
C = {"a": "#2a6fdb", "b": "#e4572e", "c": "#17a398", "d": "#8a5cf6", "e": "#f2a541"}
M: dict = {}


def timed(fn, *a, **k):
    t0 = time.perf_counter()
    out = fn(*a, **k)
    return out, (time.perf_counter() - t0) * 1000


# 1. European call: every method against the closed form ---------------------------------------
ref = float(bs.price(S, K, T, r, SIG))
rows = [("Black–Scholes closed form", ref, 0.0, timed(bs.price, S, K, T, r, SIG)[1])]
for steps in (100, 1000):
    v, ms = timed(bn.crr, S, K, T, r, SIG, steps=steps, kind="call")
    rows.append((f"CRR binomial, {steps} steps", v, 0.0, ms))
v, ms = timed(bn.crr_smoothed, S, K, T, r, SIG, steps=1000, kind="call")
rows.append(("CRR, average of 1000/1001 steps", v, 0.0, ms))
for meth in ("plain", "antithetic", "control"):
    (v, se), ms = timed(mc.european, S, K, T, r, SIG, method=meth, n=200_000, seed=1)
    rows.append((f"Monte Carlo 200k paths, {meth}", v, se, ms))
M["european_call"] = [{"method": a, "price": b, "abs_error": abs(b - ref), "std_error": c, "ms": d} for a, b, c, d in rows]

# 2. Binomial convergence -----------------------------------------------------------------------
ns = np.arange(10, 401, 5)
raw = [bn.crr(S, K, T, r, SIG, steps=int(n), kind="call") - ref for n in ns]
smooth = [bn.crr_smoothed(S, K, T, r, SIG, steps=int(n), kind="call") - ref for n in ns]
(OUT / "binomial_convergence.svg").write_text(svgplot.lines(
    ns, {"raw": raw, "smoothed": smooth}, {"raw": C["b"], "smoothed": C["a"]},
    "CRR binomial error vs Black–Scholes (ATM call)", "tree steps", "price error",
    labels={"raw": "CRR, N steps", "smoothed": "average of N and N+1 steps"}, zero_line=True))
M["binomial_max_abs_error_n200_plus"] = {"raw": float(np.max(np.abs(raw[38:]))), "smoothed": float(np.max(np.abs(smooth[38:])))}

# 3. Variance reduction: equal path budget, standard errors over 20 seeds -------------------------
vr = {}
for meth in ("plain", "antithetic", "control"):
    est = [mc.european(S, K, T, r, SIG, method=meth, n=50_000, seed=s)[0] for s in range(20)]
    vr[meth] = float(np.std(est, ddof=1))
asian_plain = [mc.asian_call(S, K, T, r, SIG, control=False, n=50_000, seed=s)[0] for s in range(20)]
asian_cv = [mc.asian_call(S, K, T, r, SIG, control=True, n=50_000, seed=s)[0] for s in range(20)]
M["variance_reduction"] = {
    "european_spread_of_estimates_50k_paths": vr,
    "european_variance_reduction_factor": {k: (vr["plain"] / v) ** 2 for k, v in vr.items()},
    "asian_call_price": float(np.mean(asian_cv)),
    "asian_spread_plain": float(np.std(asian_plain, ddof=1)),
    "asian_spread_control": float(np.std(asian_cv, ddof=1)),
    "asian_variance_reduction_factor": float((np.std(asian_plain, ddof=1) / np.std(asian_cv, ddof=1)) ** 2),
    "geometric_asian_closed_form": mc.geometric_asian_call(S, K, T, r, SIG),
}

# 4. American puts: binomial reference vs Longstaff–Schwartz -----------------------------------
amer = []
for k in (80, 90, 100, 110, 120):
    ref_am = bn.crr_smoothed(S, k, T, r, SIG, steps=4000, american=True)
    lsm, se = mc.lsm_american_put(S, k, T, r, SIG, steps=50, n=100_000, seed=3)
    eu = float(bs.price(S, k, T, r, SIG, kind="put"))
    amer.append({"strike": k, "european": eu, "american_crr": ref_am, "american_lsm": lsm, "lsm_se": se,
                 "early_exercise_premium": ref_am - eu})
M["american_put"] = amer
ks = np.arange(70, 131, 2)
(OUT / "early_exercise_premium.svg").write_text(svgplot.lines(
    ks, {"am": [bn.crr_smoothed(S, k, T, r, SIG, steps=800, american=True) for k in ks],
         "eu": [float(bs.price(S, k, T, r, SIG, kind="put")) for k in ks]},
    {"am": C["b"], "eu": C["a"]}, "Put value vs strike: American (CRR) and European (Black–Scholes)",
    "strike", "put value", labels={"am": "American put", "eu": "European put"}))

# 5. Greeks across spot ------------------------------------------------------------------------
spots = np.linspace(60, 140, 81)
g = bs.greeks(spots, K, 0.5, r, SIG)
(OUT / "greeks.svg").write_text(svgplot.lines(
    spots, {"delta": g["delta"], "gamma": g["gamma"] * 20, "vega": g["vega"] / 30},
    {"delta": C["a"], "gamma": C["b"], "vega": C["c"]}, "Call Greeks vs spot (K = 100, 6 months, σ = 20 %)",
    "spot price", "scaled value", labels={"delta": "delta", "gamma": "gamma × 20", "vega": "vega ÷ 30"}))

# 6. Implied volatility round trip ------------------------------------------------------------
errs, perr, t0 = [], [], time.perf_counter()
rng = np.random.default_rng(7)
for _ in range(2000):
    k, t, s = rng.uniform(70, 130), rng.uniform(0.05, 2), rng.uniform(0.05, 0.9)
    kind = "call" if rng.random() < 0.5 else "put"
    p = float(bs.price(S, k, t, r, s, kind=kind))
    if p < 1e-6:
        continue
    iv = bs.implied_vol(p, S, k, t, r, kind=kind)
    perr.append(abs(float(bs.price(S, k, t, r, iv, kind=kind)) - p))
    # deep in-the-money options with almost no time value hardly depend on volatility (vega ≈ 0),
    # so their volatility cannot be recovered from a price: compare vols only where vega > 0.01
    if float(bs.greeks(S, k, t, r, s, kind=kind)["vega"]) > 0.01:
        errs.append(abs(iv - s))
M["implied_vol"] = {"cases": len(perr), "max_price_error": float(max(perr)), "identifiable_cases": len(errs),
                    "max_vol_error": float(max(errs)), "ms_per_solve": (time.perf_counter() - t0) * 1000 / len(perr)}

# 7. Delta hedging -------------------------------------------------------------------------------
reb = [4, 8, 13, 26, 52, 104, 252, 504]
sd = [float(hedging.hedge_pnl(rebalances=n, n_paths=20_000, seed=11).std()) for n in reb]
premium = float(bs.price(100, 100, 0.25, 0.03, 0.2))
slope = float(np.polyfit(np.log(reb), np.log(sd), 1)[0])
(OUT / "hedging_error.svg").write_text(svgplot.lines(
    np.log2(reb), {"sim": sd, "theory": [sd[0] * np.sqrt(reb[0] / n) for n in reb]},
    {"sim": C["a"], "theory": C["e"]}, "Delta-hedging error shrinks like 1/√N (3-month ATM call)",
    "log2(number of rebalances)", "std of final P&L", labels={"sim": "simulated", "theory": "1/√N reference"}))
mis = []
for s_impl in (0.15, 0.18, 0.20, 0.22, 0.25):
    pnl = hedging.hedge_pnl(mu=0.03, sigma_real=0.20, sigma_implied=s_impl, rebalances=252, n_paths=20_000, seed=5)
    theory = float(bs.price(100, 100, 0.25, 0.03, s_impl) - bs.price(100, 100, 0.25, 0.03, 0.20))
    mis.append({"sold_at_vol": s_impl, "mean_pnl": float(pnl.mean()), "pnl_std": float(pnl.std()),
                "price_difference": theory})
M["hedging"] = {"premium": premium, "rebalances": reb, "pnl_std": sd, "loglog_slope": slope, "mispriced_vol": mis}

(OUT / "metrics.json").write_text(json.dumps(M, indent=2))

# summary ---------------------------------------------------------------------------------------
L = ["# Results\n", "Generated by `python run_experiments.py`. S = K = 100, T = 1 year, r = 5 %, σ = 20 % unless stated.\n",
     "## European call: all methods against the closed form\n",
     "| Method | Price | Abs. error | Std. error | Time (ms) |", "|---|---:|---:|---:|---:|"]
for x in M["european_call"]:
    L.append(f"| {x['method']} | {x['price']:.4f} | {x['abs_error']:.4f} | {x['std_error']:.4f} | {x['ms']:.1f} |")
v = M["variance_reduction"]
L += ["\n## Variance reduction (spread of 20 independent estimates, 50k paths each)\n",
      "| Estimator | Std. of estimates | Variance reduction |", "|---|---:|---:|"]
for k in ("plain", "antithetic", "control"):
    L.append(f"| European call, {k} | {v['european_spread_of_estimates_50k_paths'][k]:.4f} | "
             f"{v['european_variance_reduction_factor'][k]:.1f}× |")
L += [f"| Asian call, plain | {v['asian_spread_plain']:.4f} | 1.0× |",
      f"| Asian call, geometric control variate | {v['asian_spread_control']:.5f} | {v['asian_variance_reduction_factor']:.0f}× |",
      "\n## American put\n", "| Strike | European (BS) | American (CRR 4000) | American (LSM) | LSM − CRR | Early-exercise premium |",
      "|---:|---:|---:|---:|---:|---:|"]
for x in amer:
    L.append(f"| {x['strike']} | {x['european']:.4f} | {x['american_crr']:.4f} | {x['american_lsm']:.4f} ± {x['lsm_se']:.4f} | "
             f"{x['american_lsm'] - x['american_crr']:+.4f} | {x['early_exercise_premium']:.4f} |")
h = M["hedging"]
L += ["\n## Delta hedging a short 3-month ATM call (premium " + f"{h['premium']:.3f})\n",
      "| Rebalances | Std. of final P&L | as % of premium |", "|---:|---:|---:|"]
for n, s in zip(h["rebalances"], h["pnl_std"]):
    L.append(f"| {n} | {s:.3f} | {100 * s / h['premium']:.1f} % |")
L += [f"\nLog–log slope of hedging error vs rebalances: **{h['loglog_slope']:.3f}** (theory: −0.5).\n",
      "Selling the option at the wrong volatility (true σ = 20 %, 252 rebalances):\n",
      "| Sold at σ | Mean hedged P&L | Price difference BS(σ_sold) − BS(20 %) |", "|---:|---:|---:|"]
for x in h["mispriced_vol"]:
    L.append(f"| {x['sold_at_vol']:.0%} | {x['mean_pnl']:+.3f} | {x['price_difference']:+.3f} |")
iv = M["implied_vol"]
L.append(f"\nImplied volatility: {iv['cases']} random options, every price reproduced to within {iv['max_price_error']:.0e}; "
         f"on the {iv['identifiable_cases']} with vega > 0.01 the volatility is recovered to within {iv['max_vol_error']:.0e}. "
         f"{iv['ms_per_solve']:.2f} ms per solve.")
(OUT / "summary.md").write_text("\n".join(L) + "\n")
print("\n".join(L))

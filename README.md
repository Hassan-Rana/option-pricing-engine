# Option Pricing Engine

![tests](https://github.com/Hassan-Rana/option-pricing-engine/actions/workflows/tests.yml/badge.svg)

This project prices the same options four independent ways, then checks that the methods agree:
- the Black–Scholes formula
- binomial trees
- Monte Carlo simulation
- least-squares regression for American options

It then answers a question traders care about: **how much risk is left after you delta-hedge an option you sold?**

The project uses only NumPy and SciPy. Every number below comes from `python run_experiments.py`, which takes about 15 seconds.

## What's inside

| Module | Contents |
|---|---|
| `optlab/bs.py` | Black–Scholes–Merton price with dividend yield, all five Greeks, and implied volatility (Newton steps with a Brent fallback) |
| `optlab/binomial.py` | Cox–Ross–Rubinstein tree for European and American options, plus an odd/even smoothed version |
| `optlab/montecarlo.py` | Monte Carlo with antithetic and control variates; arithmetic Asian calls with a geometric-Asian control variate; Longstaff–Schwartz for American puts |
| `optlab/hedging.py` | Simulation of a short call that is delta-hedged at discrete intervals |
| `tests/` | 11 tests: a textbook value (Hull), put–call parity, Greeks against finite differences, convergence, and Monte Carlo error bounds |

## Results

Unless stated otherwise: S = K = 100, T = 1 year, r = 5 %, σ = 20 %.

### 1. Every method agrees with the closed form

| Method | Price | Error | Std. error |
|---|---:|---:|---:|
| Black–Scholes | 10.4506 | — | — |
| CRR binomial, 100 steps | 10.4306 | 0.0200 | — |
| CRR binomial, 1000 steps | 10.4486 | 0.0020 | — |
| CRR, average of 1000 and 1001 steps | 10.4505 | **0.0001** | — |
| Monte Carlo, 200k paths, plain | 10.3993 | 0.0513 | 0.0328 |
| Monte Carlo, 200k paths, antithetic | 10.4122 | 0.0384 | 0.0232 |
| Monte Carlo, 200k paths, control variate | 10.4361 | 0.0145 | 0.0126 |

Every Monte Carlo error is within two standard errors of the true price.

Binomial prices zig-zag between odd and even step counts. Averaging N and N+1 steps removes the zig-zag, and the smoothed tree becomes about 20× more accurate at the same size:

![binomial convergence](results/binomial_convergence.svg)

### 2. Variance reduction

The table shows the spread of 20 independent estimates, each from 50,000 paths:

| Estimator | Spread | Variance reduction |
|---|---:|---:|
| European call, plain | 0.0693 | 1× |
| European call, antithetic | 0.0400 | 3× |
| European call, control variate (discounted S_T) | 0.0197 | 12× |
| Asian call, plain | 0.0357 | 1× |
| Asian call, geometric-Asian control variate | 0.00077 | **≈2,000×** |

An arithmetic-average Asian option has no closed-form price. A geometric-average one does, and the two payoffs are almost perfectly correlated. Using the geometric option as a control variate therefore gives the accuracy of about 2,000× more paths at no extra cost.

### 3. American puts: binomial vs Longstaff–Schwartz

| Strike | European | American (CRR, 4000 steps) | American (LSM) | Early-exercise premium |
|---:|---:|---:|---:|---:|
| 80 | 0.687 | 0.724 | 0.735 ± 0.008 | 0.036 |
| 90 | 2.310 | 2.472 | 2.489 ± 0.015 | 0.162 |
| 100 | 5.574 | 6.091 | 6.079 ± 0.023 | 0.517 |
| 110 | 10.675 | 11.973 | 11.928 ± 0.028 | 1.298 |
| 120 | 17.395 | 20.136 | 20.070 ± 0.021 | 2.741 |

The early-exercise premium grows as the put moves deeper in the money. Longstaff–Schwartz (LSM) prices fall slightly below the tree for in-the-money strikes, for two reasons:
- LSM only allows exercise on 50 dates, so it prices a Bermudan option, which is worth a little less than an American one.
- A regression-estimated exercise rule is always slightly suboptimal, which biases the price low.

![early exercise](results/early_exercise_premium.svg)

### 4. What delta hedging leaves behind

A trader sells a 3-month at-the-money call for 4.358 and delta-hedges it. The table shows how the spread of the final P&L depends on how often the hedge is rebalanced:

| Rebalances | Std. of P&L | % of premium |
|---:|---:|---:|
| 4 | 1.621 | 37.2 % |
| 13 (weekly) | 0.936 | 21.5 % |
| 52 | 0.476 | 10.9 % |
| 252 (daily) | 0.217 | 5.0 % |
| 504 | 0.156 | 3.6 % |

On a log–log scale the slope is **−0.486**, very close to the theoretical −0.5: halving the hedging error takes four times as many trades.

![hedging error](results/hedging_error.svg)

If the trader sells at the wrong volatility, hedging cannot save them. The realised volatility is 20 % in every row below:

| Sold at σ | Mean hedged P&L | BS(σ_sold) − BS(20 %) |
|---:|---:|---:|
| 15 % | −0.997 | −0.989 |
| 18 % | −0.399 | −0.396 |
| 22 % | +0.399 | +0.396 |
| 25 % | +0.997 | +0.990 |

The hedged P&L equals the price mistake almost exactly, which is why options desks think in terms of volatility, not price.

### 5. Greeks and implied volatility

![greeks](results/greeks.svg)

Implied volatility was tested on 1,990 random options:
- **Prices:** every price is reproduced to within 6 × 10⁻¹⁰.
- **Volatilities:** for every option whose price depends on volatility (vega > 0.01), the volatility is recovered to within 1 × 10⁻¹⁰.
- **Speed:** about 1 ms per solve.

Deep in-the-money options with almost no time value are excluded from the volatility check, because their price barely depends on volatility.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -q          # 11 tests
python run_experiments.py    # regenerates results/
```

Quick use:

```python
from optlab import bs, binomial, montecarlo
bs.price(100, 100, 1, 0.05, 0.2)                           # 10.4506
bs.greeks(100, 100, 1, 0.05, 0.2)["delta"]                 # 0.6368
bs.implied_vol(10.4506, 100, 100, 1, 0.05)                 # 0.2000
binomial.crr(100, 100, 1, 0.05, 0.2, american=True)        # American put
montecarlo.asian_call(100, 100, 1, 0.05, 0.2)              # (price, std. error)
```

## Limitations

- **Constant volatility.** Real markets have a volatility smile. A natural next step is Heston or local volatility, calibrated to market option quotes.
- **No trading costs in the hedge.** The hedging simulation ignores transaction costs. With costs, there is an optimal rebalancing frequency instead of "more is always better".
- **Few regression terms in LSM.** It uses a cubic polynomial basis. Richer bases, or an upper bound computed with the Andersen–Broadie method, would tighten the American price.

---
Muhammad Hassan · MSc Data Science, University of Debrecen

<p align="center">
  <a href="https://www.tanishkyadav.me/projects/regime-aware"><img src=".github/readme/banner.svg" width="100%" alt="Regime-Aware Factor Backtest. A walk-forward, regime-switching fundamental strategy on point-in-time data, 2008 to 2026. Its five-factor alpha was significant to 2017 and decayed after."></a>
</p>

<p align="center">
  <a href="https://github.com/tanishhky/Regime-Aware-Factor-Backtest/actions/workflows/tests.yml"><img src="https://github.com/tanishhky/Regime-Aware-Factor-Backtest/actions/workflows/tests.yml/badge.svg" alt="tests"></a>
  <img src="https://img.shields.io/static/v1?label=python&message=3.10%2B&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Python 3.10+">
  <img src="https://img.shields.io/static/v1?label=backtest&message=2008%20to%202026&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Backtest 2008 to 2026">
  <img src="https://img.shields.io/static/v1?label=returns&message=net%20of%202%2F15%20fees&color=2A2140&labelColor=0B0A11&style=flat-square" alt="Net of 2 and 15 fees">
  <img src="https://img.shields.io/static/v1?label=finding&message=alpha%20decay&color=7A1838&labelColor=0B0A11&style=flat-square" alt="Finding: alpha decay">
  <img src="https://img.shields.io/static/v1?label=license&message=MIT&color=2A2140&labelColor=0B0A11&style=flat-square" alt="MIT">
  <a href="https://www.tanishkyadav.me/projects/regime-aware"><img src="https://img.shields.io/static/v1?label=project%20page&message=tanishkyadav.me&color=BF8A24&labelColor=0B0A11&style=flat-square" alt="Project page"></a>
</p>

<p align="center">
  <b><a href="https://www.tanishkyadav.me/projects/regime-aware">Project page</a></b> ·
  <a href="./paper/paper_regime_aware_backtest.pdf">Working paper (PDF)</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#known-limitations">Limitations</a>
</p>

A deliberately bias-free equity backtest, with point-in-time SEC-gated fundamentals, walk-forward HMM regimes, no look-ahead and realistic 2-and-15 hedge-fund fees, built to ask an honest question and report the honest answer.

## The finding: alpha decay

A leverage-averse, regime-aware fundamental strategy earned a statistically significant Fama-French five-factor alpha of **8.37% a year (p = 0.006) in 2008-2017**, which **decayed to -3.4% a year (not significant) in 2017-2026**. Over the full 2008-2026 window the alpha is **insignificant: 2.42%, t = 0.91, p = 0.365**. The strategy's net-of-fee edge over SPY (Sharpe 0.61 vs 0.57, maximum drawdown -39.7% vs -51.5%) is explained by its **market beta (0.85)** and a **small-cap tilt (SMB 0.18)**, not by residual alpha. The contribution is the bias-free method and the honest attribution, not a headline return.

<p align="center"><img src=".github/readme/stats.svg" width="100%" alt="Key results: five-factor alpha 8.37% in 2008-17 then -3.44% in 2017-26; full-period alpha 2.42%, not significant; market beta 0.85; maximum drawdown -39.7% vs -51.5% for SPY."></p>

Numbers reproduce exactly from `results/metrics.json` via `regime_aware_backtest.py`.

### Performance, 2008-2026

| Metric | Strategy | SPY | Difference |
|:---|---:|---:|---:|
| Total return | **763.0%** | 592.4% | +170.6 pts |
| Annual return | **12.73%** | 11.36% | +1.37 pts |
| Sharpe ratio | **0.61** | 0.57 | +0.04 |
| Maximum drawdown | **-39.74%** | -51.48% | +11.74 pts |
| Volatility | 20.82% | 19.89% | +0.93 pts |

All returns are **net of fees**: a 2% annual management fee (monthly on AUM) and a 15% performance fee (quarterly, high-water mark). Set both to `0.0` in `config.py` for gross-of-fee results.

<details>
<summary><b>Fee breakdown</b></summary>

| Fee component | Total |
|:---|---:|
| Transaction costs | $60.0M |
| Management fees (2% a year) | $1,003.8M |
| Performance fees (15% over the high-water mark) | $1,007.9M |
| **Total costs** | **$2,071.7M** |

Initial capital $500M; 230 trades over 18 years.

</details>

<p align="center"><img src="results/backtest_results.png" width="100%" alt="Equity curve of the strategy against SPY, net of fees"></p>
<p align="center"><img src="results/drawdown_analysis.png" width="100%" alt="Drawdowns of the strategy against SPY"></p>

## Five-factor attribution

OLS regression on daily excess returns splits performance into factor exposures and residual alpha.

| Factor | Loading | Interpretation |
|:---|---:|:---|
| **Alpha, full period (annualized)** | **2.42%** | net-of-fee residual, **not significant** (t = 0.91, p = 0.365) |
| **Alpha, 2008-2017** | **8.37%** | net of fees, t = 2.73, p = 0.006; decays after (below) |
| Market (Mkt-RF) | 0.85 | defensive beta, below 1 |
| Size (SMB) | 0.18 | moderate small-cap tilt |
| Value (HML) | -0.09 | negligible |
| Profitability (RMW) | 0.06 | slight quality loading |
| Investment (CMA) | -0.08 | negligible |
| **R²** | **0.71** | five factors explain 71% of the variance |

| Period | Alpha | t-stat | p-value | Sharpe |
|:---|---:|---:|---:|---:|
| **2008-2017** | 8.37% | 2.73 | **0.006** | 0.84 |
| **2017-2026** | -3.44% | -0.78 | 0.435 | 0.41 |

The alpha sat in the post-crisis years, when the leverage-aversion premium was strongest. As low-leverage quality became a more crowded factor, the marginal alpha compressed, as factor lifecycle theory would predict.

### Responding to the decay

The codebase ships adaptive overlays (`adaptive_engine.py`, behind config flags) that respond to the decay. Each run over the full 2008-2026 path, against the static baseline:

| Config | Ann. return | Sharpe | Max DD | 2nd-half α | 2nd-half Sharpe |
|:---|---:|---:|---:|---:|---:|
| **Baseline (static)** | 12.73% | 0.61 | -39.74% | -3.3% | 0.49 |
| **Alpha-Fade** (blend toward SPY when rolling α turns negative) | **13.68%** | **0.66** | -40.22% | **-1.6%** | 0.57 |
| **Vol-Targeting** (scale to a vol budget) | 10.18% | 0.64 | **-28.77%** | **-0.8%** | **0.65** |

Alpha-Fade lifts full-period return and Sharpe and roughly halves the post-2017 alpha drag; Vol-Targeting cuts the maximum drawdown by about 11 points and nearly removes the second-half drag. Even with Alpha-Fade the full-period five-factor alpha stays insignificant (3.3%, p about 0.22): the overlays mitigate the decay, they do not bring the alpha back.

## How it works

<p align="center"><img src=".github/readme/pipeline.svg" width="100%" alt="Pipeline: SEC-gated filings, fundamental ranks, walk-forward HMM regime, trading rules, five-factor attribution. No lookahead: ranks move only when a filing is public, and the HMM never sees day t."></p>

### Four layers of bias control

| Layer | Where | What it does |
|---|---|---|
| Point-in-time fundamentals | `rank_system_v2.py` | rankings change only at SEC `acceptance_datetime` (`asof_date`); the fallback is period end plus 60 days, a conservative penalty |
| Walk-forward regimes | `regime_detector.py` | the HMM trains on `spy.loc[:t-1]` only; scaler, parameters and label mapping all fit inside the window; trailing prediction, never full-path Viterbi |
| Survivorship | `regime_aware_backtest.py` | a held position with 20 consecutive missing prices is liquidated at -30% from its last price, covering delistings and bankruptcies |
| Regime-specific costs | `config.py` | spreads widen with stress, from 10/12 bps in a bull regime to 80/100 bps in a crisis |

### Ranking engine (`rank_system_v2.py`)

Four fundamental markers, each smoothed by a 4-period EWMA (α about 0.4):

| Weight | Factor | Formula | Rationale |
|---:|:---|:---|:---|
| 30% | **ROIC** | EBIT / invested capital | operating efficiency before tax |
| 25% | **Leverage aversion** | 1 / (D/E + 1), in [0, 1] | the core thesis: crisis resilience |
| 25% | **FCF margin** | (CFO - \|CapEx\|) / revenue | cash generation |
| 20% | **Revenue growth** | year-on-year revenue change | business momentum |

### Trading rules (`regime_aware_backtest.py`)

A new filing triggers a point-in-time re-rank. Then:

- **Rank above 18:** full liquidation.
- **Rank 15 to 18:** trim 50% per rank lost (only when the rank changes).
- **Rank jump of 15 or more:** add $200K; **25 or more:** add $500K.
- **Crisis dip-buy:** in a crisis or bear regime, add 20% capital on a -10% drawdown if the rank holds.

| Regime | Days | Share of backtest |
|:---|---:|---:|
| Bull | 2,004 | 44.2% |
| Normal | 1,232 | 27.2% |
| Bear | 819 | 18.1% |
| Crisis | 476 | 10.5% |

## Quick start

```bash
git clone https://github.com/tanishhky/Regime-Aware-Factor-Backtest.git
cd Regime-Aware-Factor-Backtest
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python regime_aware_backtest.py      # uses cached rankings and prices
```

Output goes to `results/`: charts, the trade log, daily history and `metrics.json` with the full five-factor attribution.

```python
# config.py: the parameters that matter most
INITIAL_CAPITAL         = 500_000_000   # starting capital
TOP_N_INVEST            = 10            # portfolio concentration
N_REGIMES               = 4             # HMM states
REGIME_TRAIN_WINDOW     = 756           # about 3 years of rolling HMM training
FALLBACK_REPORTING_LAG  = 60            # conservative point-in-time fallback (days)
DELISTING_RETURN        = -0.30         # assumed delisting loss
MANAGEMENT_FEE_ANNUAL   = 0.02          # 2% a year
PERFORMANCE_FEE_RATE    = 0.15          # 15% of profits above the high-water mark
```

### Optional overlays

All behind config flags for clean A/B tests; set any to `True` in `config.py`.

| Overlay | Flag | Description |
|:---|:---|:---|
| Options hedge | `ENABLE_OPTIONS_HEDGE` | regime-conditional put-spread overlay priced with VIX-based synthetic Black-Scholes |
| Drawdown scaling | `ENABLE_DRAWDOWN_SCALING` | cut exposure as the drawdown deepens |
| Alpha fade | `ENABLE_ALPHA_FADE` | blend toward SPY when rolling 12-month alpha turns negative |
| Adaptive weights | `ENABLE_ADAPTIVE_WEIGHTS` | walk-forward re-optimization of the scoring weights |
| Vol targeting | `ENABLE_VOL_TARGETING` | scale exposure to a target annualized volatility |
| Trailing stops | `ENABLE_TRAILING_STOPS` | regime-specific trailing stop-losses per position |
| Benchmark blend | `ENABLE_BENCHMARK_BLEND` | static strategy and SPY blend |

<details>
<summary><b>Repository layout</b></summary>

```
Regime-Aware-Factor-Backtest/
├── config.py                    all tunable parameters, documented
├── rank_system_v2.py            point-in-time fundamental ranking engine
├── regime_detector.py           walk-forward HMM (4 regimes, volatility-sorted)
├── regime_aware_backtest.py     main backtest engine (entry point)
├── adaptive_engine.py           drawdown manager, alpha fade, walk-forward optimizer
├── options_hedge.py             regime-conditional put-spread overlay
├── run_experiments.py           batch experiment runner
├── historical_data/             Parquet fundamentals from the ChronoFund engine
│   ├── statements_income.parquet
│   ├── statements_balance.parquet
│   ├── statements_cashflow.parquet
│   └── filings.parquet          SEC acceptance_datetime lookup
├── results/                     charts, trade logs, metrics.json
├── price_data.parquet           cached prices
├── ff5_data.parquet             cached Fama-French five factors
└── vix_rf_cache.parquet         cached VIX, SPY and risk-free rate
```

`config.py` feeds every module; `regime_aware_backtest.py` imports the ranking engine, the regime detector, the adaptive engine and the options hedge.

</details>

## Known limitations

- **Alpha concentration:** the significant alpha is in 2008-2017; the second half does not reach significance, consistent with compression of the leverage-aversion premium.
- **Parameter count:** about 15 tunable parameters chosen on a single historical path, with no formal sensitivity analysis.
- **Concentration:** 10 stocks carry meaningful idiosyncratic risk.
- **Size exposure:** the positive SMB loading (0.18) means part of the outperformance is the size factor.
- **Universe:** rankings cover the tickers in the fundamental dataset, which may carry partial survivorship bias in screening (held-position delistings are handled).
- **HMM instability:** 4 regimes and 4 features give about 48 parameters on 756 training observations.
- **Options hedge:** portfolio-level SPY puts, not single-stock; idiosyncratic blowups are not hedged.

## Working paper

A short write-up of this study is in the repository as a working paper (`paper/paper_regime_aware_backtest.pdf`; not peer reviewed).

Dependencies: pandas, numpy, yfinance, matplotlib, hmmlearn, scikit-learn, statsmodels, pandas-datareader, scipy, tqdm.

## License

Code: [MIT](LICENSE). Cached data come from SEC EDGAR, Yahoo Finance and the Kenneth R. French Data Library and stay under those sources' terms.

<br>

<p align="center"><sub>Tanishk Yadav · MS Financial Engineering, New York University · <a href="https://www.tanishkyadav.me">tanishkyadav.me</a><br>Research software, not investment advice.</sub></p>

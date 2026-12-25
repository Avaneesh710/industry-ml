# industry-ml

[![CI](https://github.com/Avaneesh710/industry-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Avaneesh710/industry-ml/actions/workflows/ci.yml)

**Can machine learning predict which US industries will do better next month?**

This project tests that question from raw data to a costed backtest, using 100 years of returns for 49 US industries.

**The short answer: not better than a simple rule.** Four tuned models did no better than "buy last year's winners", and trading costs removed the small advantage they seemed to have.

![Growth of $1 after costs for the market, momentum, lasso and boosted-tree strategies](docs/figures/backtest_wealth.png)

| | |
|---|---|
| **Built with** | PostgreSQL, Python (NumPy, pandas, scikit-learn), Bash, GitHub Actions |
| **Data** | 49 industry portfolios from 1926, Fama-French factors, Federal Reserve (FRED) series |
| **Models** | Ridge, lasso, gradient-boosted trees, neural network, and an ensemble of all four |
| **Tested on** | 440 months the models had never seen, February 1990 to September 2026 |
| **Checked by** | 55 automated tests, run on every change from an empty database |

**Contents:** [Key findings](#key-findings) · [Results](#results) · [How it works](#how-it-works) · [Run it yourself](#run-it-yourself) · [Avoiding look-ahead](#avoiding-look-ahead) · [Limitations](#limitations-and-next-steps) · [Technical details](#technical-details)

## Key findings

1. **No model beats momentum.** The best, the lasso, scores 0.041 against 0.043 for momentum. The difference is not significant (t = −0.2), and momentum is the most important input of every model.
2. **Trading costs remove the models' advantage.** Before costs the lasso has a higher Sharpe ratio than momentum (0.49 against 0.42). It also trades far more, so after costs they tie at 0.35.
3. **Industry momentum is mostly stock momentum.** Its alpha of 9.3% a year falls to 1.7%, which is not significant, once the stock-momentum factor is included.
4. **It is still useful next to the market.** Splitting money equally between momentum and the market gives a Sharpe ratio of 0.71 after costs, against 0.61 for the market alone.
5. **Leaks are easy to miss.** Letting the test year into training made a useless baseline look like the best model in the study (its t-statistic rose from 0.9 to 7.1).

## Results

*Figures use data published up to September 2026. A later run downloads newer data, so its numbers will differ slightly.*

### How accurate are the predictions?

| Model | Information coefficient | t-statistic |
|---|---:|---:|
| **Momentum (baseline)** | **0.043** | **3.2** |
| Lasso | 0.041 | 3.3 |
| Ensemble of four models | 0.040 | 3.3 |
| Gradient-boosted trees | 0.037 | 3.3 |
| Linear regression (baseline) | 0.034 | 2.7 |
| Neural network | 0.030 | 2.8 |
| Ridge | 0.030 | 2.5 |
| Last month's return (baseline) | 0.019 | 1.6 |
| Historical mean (baseline) | 0.008 | 0.9 |

The **information coefficient** is the average monthly rank correlation between predicted and actual returns: 0 is guessing, 1 is perfect. Values near 0.04 are small but typical for return prediction.

### Would it have made money?

Each month, buy the top fifth of industries and sell short the bottom fifth.

| Strategy | Sharpe before costs | Sharpe after costs | 95% interval after costs | Traded per month | Worst fall |
|---|---:|---:|---:|---:|---:|
| *Market (buy and hold)* | *0.61* | *0.61* | *0.25 to 0.99* | *none* | *−54%* |
| Lasso | 0.49 | 0.35 | 0.06 to 0.65 | 1.61 | −40% |
| **Momentum (baseline)** | **0.42** | **0.35** | **0.04 to 0.67** | **0.96** | **−54%** |
| Gradient-boosted trees | 0.49 | 0.33 | 0.04 to 0.61 | 1.87 | −29% |
| Ensemble of four models | 0.44 | 0.29 | −0.03 to 0.62 | 1.70 | −50% |

- **Sharpe ratio:** yearly return above cash, divided by its volatility. Higher is better.
- **Costs:** 0.10% (10 basis points) of every dollar traded.
- **Traded per month:** dollars bought plus dollars sold, with $1 held on each side.
- **Worst fall:** largest drop from a previous peak, before costs.

### The April 2009 momentum crash

As markets rebounded from the financial crisis, momentum lost **36% in one month**. The lasso *gained* 9%: credit spreads were 4.3 standard deviations above their past average, and in those conditions its ranking had almost nothing in common with momentum's. Over the full period, though, that flexibility cost about as much as it saved.

## How it works

```mermaid
flowchart LR
    A[Download<br/>raw data] --> B[(PostgreSQL<br/>raw tables)]
    B --> C[(Monthly features<br/>in SQL)]
    C --> D[Walk-forward<br/>models]
    D --> E[Backtest<br/>with costs]
    E --> F[55 tests]
```

| Stage | What it does | Code |
|---|---|---|
| **Ingest** | Downloads, validates and loads the raw data | [`ingest/`](src/industry_ml/ingest) |
| **Features** | Builds nine features per industry and month with SQL window functions | [`003_features.sql`](sql/003_features.sql) |
| **Factor models** | Measures what drives industry returns, with regressions and PCA | [`factors.py`](src/industry_ml/factors.py) |
| **Baselines** | Scores four simple rules that any model must beat | [`baselines.py`](src/industry_ml/baselines.py) |
| **Models** | Tunes four models and predicts 37 test years, one at a time | [`models.py`](src/industry_ml/models.py) |
| **Backtest** | Turns predictions into portfolios, then applies costs and significance tests | [`backtest.py`](src/industry_ml/backtest.py) |

One command runs every stage and can safely be repeated at any time.

## Run it yourself

**You need:** Python 3.13 or newer, PostgreSQL 18 or newer, Bash (Git Bash on Windows), and a free [FRED API key](https://fredaccount.stlouisfed.org/apikeys).

```bash
# 1. Get the code
git clone https://github.com/Avaneesh710/industry-ml.git
cd industry-ml

# 2. Install it
python -m venv .venv
source .venv/Scripts/activate        # macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps

# 3. Add your passwords and FRED key to .env
cp .env.example .env

# 4. Run everything
bash scripts/run_pipeline.sh
```

It takes a few minutes and ends with `55 passed`. The output is also saved in `logs/`.

## Avoiding look-ahead

A backtest is worthless if a prediction uses information from its own future. Four safeguards are tested directly:

- **Features:** one test deletes all data after a date, rebuilds the features and checks that the values for that date are unchanged.
- **Training:** each model learns only from years before its test year. A fake "spy" model records the months it is given, to prove it.
- **Tuning:** settings are chosen on five validation years, never on the test year.
- **Trading:** a portfolio earns only the return of the month *after* its prediction. Shifting this by one month produced an impossible Sharpe ratio of 9.5, and a test now catches that mistake.

## Limitations and next steps

**Limitations**
- Costs are a flat rate, although trading was more expensive in the 1990s.
- The fee for borrowing shorted stocks is not included.
- The intervals are not corrected for having tested several strategies.

**Next steps**
- **Trade less:** replace an industry only when it moves well out of its group.
- **Use individual stocks:** published machine-learning gains come from thousands of stocks, not 49 portfolios.
- **Correct for multiple testing** when comparing strategies.

## Technical details

Click a heading to open it.

<details>
<summary><b>Data sources and quality checks</b></summary>

<br>

| Source | Contents | Coverage |
|---|---|---|
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | 49 industry portfolios: returns, number of firms, average firm size | Jul 1926 to Sep 2026 |
| Same | Fama-French five factors and the risk-free rate | Jul 1963 to Sep 2026 |
| Same | Momentum factor | Jan 1927 to Sep 2026 |
| [FRED](https://fred.stlouisfed.org/) | Treasury yields, corporate bond yields, consumer prices | 1913 to 2026, by series |

- **No survivorship bias:** the portfolios include firms that later failed.
- **Traceable:** every load records the source's version (CRSP 202609) and a SHA-256 hash of the file.
- **Cross-checked:** weighting the 49 industries by size rebuilds the published market return with a correlation of 0.9996.
- **Safe to reload:** each table is replaced in a single transaction, so a failed load leaves the old data untouched.
- **A real gap:** October 2025 inflation was never published because of the US government shutdown. The last published value is carried forward, as an investor would have done.

</details>

<details>
<summary><b>The nine features</b></summary>

<br>

All features use only information available at the end of month t, to predict month t+1.

| Feature | Meaning | Months used |
|---|---|---|
| `rev_1m` | Last month's return | t |
| `mom_12_1` | Past-year return, skipping the latest month | t−11 to t−1 |
| `mom_36_13` | Longer-term past return | t−35 to t−12 |
| `vol_12` | Volatility over 12 months | t−11 to t |
| `beta_60` | Sensitivity to the market over 60 months | t−59 to t |
| `log_cap` | Log of the industry's market value | start of t |
| `term_spread` | 10-year minus 3-month Treasury yield | t |
| `credit_spread` | Baa minus Aaa corporate bond yield | t |
| `infl_lag1` | Inflation, lagged for its publication delay | t−1 |

The features are also rebuilt independently in pandas, and the two versions must agree.

</details>

<details>
<summary><b>What drives industry returns: factor models and PCA</b></summary>

<br>

- **The market dominates.** One principal component explains 58% of the variation across industries. Only 3 of 49 components stand clearly above random noise (Marchenko-Pastur law).
- **Risk is not rewarded as the CAPM predicts.** Average return is almost unrelated to beta: a slope of 0.02% a month, against a predicted 0.61%.
- **More factors explain more variance, but not average returns.** Going from the CAPM to five factors raises average R² from 0.53 to 0.60, yet industries with a significant alpha rise from 5 to 15 of 49.

Regression and Newey-West standard errors are written in NumPy and match statsmodels to 10 significant figures.

| Average return against beta | Eigenvalues against random noise |
|---|---|
| ![Average excess return against CAPM beta for 49 industries](docs/figures/security_market_line.png) | ![Eigenvalues of the industry correlation matrix against the Marchenko-Pastur noise band](docs/figures/eigenvalue_spectrum.png) |

</details>

<details>
<summary><b>How the models are trained and compared</b></summary>

<br>

- **Target:** next month's return relative to the average industry, because the goal is ranking, not timing the market.
- **Inputs:** features are converted to ranks within each month, which limits the effect of extreme values.
- **Economic conditions:** ridge, lasso and the network also receive each feature multiplied by three economic indicators, which gives 24 inputs. The trees receive the indicators directly.
- **Walk-forward testing:** train on the past, tune on the next five years, refit, predict one new year, then move forward a year. This is repeated for all 37 test years, 1990 to 2026.
- **Training data** starts in July 1969, the first month in which all 49 industries exist.
- **Ridge** is written from its formula and checked against scikit-learn.
- **Comparison with momentum:** a paired, month-by-month test with Newey-West standard errors.

![Cumulative information coefficient of the four baselines since 1990](docs/figures/cumulative_ic.png)

</details>

<details>
<summary><b>How the backtest works</b></summary>

<br>

- **Portfolio:** $1 long in the top fifth and $1 short in the bottom fifth, equally weighted and rebalanced monthly.
- **Turnover:** measured from where the weights have drifted to by the end of the month, not from where they started.
- **Costs:** tested from 0 to 50 basis points. Momentum would break even at 62, the lasso at 36.
- **Significance:** 5,000 resampled histories from a block bootstrap, using the same months for every strategy. The 95% interval for the lasso's Sharpe ratio minus momentum's is −0.21 to +0.21.
- **After publication:** momentum's return fell from 13.6% a year in the 1990s to 4.7% from 2000. The change is not significant (t = −1.6), and the market's return fell too.

</details>

<details>
<summary><b>Tests and continuous integration</b></summary>

<br>

| File | Tests | What it checks |
|---|---:|---|
| `test_db.py` | 2 | Database connection and schemas |
| `test_french_parser.py` | 5 | File parser, against a hand-written sample |
| `test_raw_data.py` | 8 | Completeness, units and agreement between sources |
| `test_features.py` | 6 | Panel structure, independent rebuild, no look-ahead |
| `test_factors.py` | 8 | Regressions against statsmodels, PCA properties |
| `test_eval.py` | 11 | Ranks, train and test boundaries, metrics, baselines |
| `test_models.py` | 7 | Ridge against scikit-learn, no training on test years |
| `test_backtest.py` | 8 | Weights, turnover, drawdown, bootstrap, timing |

[GitHub Actions](.github/workflows/ci.yml) checks the code style, then runs the full pipeline from an empty PostgreSQL 19 database on Python 3.13 and 3.15. Raw data is cached for a calendar month, so each month's first run also tests the code against newly published data.

</details>

<details>
<summary><b>Project structure</b></summary>

<br>

```
industry-ml/
├── .github/workflows/ci.yml   # continuous integration
├── scripts/                   # database setup, feature refresh, full pipeline
├── sql/                       # tables, features and results, applied in order
├── src/industry_ml/
│   ├── ingest/                # download, parse and load raw data
│   ├── factors.py             # regressions, factor models, PCA
│   ├── evaluation.py          # walk-forward splits and scoring
│   ├── baselines.py           # simple rules to beat
│   ├── models.py              # machine-learning models
│   ├── backtest.py            # portfolios, costs, significance
│   ├── db.py                  # database connection
│   └── results.py             # saving results tables
├── tests/                     # 55 tests
├── notebooks/                 # exploration of the factor results
└── docs/figures/              # charts used here
```

</details>

<details>
<summary><b>References</b></summary>

<br>

- Daniel and Moskowitz (2016), "Momentum Crashes", *Journal of Financial Economics*
- Fama and French (2015), "A Five-Factor Asset Pricing Model", *Journal of Financial Economics*
- Frazzini and Pedersen (2014), "Betting Against Beta", *Journal of Financial Economics*
- Friedman (2001), "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics*
- Gu, Kelly and Xiu (2020), "Empirical Asset Pricing via Machine Learning", *Review of Financial Studies*
- Laloux, Cizeau, Bouchaud and Potters (1999), "Noise Dressing of Financial Correlation Matrices", *Physical Review Letters*
- Moskowitz and Grinblatt (1999), "Do Industries Explain Momentum?", *Journal of Finance*
- Newey and West (1987), "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix", *Econometrica*
- Politis and Romano (1994), "The Stationary Bootstrap", *Journal of the American Statistical Association*
- Tibshirani (1996), "Regression Shrinkage and Selection via the Lasso", *Journal of the Royal Statistical Society B*

</details>

---

**Author:** Avaneesh Subramanian · [GitHub](https://github.com/Avaneesh710)

Industry and factor data are from the Kenneth R. French Data Library. This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of St. Louis. Raw data is downloaded by the pipeline and is not stored in this repository.

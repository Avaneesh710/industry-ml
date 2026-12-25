# industry-ml

**Predicting which US industries will outperform next month, with a PostgreSQL data pipeline, factor models and machine learning.**

The project ingests 100 years of returns for 49 US industry portfolios (July 1926 to September 2026), builds point-in-time features in SQL, studies the return structure with factor regressions and principal component analysis, and tests simple baselines and four machine-learning models in a leak-proof walk-forward framework. The predictions are then turned into long-short portfolios and backtested with trading costs, bootstrap confidence intervals and factor attribution. Everything runs from one command and is checked by 54 automated tests, including tests that no feature uses information from the future and that each portfolio earns only the month after its prediction.

> **Status:** the data pipeline, feature engineering, factor analysis, evaluation framework, baselines, machine-learning models and portfolio backtest are complete. Continuous integration is in progress. See the [roadmap](#roadmap).

## Key findings so far

- **The market dominates industry returns.** One principal component explains 58% of the variation across the 49 industries and correlates 0.96 with the market factor. Random matrix theory (the Marchenko-Pastur law) shows only 3 components stand clearly above sampling noise.
- **The CAPM's central prediction fails for industries.** Across industries, beta is almost unrelated to average return (slope 0.02% per month per unit of beta, against the 0.61% the CAPM predicts): the low-beta anomaly.
- **More factors explain more variance but price industries worse.** Average R² rises from 0.53 (CAPM) to 0.60 (Fama-French five-factor model), yet significant alphas rise from 5 to 15 of 49, against about 2.5 expected by chance.
- **Momentum is the baseline to beat.** Ranking industries by their past-year return gives an out-of-sample information coefficient of 0.043 (t = 3.2) and a top-minus-bottom quintile spread of 0.60% a month before costs, from 1990 to 2026. A linear model on all six features does worse (IC 0.034).
- **Leakage is easy to commit and invisible in the results.** Letting the test year into training made a useless baseline look like the best model in the study (t-statistic 0.9 rising to 7.1). The walk-forward code and tests are built to prevent this.
- **Machine learning does not beat momentum here.** Ridge, lasso, gradient-boosted trees and a neural network, each tuned on validation years, reach ICs of 0.030 to 0.041 against momentum's 0.043; a paired test finds no model significantly different from momentum (best: lasso, −0.001, t = −0.2). Every model relies mainly on momentum. Through their credit-spread interactions the models largely avoided momentum's April 2009 crash (lasso long-short +9.1% against momentum's −35.6%), but over the full period that flexibility cost about as much as it saved. With 49 industries and only a few independent return drivers, there is too little signal for flexible models to exploit.
- **Trading costs remove the models' apparent edge.** Before costs, the lasso and boosted trees have higher Sharpe ratios than momentum (0.49 against 0.42). They also trade almost twice as much, so at 10 basis points per unit traded all three land between 0.33 and 0.35, below the market's 0.61. A block bootstrap cannot separate any model from momentum (lasso minus momentum: 95% interval −0.21 to +0.21).
- **Industry momentum is largely stock momentum.** Its alpha is 9.3% a year against the Fama-French five factors (t = 3.6), but 1.7% (t = 1.1) once the stock-momentum factor is included. Its average return fell from 13.6% a year in the 1990s to 4.7% from 2000, after the effect was published in 1999, but the change is not statistically significant (t = −1.6) and the market's return fell over the same periods too.

## Pipeline

```mermaid
flowchart LR
    A[Ken French<br/>Data Library] --> C[Download and cache<br/>data/raw/]
    B[FRED API] --> C
    C --> D[Parse and validate<br/>Python]
    D -->|atomic COPY| E[(raw schema<br/>5 tables)]
    E -->|SQL window functions| F[(features.panel<br/>33,593 rows)]
    E --> G[Factor models and PCA<br/>NumPy]
    F --> H[Walk-forward evaluation<br/>baselines and ML models]
    G --> I[(results schema)]
    H --> I
    I --> K[Portfolio backtest<br/>costs, bootstrap, attribution]
    K --> I
    I --> J[pytest: 54 tests]
```

`bash scripts/run_pipeline.sh` runs every stage in order (database setup, ingestion, feature refresh, factor models, baselines, machine-learning models, portfolio backtest, tests) and writes a timestamped log to `logs/`. Every stage is idempotent, so the pipeline can be re-run safely at any time.

## Data

| Source | Contents | Coverage |
|---|---|---|
| [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) | 49 industry portfolios: value- and equal-weighted monthly returns, number of firms, average firm size | Jul 1926 to Sep 2026 |
| Same | Fama-French five factors and the risk-free rate; momentum factor | Jul 1963 and Jan 1927 to Sep 2026 |
| [FRED](https://fred.stlouisfed.org/) (official API) | 10-year and 3-month Treasury yields, Moody's Aaa and Baa corporate bond yields, CPI | 1913 to 2026, by series |

Industry portfolios are rebuilt from all listed stocks every month, including firms that later failed, so the data is free of survivorship bias. Each load records the source's data vintage (CRSP 202609) and a SHA-256 hash of the file in `raw.load_log`, so any change in results can be traced to a change in data or in code.

Data quality is checked rather than assumed. For example, cap-weighting the 49 industries rebuilds the Fama-French market return with correlation 0.9996, which verifies units, month alignment and the meaning of the firm-size field in one test. October 2025 CPI was never published because of the US government shutdown; the inflation feature carries the last published value forward, which is what an investor would have known at the time.

## Methodology

### 1. Ingestion (`src/industry_ml/ingest/`, `sql/002_raw_tables.sql`)
Downloads are cached and written atomically. A parser splits Ken French's multi-table CSV files into tidy long-format tables. Each table is replaced inside a single transaction using PostgreSQL `COPY`, so a failed load leaves the previous data untouched. Constraints enforce units (returns as decimals between −100% and +500%), one row per month and industry, and logical rules such as "an industry has a return if and only if it has firms".

### 2. Features (`sql/003_features.sql`)
Built with SQL window functions over each industry's history, using only information available at the end of month t to predict month t+1:

| Feature | Definition | Months used |
|---|---|---|
| `rev_1m` | latest monthly return | t |
| `mom_12_1` | compounded return, skipping the latest month | t−11 to t−1 |
| `mom_36_13` | long-term past return | t−35 to t−12 |
| `vol_12` | standard deviation of monthly returns | t−11 to t |
| `beta_60` | rolling regression slope on the market | t−59 to t |
| `log_cap` | log of industry market value | start of t |
| `term_spread`, `credit_spread` | GS10 − TB3MS, BAA − AAA | t |
| `infl_lag1` | log CPI inflation, lagged for the publication delay | t−1 |

Every window function is guarded so a missing month produces NULL rather than a silently shortened window. The result is stored as a materialised view, refreshed after each ingestion. Two tests guard against look-ahead: an independent re-implementation of every rolling feature in pandas, and a truncation test that deletes all data after a cutoff, rebuilds the panel inside a rolled-back transaction, and checks the cutoff month's features are unchanged. Both were mutation-tested by planting a deliberate leak.

### 3. Factor models and PCA (`src/industry_ml/factors.py`)
Least squares and Newey-West (HAC) standard errors are implemented directly in NumPy and verified against statsmodels to 10 significant figures. Each industry is regressed on the CAPM, the Fama-French five-factor model, and five factors plus momentum (147 regressions over 687 months). PCA of the 49 × 49 correlation matrix is compared with the Marchenko-Pastur noise band and with a permutation test that shuffles each industry in time.

### 4. Evaluation framework (`src/industry_ml/evaluation.py`)
- **Target:** next-month excess return, demeaned across industries each month, because the goal is ranking industries, not timing the market.
- **Features:** rank-transformed to [−1, 1] within each month, which is robust to fat tails and cannot leak information across months.
- **Splits:** walk-forward with an expanding training window, five validation years and one test year, refitted annually from 1990 to 2026 (37 folds).
- **Metrics:** monthly Spearman information coefficient (IC) and its t-statistic, top-minus-bottom quintile spread, and out-of-sample R² against a zero forecast.

### 5. Machine-learning models (`src/industry_ml/models.py`)
Inputs are the six ranked features plus 18 interactions with past-only macro z-scores (for the linear models and the network), or the six ranked features plus raw macro values (for the trees). Ridge regression is implemented in closed form and checked against scikit-learn; the lasso, histogram gradient boosting and a two-layer neural network (averaged over three seeds) use scikit-learn. For every fold, each model's hyperparameters are chosen by validation IC, then the model is refitted on all prior data. Permutation importance and a paired IC-difference test against momentum (Newey-West t-statistic) are reported, and an equal-weighted ensemble averages the four models' within-month ranks. A "spy" model test proves no fit ever sees validation or test months.

### 6. Portfolio backtest (`src/industry_ml/backtest.py`)
- **Portfolio:** each month, $1 long the top-quintile industries and $1 short the bottom quintile, equally weighted and held for the month after the prediction.
- **Costs:** turnover is measured from the weights each leg has drifted to by month end, and every unit traded is charged 0 to 50 basis points (10 is the headline).
- **Significance:** 95% intervals for each Sharpe ratio, and for its difference from momentum's, come from a stationary block bootstrap (5,000 resamples, mean block 12 months). All strategies share the same resampled months, so the differences are paired.
- **Attribution:** returns are regressed on the CAPM, five-factor and five-factor-plus-momentum models with Newey-West standard errors.
- **Subperiods:** returns are compared before and after 2000 (industry momentum was published in 1999), and between bull and bear markets, where a bear market means a negative market return over the previous 24 months.

## Results so far

### Prediction accuracy

Out-of-sample predictions, February 1990 to September 2026 (440 months), sorted by mean IC:

| Model | Mean IC | IC t-stat | Long-short spread before costs (% per month) | Spread t-stat |
|---|---:|---:|---:|---:|
| Momentum (12-1), baseline | 0.043 | 3.2 | 0.60 | 2.5 |
| Lasso | 0.041 | 3.3 | 0.58 | 2.9 |
| Ensemble of four models | 0.040 | 3.3 | 0.51 | 2.7 |
| Gradient-boosted trees | 0.037 | 3.3 | 0.56 | 3.0 |
| Pooled OLS on 6 ranked features, baseline | 0.034 | 2.7 | 0.43 | 2.1 |
| Neural network | 0.030 | 2.8 | 0.43 | 2.4 |
| Ridge | 0.030 | 2.5 | 0.28 | 1.5 |
| Last month's return, baseline | 0.019 | 1.6 | 0.37 | 1.9 |
| Industry historical mean, baseline | 0.008 | 0.9 | 0.00 | 0.0 |

No model's IC is significantly different from momentum's in a paired, month-by-month test, and permutation importance shows momentum is the main input of every model.

![Cumulative information coefficient of the four baselines since 1990](docs/figures/cumulative_ic.png)

Momentum's signal is real but noisy: its monthly IC has a standard deviation of 0.28 and is positive in only 55% of months. In April 2009, as markets rebounded from the financial crisis, its IC was −0.84 and the long-short strategy lost 36% in a single month, a well-documented "momentum crash". The machine-learning models largely sidestepped that month: credit spreads were 4.3 standard deviations above their past average, and the credit-spread interactions made their rankings almost uncorrelated with momentum's.

### Portfolio backtest

Long-short quintile portfolios held from February 1990 to September 2026 (440 months), sorted by Sharpe ratio after costs of 10 basis points per unit traded:

| Strategy | Sharpe before costs | Sharpe after costs | 95% interval after costs | Turnover per month | Break-even cost (bps) | Max drawdown before costs |
|---|---:|---:|---:|---:|---:|---:|
| Market, long only (reference) | 0.61 | 0.61 | 0.25 to 0.99 | n/a | n/a | −54% |
| Lasso | 0.49 | 0.35 | 0.06 to 0.65 | 1.61 | 36 | −40% |
| Momentum (12-1) | 0.42 | 0.35 | 0.04 to 0.67 | 0.96 | 62 | −54% |
| Gradient-boosted trees | 0.49 | 0.33 | 0.04 to 0.61 | 1.87 | 30 | −29% |
| Ensemble of four models | 0.44 | 0.29 | −0.03 to 0.62 | 1.70 | 30 | −50% |

Turnover is the amount bought plus the amount sold per $1 in each leg, so 4 would mean replacing the whole portfolio. The break-even cost is the cost per unit traded at which the average return falls to zero. The remaining strategies have Sharpe ratios of 0.22 or less after costs.

![Growth of $1 after costs for the market, momentum, lasso and boosted-tree strategies](docs/figures/backtest_wealth.png)

The long-short strategies are still useful alongside the market: momentum's correlation with it is −0.14, so a portfolio split equally between the two has a Sharpe ratio of 0.77 before costs and 0.71 after them, against 0.61 for the market alone.

**Limitations.** Costs are a flat rate per unit traded, although trading was more expensive in the 1990s than today, and the fee for borrowing shorted stocks is not included. The intervals are not corrected for having tested several strategies on the same data.

### Return structure

![Security market line: average excess return against CAPM beta for 49 industries](docs/figures/security_market_line.png)

![Eigenvalues of the industry correlation matrix against the Marchenko-Pastur noise band](docs/figures/eigenvalue_spectrum.png)

## Project structure

```
industry-ml/
├── scripts/
│   ├── init_db.sh            # create role, database and apply sql/ migrations
│   ├── refresh_features.sh   # rebuild the materialised feature panel
│   └── run_pipeline.sh       # run every stage and log the output
├── sql/
│   ├── 001_schemas.sql       # raw, features, results schemas
│   ├── 002_raw_tables.sql    # raw tables with constraints and load log
│   ├── 003_features.sql      # feature views and materialised panel
│   ├── 004_results.sql       # factor model and PCA results
│   ├── 005_predictions.sql   # out-of-sample predictions and scores
│   ├── 006_models.sql        # tuning records and feature importance
│   └── 007_backtest.sql      # portfolio returns, summary statistics, factor attribution
├── src/industry_ml/
│   ├── db.py                 # connection helpers
│   ├── ingest/               # download, parse and load raw data
│   ├── factors.py            # OLS, Newey-West, factor models, PCA
│   ├── evaluation.py         # rank features, walk-forward folds, metrics
│   ├── baselines.py          # benchmark predictors
│   ├── models.py             # ridge, lasso, boosted trees, neural network
│   ├── backtest.py           # long-short portfolios, costs, bootstrap, attribution
│   └── results.py            # write results tables
├── tests/                    # 54 pytest tests
├── notebooks/04_explore.ipynb
├── docs/figures/
├── pyproject.toml
└── requirements*.txt         # pinned with pip-tools
```

## Running it

**Requirements:** Python 3.13 or newer (tested on 3.13 and 3.15), PostgreSQL 18, Git Bash (on Windows) or any Bash shell, and a free [FRED API key](https://fredaccount.stlouisfed.org/apikeys).

```bash
git clone https://github.com/Avaneesh710/industry-ml.git
cd industry-ml
python -m venv .venv
source .venv/Scripts/activate        # macOS or Linux: source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
cp .env.example .env                 # then set the passwords and FRED_API_KEY
bash scripts/run_pipeline.sh
```

The first run downloads about 1 MB of data; later runs use the cache. A successful run takes a few minutes (the models stage is the slowest) and ends with `54 passed`. Tests can also be run on their own with `pytest -q` once the pipeline has populated the database.

## Testing

| File | Tests | What it checks |
|---|---:|---|
| `test_db.py` | 2 | database connection and schemas |
| `test_french_parser.py` | 5 | parser against a hand-written sample file |
| `test_raw_data.py` | 8 | data quality: completeness, units, market rebuild, cross-source agreement |
| `test_features.py` | 6 | panel structure, pandas re-implementation, no look-ahead |
| `test_factors.py` | 8 | OLS against simulated data and statsmodels, PCA properties, noise band |
| `test_eval.py` | 10 | rank transform, fold boundaries, metrics, baselines use only the past |
| `test_models.py` | 7 | ridge against scikit-learn, lasso sparsity, past-only z-scores, fold isolation (spy), saved results |
| `test_backtest.py` | 8 | portfolio weights, turnover with drift, drawdown, bootstrap blocks, factor regression, holding-month timing, saved results |

## Roadmap

- [x] 1. Project setup: virtual environment, PostgreSQL schemas, scripts
- [x] 2. Ingestion with constraints, atomic loads and data-quality tests
- [x] 3. Point-in-time features with SQL window functions and look-ahead tests
- [x] 4. Factor models (CAPM, Fama-French) and PCA with random matrix theory
- [x] 5. Prediction framework: walk-forward splits, IC scoring, baselines
- [x] 6. Models: ridge and lasso, gradient-boosted trees, a small neural network, tuned on validation years
- [x] 7. Portfolio backtest: Sharpe ratio, drawdowns, turnover, transaction costs, bootstrap significance, factor attribution
- [ ] 8. Continuous integration with GitHub Actions and a PostgreSQL service

## References

- Gu, Kelly and Xiu (2020), "Empirical Asset Pricing via Machine Learning", *Review of Financial Studies*
- Moskowitz and Grinblatt (1999), "Do Industries Explain Momentum?", *Journal of Finance*
- Fama and French (2015), "A Five-Factor Asset Pricing Model", *Journal of Financial Economics*
- Frazzini and Pedersen (2014), "Betting Against Beta", *Journal of Financial Economics*
- Laloux, Cizeau, Bouchaud and Potters (1999), "Noise Dressing of Financial Correlation Matrices", *Physical Review Letters*
- Newey and West (1987), *Econometrica*
- Daniel and Moskowitz (2016), "Momentum Crashes", *Journal of Financial Economics*
- Tibshirani (1996), "Regression Shrinkage and Selection via the Lasso", *Journal of the Royal Statistical Society B*
- Friedman (2001), "Greedy Function Approximation: A Gradient Boosting Machine", *Annals of Statistics*
- Politis and Romano (1994), "The Stationary Bootstrap", *Journal of the American Statistical Association*

## Data acknowledgements

Industry portfolio and factor data are from the Kenneth R. French Data Library. This product uses the FRED® API but is not endorsed or certified by the Federal Reserve Bank of St. Louis. Raw data files are not stored in this repository; the pipeline downloads them.

## Author

Avaneesh Subramanian · [GitHub](https://github.com/Avaneesh710)

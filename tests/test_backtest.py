""" 
Most of the functions are tested on tiny portfolios where the answer can be worked out by hand,
 so a test failure points straight at the arithmetic:

Weights: ten industries give +0.5 on the best two and −0.5 on the worst two, adding to zero, with $1 in each leg.

Turnover: building from cash costs 2, holding still with equal returns costs 0, flipping both legs costs 4;
 and the "a doubles" example costs exactly 1/3.

Drawdown: the $1 → $1.10 → $0.55 → $0.66 path from gives −50%.

Bootstrap: about 1 step in 10 starts a new run when the mean block is 10, and the same seed gives the same resamples.

Attribution: on made-up data with a known alpha and known loadings, the regression gets them back.

The two remaining tests read the database. The most valuable one is a cross-check between independent code paths: 
 the backtest computes returns from realised industry returns in the holding month,
 while long_short_returns used each prediction row's target. If the timing were off by a month in either, they would disagree. 
 The last test checks the saved results are complete and consistent: same months for every strategy,
 costs always lowering a trading strategy's Sharpe ratio, and every bootstrap interval containing its own estimate.
"""

"""Checks on portfolio construction, turnover, drawdowns, the bootstrap,
factor attribution, and the saved backtest results."""

import numpy as np
import pandas as pd
import pytest

from industry_ml.backtest import (
    BENCHMARK,
    bootstrap_indices,
    max_drawdown,
    quintile_weights,
    run_strategy,
)
from industry_ml.db import read_sql
from industry_ml.factors import ols


def test_weights_are_long_one_dollar_and_short_one_dollar():
    # Ten industries: quintiles of two. The two best get +0.5, the two worst -0.5.
    predictions = pd.Series(np.arange(10.0), index=list("abcdefghij"))
    w = quintile_weights(predictions)
    assert w[["i", "j"]].tolist() == [0.5, 0.5]
    assert w[["a", "b"]].tolist() == [-0.5, -0.5]
    assert w.sum() == pytest.approx(0.0)  # self-financing: longs paid for by shorts
    assert w.abs().sum() == pytest.approx(2.0)  # $1 in each leg

def toy_portfolio(weights_rows, returns_rows):
    months = pd.date_range("2000-01-01", periods=len(weights_rows), freq="MS")
    columns = list("abcd")
    weights = pd.DataFrame(weights_rows, index=months, columns=columns)
    returns = pd.DataFrame(returns_rows, index=months, columns=columns)
    return run_strategy(weights, returns)


def test_turnover_counts_trades_needed_to_rebalance():
    hold = [0.5, 0.5, -0.5, -0.5]  # long a and b, short c and d
    flip = [-0.5, -0.5, 0.5, 0.5]  # the exact opposite
    flat = [0.01, 0.01, 0.01, 0.01]  # every industry earns 1%: no weight drifts
    result = toy_portfolio([hold, hold, flip], [flat, flat, flat])
    # Month 1: build both legs from cash (2). Month 2: nothing has drifted,
    # nothing to trade (0). Month 3: sell both longs, buy two new longs, and
    # the same on the short side (4).
    assert result["turnover"].tolist() == pytest.approx([2.0, 0.0, 4.0])


def test_unequal_returns_cause_drift_and_some_trading():
    hold = [0.5, 0.5, -0.5, -0.5]
    # a doubles and b is flat, so the long leg ends month 1 as 2/3 a, 1/3 b.
    # Back to 1/2 each: sell 1/6 of a, buy 1/6 of b, which is 1/3 traded.
    returns = [[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
    result = toy_portfolio([hold, hold], returns)
    assert result["turnover"].iloc[1] == pytest.approx(1 / 3)
    # Gross return in month 1: 0.5 x 100% on a, nothing elsewhere.
    assert result["gross"].iloc[0] == pytest.approx(0.5)

def test_max_drawdown_by_hand():
    # $1 -> 1.10 -> 0.55 -> 0.66: the worst fall from a peak is 1.10 -> 0.55.
    assert max_drawdown(pd.Series([0.10, -0.50, 0.20])) == pytest.approx(-0.5)


def test_bootstrap_uses_runs_of_consecutive_months():
    rng = np.random.default_rng(0)
    index = bootstrap_indices(n=200, resamples=400, mean_block=10, rng=rng)
    assert index.min() >= 0 and index.max() < 200
    # A step either continues the run (next month, wrapping 199 -> 0) or jumps.
    continues = index[:, 1:] == (index[:, :-1] + 1) % 200
    # Jumps happen with probability 1/10 (a jump can land on the next month by
    # chance, 1 time in 200, which this test can ignore).
    assert 1 - continues.mean() == pytest.approx(0.1, abs=0.01)
    # Same seed, same resamples: results can be reproduced exactly.
    again = bootstrap_indices(200, 400, 10, np.random.default_rng(0))
    assert (index == again).all()


def test_attribution_recovers_known_alpha_and_loadings():
    # A made-up strategy: 0.2% a month of alpha, 0.8 x the momentum factor,
    # 0.3 x the market, plus noise. The regression should get these back.
    rng = np.random.default_rng(3)
    n = 2000
    mom, mkt = rng.normal(0.005, 0.04, n), rng.normal(0.006, 0.045, n)
    r = 0.002 + 0.8 * mom + 0.3 * mkt + rng.normal(0, 0.01, n)
    result = ols(r, np.column_stack([np.ones(n), mkt, mom]))
    assert result.coef == pytest.approx([0.002, 0.3, 0.8], abs=0.01)


@pytest.fixture(scope="module")
def saved():
    summary = read_sql("SELECT model, metric, value FROM results.backtest_summary")
    return summary.pivot(index="model", columns="metric", values="value")


def test_gross_returns_match_the_spread_scored_earlier(saved):
    # Independent check of the timing: the backtest uses realised returns in
    # the holding month, while evaluation.py used each prediction row's target.
    # If either were shifted by a month, these would disagree.
    scores = read_sql("SELECT model, value FROM results.model_scores WHERE metric = 'spread_mean'")
    for model, spread in scores.itertuples(index=False):
        assert saved.loc[model, "gross_ann_return"] / 12 == pytest.approx(spread, abs=1e-12)


def test_results_are_complete(saved):
    monthly = read_sql("SELECT model, count(*) AS n FROM results.portfolio_returns GROUP BY model")
    assert monthly["n"].nunique() == 1  # every strategy covers the same months
    assert BENCHMARK in saved.index and "market" in saved.index
    # Costs can only lower the Sharpe ratio of a strategy that trades.
    traders = saved.index.drop("market")
    assert (saved.loc[traders, "net_sharpe"] < saved.loc[traders, "gross_sharpe"]).all()
    # Every bootstrap interval contains its own point estimate.
    assert (saved["gross_sharpe_ci_low"] < saved["gross_sharpe"]).all()
    assert (saved["gross_sharpe"] < saved["gross_sharpe_ci_high"]).all()
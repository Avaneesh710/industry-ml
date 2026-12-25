"""Turn each model's predictions into a monthly long-short portfolio and
measure it the way an investor would: returns after trading costs, risk,
drawdowns, statistical significance, exposure to known factors, and how the
strategy behaved before and after its idea was published and in bear markets.

Usage: python -m industry_ml.backtest
"""

import numpy as np
import pandas as pd

from industry_ml.db import get_connection, read_sql
from industry_ml.factors import MODELS as FACTOR_SETS
from industry_ml.factors import ols
from industry_ml.results import replace_rows

GROUPS = 5  # quintiles: buy the top fifth of industries, sell the bottom fifth
MONTHS_PER_YEAR = 12

# Trading cost per unit of money traded, one way, in basis points
# (1 basis point = 0.01% = 0.0001). Every strategy is measured at each level.
COST_BPS = [0, 5, 10, 25, 50]
HEADLINE_COST_BPS = 10  # the level used for "net" returns in the summary

# Stationary bootstrap settings: 5,000 resampled histories, built from blocks
# of consecutive months whose average length is 12.
RESAMPLES = 5000
MEAN_BLOCK = 12
SEED = 0

# Moskowitz and Grinblatt's paper on industry momentum was published in
# August 1999, so 2000 is the first full year after publication.
PUBLICATION = pd.Timestamp("2000-01-01")

# Daniel and Moskowitz's bear-market flag: the market's cumulative return over
# the previous 24 months is negative.
BEAR_LOOKBACK = 24

BENCHMARK = "mom_12_1"  # every strategy is compared with plain momentum

def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Predictions, realised returns and factor returns, each indexed by the
    month in which the position is HELD (one month after the prediction)."""
    predictions = read_sql(
        "SELECT model, month, industry, prediction FROM results.predictions"
    )
    # A prediction made with data up to the end of month t is acted on at the
    # end of month t, so the portfolio is held, and earns its return, in t+1.
    # MonthBegin(1) moves 1990-01-01 to 1990-02-01.
    predictions["held"] = pd.to_datetime(predictions["month"]) + pd.offsets.MonthBegin(1)

    returns = read_sql(
        "SELECT month, industry, ret FROM features.industry_returns "
        "WHERE month >= %(start)s",
        {"start": predictions["held"].min().date()},
    )
    returns["month"] = pd.to_datetime(returns["month"])
    # One row per month, one column per industry: the same layout as the weights.
    returns = returns.pivot(index="month", columns="industry", values="ret")

    factors = read_sql(
        "SELECT month, f.mkt_rf, f.smb, f.hml, f.rmw, f.cma, m.mom "
        "FROM raw.ff5_factors AS f JOIN raw.ff_momentum AS m USING (month) "
        "ORDER BY month"
    )
    factors["month"] = pd.to_datetime(factors["month"])
    return predictions, returns, factors.set_index("month")


def quintile_weights(predictions: pd.Series) -> pd.Series:
    """One month's portfolio: +1/n on each of the n top-quintile industries,
    -1/n on each bottom-quintile industry, zero on the rest."""
    # The same grouping as long_short_returns in evaluation.py: percentile
    # rank within the month, then ceil(percentile x 5) gives groups 1 to 5.
    group = np.ceil(predictions.rank(pct=True) * GROUPS)
    top, bottom = group == GROUPS, group == 1
    weights = pd.Series(0.0, index=predictions.index)
    weights[top] = 1.0 / top.sum()
    weights[bottom] = -1.0 / bottom.sum()
    return weights

def drifted(leg: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Where one leg's weights have moved to by the END of each month.

    A position that earns 10% grows by 10%, so winners end the month with a
    bigger share of the leg than they started with. Rescaling so each row
    sums to 1 gives the leg's weights just before the next rebalance."""
    grown = leg * (1 + returns)
    return grown.div(grown.sum(axis=1), axis=0)


def run_strategy(weights: pd.DataFrame, returns: pd.DataFrame) -> pd.DataFrame:
    """Gross return and turnover of a portfolio, one row per holding month."""
    returns = returns.loc[weights.index, weights.columns]
    # Long-short return: sum over industries of weight x return. The weights
    # add up to zero (+1 long, -1 short), so this is a return on a
    # self-financing position, which is already an excess return.
    gross = (weights * returns).sum(axis=1)

    # Turnover: how much must be bought and sold at the start of each month
    # to move from last month's drifted weights to this month's targets,
    # summed over both legs. Each leg is $1, so replacing every holding in
    # one leg trades 2 (sell $1, buy $1) and replacing both legs trades 4.
    traded = pd.Series(0.0, index=weights.index)
    for leg in (weights.clip(lower=0), (-weights).clip(lower=0)):
        before = drifted(leg, returns).shift(1)  # holdings carried in from last month
        traded += (leg - before).abs().sum(axis=1)
    # The first month has no previous holdings (shift(1) leaves NaN there, which
    # sum() would skip), so set it by hand: buy $1 of the long leg and short $1.
    traded.iloc[0] = 2.0
    return pd.DataFrame({"gross": gross, "turnover": traded})


def net_returns(strategy: pd.DataFrame, cost_bps: float) -> pd.Series:
    # Each unit traded costs cost_bps basis points: net = gross - cost x turnover.
    return strategy["gross"] - cost_bps / 1e4 * strategy["turnover"]

def max_drawdown(returns: pd.Series) -> float:
    """Largest fall from a previous peak in the value of $1 invested."""
    wealth = (1 + returns).cumprod()  # value of $1 after each month, compounding
    return float((wealth / wealth.cummax() - 1).min())  # cummax: the highest value so far


def performance(returns: pd.Series) -> dict[str, float]:
    """Annualised summary statistics of a monthly return series."""
    mean, sd, n = returns.mean(), returns.std(), len(returns)
    return {
        "ann_return": mean * MONTHS_PER_YEAR,  # 12 monthly means add up to a yearly mean
        "ann_vol": sd * np.sqrt(MONTHS_PER_YEAR),  # independent months: variance x 12, so sd x sqrt(12)
        "sharpe": mean / sd * np.sqrt(MONTHS_PER_YEAR),  # the two together give sqrt(12)
        "t_stat": mean / (sd / np.sqrt(n)),  # is the mean return different from zero?
        "max_drawdown": max_drawdown(returns),
        "skew": float(returns.skew()),  # negative: rare large losses
        "worst_month": float(returns.min()),
    }

def bootstrap_indices(n: int, resamples: int, mean_block: int, rng) -> np.ndarray:
    """Stationary bootstrap (Politis and Romano, 1994): each row is one
    resampled history of n month numbers, made of runs of consecutive months.

    Each month either continues the current run (move on to the next month,
    wrapping round from the last month to the first) or, with probability
    1 / mean_block, jumps to a random month and starts a new run. Run lengths
    are therefore random, with an average of mean_block months."""
    index = np.empty((resamples, n), dtype=int)
    index[:, 0] = rng.integers(0, n, resamples)
    jump = rng.random((resamples, n)) < 1 / mean_block
    landing = rng.integers(0, n, (resamples, n))
    # Columns are filled left to right; each step handles all resamples at once.
    for t in range(1, n):
        index[:, t] = np.where(jump[:, t], landing[:, t], (index[:, t - 1] + 1) % n)
    return index


def bootstrap_sharpes(returns: pd.DataFrame, index: np.ndarray) -> pd.DataFrame:
    """Sharpe ratio of every strategy in every resampled history. All
    strategies use the SAME resampled months, so their differences are paired."""
    out = {}
    for name, series in returns.items():
        resampled = series.to_numpy()[index]  # shape: resamples x months
        out[name] = (
            resampled.mean(axis=1) / resampled.std(axis=1, ddof=1) * np.sqrt(MONTHS_PER_YEAR)
        )
    return pd.DataFrame(out)

def attribution(returns: pd.Series, factors: pd.DataFrame) -> list[dict]:
    """Regress the strategy's monthly return on factor returns. The intercept
    (alpha) is the average return NOT explained by exposure to the factors."""
    rows = []
    for factor_set, names in FACTOR_SETS.items():
        X = factors.loc[returns.index, names].to_numpy()
        X = np.column_stack([np.ones(len(X)), X])  # first column of ones: the intercept
        result = ols(returns.to_numpy(), X)
        for term, est, se in zip(["alpha", *names], result.coef, result.se_nw, strict=True):
            scale = MONTHS_PER_YEAR if term == "alpha" else 1  # alpha as a yearly return
            rows.append(
                {"factor_set": factor_set, "term": term, "estimate": est * scale, "t_nw": est / se}
            )
        rows.append({"factor_set": factor_set, "term": "r2", "estimate": result.r2, "t_nw": np.nan})
    return rows

def period_split(returns: pd.Series, flag: pd.Series) -> tuple[float, float, float]:
    """Mean yearly return when flag is False and when it is True, and the
    Newey-West t-statistic of the difference: the regression
    r_t = a + b x flag_t has a = mean when False and b = the difference."""
    X = np.column_stack([np.ones(len(flag)), flag.to_numpy(dtype=float)])
    result = ols(returns.to_numpy(), X)
    a, b = result.coef
    return a * MONTHS_PER_YEAR, (a + b) * MONTHS_PER_YEAR, b / result.se_nw[1]


def bear_market(factors: pd.DataFrame) -> pd.Series:
    """True when the market fell over the 24 months BEFORE the holding month,
    so the flag is known when the position is opened."""
    market = factors["mkt_rf"]  # excess return; Daniel and Moskowitz use the same
    past = (1 + market).rolling(BEAR_LOOKBACK).apply(np.prod, raw=True) - 1
    return past.shift(1) < 0  # shift(1): use only months before the holding month

def main() -> None:
    predictions, returns, factors = load_inputs()
    rng = np.random.default_rng(SEED)  # one seeded generator: the bootstrap gives the same answer every run

    # 1. Build every strategy: weights each month, then gross return and turnover.
    strategies = {}  # model name -> table of monthly gross return and turnover
    for name, group in predictions.groupby("model"):
        # pivot: long rows (month, industry, prediction) -> one row per month,
        # one column per industry, the same layout as the returns table.
        wide = group.pivot(index="held", columns="industry", values="prediction")
        wide = wide.loc[wide.index.isin(returns.index)]  # drop the month whose return isn't known yet
        weights = wide.apply(quintile_weights, axis=1)  # one row (month) at a time
        strategies[name] = run_strategy(weights, returns)
    months = strategies[BENCHMARK].index
    # The market itself, as a familiar yardstick (long only, so no turnover here).
    strategies["market"] = pd.DataFrame(
        {"gross": factors.loc[months, "mkt_rf"], "turnover": 0.0}
    )

    # 2. Summary statistics, before and after costs. Results are collected as
    # lists of small dictionaries, one per number, and turned into tables at the end.
    summary, attrib = [], []
    gross = pd.DataFrame({k: v["gross"] for k, v in strategies.items()})
    net = pd.DataFrame({k: net_returns(v, HEADLINE_COST_BPS) for k, v in strategies.items()})
    bear = bear_market(factors).loc[months]  # True in bear-market months
    post = pd.Series(months >= PUBLICATION, index=months)  # True from January 2000
    for name, strat in strategies.items():
        stats = {f"gross_{k}": v for k, v in performance(strat["gross"]).items()}
        # a |= b adds every entry of dictionary b to dictionary a.
        stats |= {f"net_{k}": v for k, v in performance(net[name]).items()}
        stats["turnover"] = strat["turnover"].mean()
        # Break-even cost: the cost per unit traded that would wipe out the
        # average gross return exactly (mean gross = cost x mean turnover).
        if stats["turnover"] > 0:
            stats["breakeven_bps"] = strat["gross"].mean() / stats["turnover"] * 1e4
        for c in COST_BPS:
            r = net_returns(strat, c)
            stats[f"sharpe_at_{c}bps"] = r.mean() / r.std() * np.sqrt(MONTHS_PER_YEAR)
        # Unpacking: period_split returns three numbers, stored under three names.
        stats["pre_return"], stats["post_return"], stats["post_minus_pre_t"] = period_split(
            strat["gross"], post
        )
        stats["bull_return"], stats["bear_return"], stats["bear_minus_bull_t"] = period_split(
            strat["gross"], bear
        )
        summary += [{"model": name, "metric": k, "value": float(v)} for k, v in stats.items()]
        if name != "market":  # regressing the market on itself would say nothing
            attrib += [{"model": name, **row} for row in attribution(strat["gross"], factors)]

    # 3. Bootstrap: confidence intervals for each Sharpe ratio, and for each
    # strategy's Sharpe minus momentum's, before and after costs.
    index = bootstrap_indices(len(months), RESAMPLES, MEAN_BLOCK, rng)
    for label, table in (("gross", gross), ("net", net)):
        boot = bootstrap_sharpes(table, index)
        for name in boot:
            # The middle 95% of the 5,000 resampled values: the 2.5th and
            # 97.5th percentiles are the ends of a 95% confidence interval.
            lo, hi = np.percentile(boot[name], [2.5, 97.5])
            # Paired: each resample's difference uses the same resampled months.
            d_lo, d_hi = np.percentile(boot[name] - boot[BENCHMARK], [2.5, 97.5])
            summary += [
                {"model": name, "metric": f"{label}_sharpe_ci_low", "value": lo},
                {"model": name, "metric": f"{label}_sharpe_ci_high", "value": hi},
                {"model": name, "metric": f"{label}_sharpe_vs_mom_low", "value": d_lo},
                {"model": name, "metric": f"{label}_sharpe_vs_mom_high", "value": d_hi},
            ]

    # 4. Save. Monthly returns go in long format: one row per strategy and month.
    # concat with a dictionary stacks the tables and labels each block with its
    # key; names= calls the two index levels "model" and "month", and
    # reset_index() turns them into ordinary columns.
    monthly = pd.concat(
        {k: v.assign(net=net[k]) for k, v in strategies.items()}, names=["model", "month"]
    ).reset_index()
    monthly["month"] = monthly["month"].dt.date  # pandas timestamps -> plain dates for Postgres
    with get_connection() as conn:
        replace_rows(conn, "results.portfolio_returns", monthly[["model", "month", "gross", "turnover", "net"]])
        replace_rows(conn, "results.backtest_summary", pd.DataFrame(summary))
        replace_rows(conn, "results.factor_attribution", pd.DataFrame(attrib))

    # A short printout for the pipeline log; the full results are in the database.
    table = pd.DataFrame(summary).pivot(index="model", columns="metric", values="value")
    columns = ["gross_sharpe", "net_sharpe", "turnover", "breakeven_bps", "gross_max_drawdown"]
    print(f"{len(months)} months, {months.min():%b %Y} to {months.max():%b %Y}; net = {HEADLINE_COST_BPS} bps per unit traded")
    print(table[columns].sort_values("net_sharpe", ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()


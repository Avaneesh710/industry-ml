
"""Shared machinery for predicting the cross-section of industry returns:
loading the panel, preprocessing features, walk-forward splits and scoring."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from industry_ml.db import read_sql

# Features that differ between industries within a month.
# Macro features are same for every industry in a month, so they cant rank industries on their own.

FEATURES = ["rev_1m", "mom_12_1", "mom_36_13", "vol_12", "beta_60", "log_cap"]
#  lists the six features that differ between industries. 

FIRST_TEST_YEAR = 1990
# FIRST_TEST_YEAR = 1990: the first year predictions are scored. Everything before it is only ever used for training: 
# the first model learns from the 20 years of panel data from July 1969.
VALIDATION_YEARS = 5

def load_panel() -> pd.DataFrame:
    # Load the panel of industry returns and features, with a MultiIndex of (month, industry).
    # feature panel with cross-sectionally demeaned target added
    panel = read_sql("SELECT * FROM features.panel ORDER BY month, industry")
    panel["month"] = pd.to_datetime(panel["month"]) # turns the dates from the database into pandas timestamps, which the year arithmetic needs.
    panel["target_cs"] = panel["target"] - panel.groupby("month")["target"].transform("mean")  # target_cs is the cross-sectionally demeaned target
    return panel
# groupby("month")["target"].transform("mean") computes each month's average over the industries and places it on every row of that month, so the subtraction lines up row by row.

def rank_transform(panel: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    # Rank-transform the given columns of the panel, within each month.
    # Ranks are scaled to [-1, 1] and demeaned across industries.
    # within each month, replace each value by its rank, scaled to [-1, 1]
    by_month = panel.groupby("month")[columns]
    ranks = by_month.rank(method="average")
    counts = by_month.transform("count")
    return 2 * (ranks -1) / (counts -1) -1
 
@dataclass(frozen=True) #  makes a Fold immutable: once created, its fields can't be changed, so no code can accidentally move a split boundary.
class Fold:
    # one step of the walk forward: fit on the past, test on one calendar year
    test_year: int
    validation_start: pd.Timestamp

    @property
    def test_start(self) -> pd.Timestamp:
        return pd.Timestamp(year=self.test_year, month=1, day=1)

    def train(self, months: pd.Series) -> pd.Series:
        # rows for fitting cadidate models before the validation years
        return months < self.validation_start

    def validation(self, months: pd.Series) -> pd.Series:
        # rows for choosing between candidate models 
        return (months >= self.validation_start) & (months < self.test_start)

    def refit(self, months: pd.Series) -> pd.Series:
        # everything before test year: training plus validation 
        return months < self.test_start

    def test(self, months: pd.Series) -> pd.Series:
        return months.dt.year == self.test_year
# Each method takes the column of months and returns a True/False Series, called a mask, which selects rows with panel[mask]. All the boundary logic lives in these four short methods


def walk_forward(panel: pd.DataFrame, first_test_year: int = FIRST_TEST_YEAR) -> list[Fold]:
    # Create a list of folds for walk-forward evaluation.
    # Each fold has a test year and a validation period of VALIDATION_YEARS before it.
    last_year = panel["month"].max().year
    return [Fold(year, pd.Timestamp(year=year - VALIDATION_YEARS, month=1, day=1)) for year in range(first_test_year, last_year +1 )]
# walk_forward makes one fold per calendar year from 1990 to the latest year in the data: 37 folds. Each is tested on one year, using a model fitted only on what came before.

def info_coeffs(df: pd.DataFrame) -> pd.Series:
    # Spearman rank correlation between prediction and outcome across industries, one value per month
    scored = df.dropna(subset=["target"]).copy()
    if scored.empty:
        # Every January the newest test year holds one month, whose outcome isn't known yet, so
        # there is nothing to score. groupby().apply() on zero rows returns an empty TABLE, which
        # breaks code expecting one value per month, so return an empty Series explicitly.
        return pd.Series(dtype=float)
    scored["pred_rank"] = scored.groupby("month")["prediction"].rank()
    scored["target_rank"] = scored.groupby("month")["target"].rank()
    return scored.groupby("month")[["pred_rank", "target_rank"]].apply( lambda g: g["pred_rank"].corr(g["target_rank"]))
# The main score is the information coefficient (IC): each month, the rank correlation between what the model predicted for the 49 industries and what actually happened. 
# The code ranks both columns within each month, then takes the ordinary (Pearson) correlation of the ranks. That's the definition of Spearman's rank correlation, and it handles ties correctly.
#  Months whose outcome isn't known yet (target is NULL) are dropped first.

def r2_oos(prediction: np.ndarray, actual: np.ndarray) -> float:
    # Out-of-sample R^2, the fraction of variance explained by the model, relative to a naive mean model.
    # prediction and actual are 1D arrays of the same length, against forecast of zero
    return 1 - np.sum((actual - prediction) ** 2) / np.sum(actual **2)

def long_short_returns(df: pd.DataFrame, groups: int = 5) -> pd.Series:
    # Compute the average return of a long-short portfolio that buys the top group of industries and sells the bottom group, each month.
    # groups is the number of quantiles to split the industries into, default 5 for quintiles.
    # Returns a Series indexed by month, with the average return of the long-short portfolio each month.
    # Each month, avg outcome of top group by prediction minus bottom group: what a simple long-short strategy would have earned
    scored = df.dropna(subset=["target"]).copy()
    pct = scored.groupby("month")["prediction"].rank(pct=True)
    scored["group"] = np.ceil(pct * groups).astype(int)
    means = scored.groupby(["month", "group"])["target"].mean().unstack()
    return means[groups] - means[1]
# long_short_returns answers the money question: each month, buy the fifth of industries the model likes most and sell short the fifth it likes least.
#  rank(pct=True) turns each prediction into its percentile within the month (from just above 0 up to 1), and np.ceil(pct * 5) turns percentiles into groups 1 to 5.
#  unstack() spreads the groups into columns, so means[5] - means[1] is the top-minus-bottom return for every month at once.



def score(df: pd.DataFrame, return_forecast: bool) -> dict[str, float]:
    # Headline metrics for one model's out-of-sample predictions. R^2 needs predictions measured in returns, so it is skipped for pure ranking signals 
    ic = info_coeffs(df).dropna()
    spread = long_short_returns(df)
    n = len(ic)
    metrics = {
        "months": n,
        "ic_mean": ic.mean(),
        "ic_t": ic.mean() / (ic.std() / np.sqrt(n)),
        "spread_mean": spread.mean(),
        "spread_t": spread.mean() / (spread.std() / np.sqrt(n)),
    }
    if return_forecast:
        scored = df.dropna(subset=["target"])
        by_month = scored.groupby("month")["prediction"]
        demeaned = scored["prediction"] - by_month.transform("mean")
        metrics["r2_oos_cs"] = r2_oos(demeaned.to_numpy(), scored["target_cs"].to_numpy())
    return metrics
# Raw and demeaned targets give the same spread, because subtracting the month's average from every industry cancels out when you take a difference

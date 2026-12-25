"""Checks on preprocessing, walk-forward splits, scoring and the baselines."""

import itertools

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from industry_ml.baselines import historical_mean
from industry_ml.db import read_sql
from industry_ml.evaluation import (
    info_coeffs,
    load_panel,
    long_short_returns,
    r2_oos,
    rank_transform,
    walk_forward,
)


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def toy_panel() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "month": pd.to_datetime(["2000-01-01"] * 3 + ["2000-02-01"] * 3),
            "x": [10.0, 30.0, 20.0, 5.0, 5.0, 9.0],
        }
    )


def test_rank_transform_scales_each_month_to_plus_minus_one():
    out = rank_transform(toy_panel(), ["x"])["x"].tolist()
    # January: 10 < 20 < 30. February: a tie at 5 shares the average rank 1.5.
    assert out == pytest.approx([-1.0, 1.0, 0.0, -0.5, -0.5, 1.0])


def test_rank_transform_ignores_other_months():
    toy = toy_panel()
    extra = pd.concat(
        [toy, pd.DataFrame({"month": pd.to_datetime(["2000-03-01"]), "x": [1e9]})]
    )
    before = rank_transform(toy, ["x"])["x"]
    after = rank_transform(extra, ["x"])["x"].iloc[: len(toy)]
    pd.testing.assert_series_equal(before, after)


def test_cross_sectional_target_averages_zero(panel):
    means = panel.dropna(subset=["target"]).groupby("month")["target_cs"].mean()
    assert means.abs().max() < 1e-12

#  toy_panel builds a six-row panel by hand:. The first test checks the rank transform gives exactly the numbers you worked out.
# test_rank_transform_ignores_other_months adds an extreme value in a new month and checks that nothing in the existing months changes:
#  the no-leak property of ranks, tested directly.
# test_cross_sectional_target_averages_zero: after demeaning, every month's targets must average to zero, up to floating-point rounding (10^-12)

def test_folds_never_train_on_the_test_year(panel):
    folds = walk_forward(panel)
    months = panel["month"]
    assert [f.test_year for f in folds] == list(range(1990, months.max().year + 1))
    for fold in folds:
        train, val, refit, test = (
            fold.train(months),
            fold.validation(months),
            fold.refit(months),
            fold.test(months),
        )
        assert months[refit].max() < months[test].min()
        assert not (train & val).any()
        assert (refit == (train | val)).all()
        assert months[val].min().year == fold.test_year - 5


def test_training_windows_expand(panel):
    sizes = [fold.refit(panel["month"]).sum() for fold in walk_forward(panel)]
    assert all(a < b for a, b in itertools.pairwise(sizes))

# test_folds_never_train_on_the_test_year checks every one of the 37 folds: the last refit month comes before the first test month;
#  train and validation don't overlap; refit is exactly train plus validation; and validation starts 5 years before the test year.
# test_training_windows_expand checks that each fold trains on more data than the one before.
#  itertools.pairwise(sizes) yields consecutive pairs (first, second), (second, third), and so on.

def test_information_coefficient_matches_scipy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame(
        {
            "month": np.repeat(pd.to_datetime(["2001-01-01", "2001-02-01"]), 49),
            "prediction": rng.normal(size=98),
            "target": rng.normal(size=98),
        }
    )
    ic = info_coeffs(df)
    for month, g in df.groupby("month"):
        assert ic[month] == pytest.approx(
            stats.spearmanr(g.prediction, g.target).statistic
        )

def test_information_coefficient_is_empty_when_no_outcome_is_known():
    # The state of the data every January: one new month with no outcome yet.
    df = pd.DataFrame(
        {
            "month": pd.to_datetime(["2027-01-01"] * 3),
            "prediction": [0.1, 0.2, 0.3],
            "target": [np.nan] * 3,
        }
    )
    ic = info_coeffs(df)
    assert isinstance(ic, pd.Series)  # not a DataFrame, which is what apply() returns here
    assert ic.empty
    assert np.isnan(ic.mean())  # a single number, which later averages skip


def test_r2_oos_worked_example():
    # Forecasting 1, 1 when the outcomes are 2, 0: errors 1, -1 against outcomes 2, 0.
    assert r2_oos(np.array([1.0, 1.0]), np.array([2.0, 0.0])) == pytest.approx(
        1 - 2 / 4
    )
    assert r2_oos(np.zeros(3), np.array([1.0, -2.0, 3.0])) == 0


def test_long_short_on_a_perfect_forecast():
    df = pd.DataFrame(
        {
            "month": pd.to_datetime(["2001-01-01"] * 10),
            "prediction": np.arange(10.0),
            "target": np.arange(10.0),
        }
    )
    # Top fifth holds 8 and 9, bottom fifth 0 and 1: 8.5 - 0.5 = 8.
    assert long_short_returns(df).iloc[0] == pytest.approx(8.0)
# The IC is compared with SciPy's own Spearman correlation on random data: an independent implementation, 
# The R² test is the worked example done by hand, plus the fact that forecasting zero scores exactly zero.
# The long-short test uses a perfect forecast of 10 industries: the top fifth holds outcomes 8 and 9, 
# the bottom fifth 0 and 1, so the spread is 8.5 − 0.5 = 8.

def test_historical_mean_uses_only_the_past(panel):
    fold = walk_forward(panel)[10]
    predicted = historical_mean(panel, [fold])
    food = panel.loc[predicted.index].query("industry == 'Food'").index[0]
    past = panel[(panel.industry == "Food") & (panel.month < fold.test_start)]
    assert predicted[food] == pytest.approx(past["target"].mean())


def test_saved_predictions_cover_every_test_month():
    counts = read_sql(
        "SELECT model, count(*) AS n, count(DISTINCT month) AS months "
        "FROM results.predictions GROUP BY model"
    )
    assert (counts.months == counts.months.iloc[0]).all()
    assert (counts.n == 49 * counts.months).all()
    assert {"hist_mean", "rev_1m", "mom_12_1", "pooled_ols"} <= set(counts.model)
# test_historical_mean_uses_only_the_past picks one fold (the 11th, testing 2000),
#  recomputes Food's historical mean by hand from rows before 2000, and checks the baseline used exactly that.
#  The last test checks every model has 49 predictions for every month.
# check that the four baselines are among the models present (<= between sets means "is a subset of").



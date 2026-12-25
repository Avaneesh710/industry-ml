"""Checks on the hand-written ridge, the lasso, the macro inputs, the fold
logic, and the saved results."""

# load_panel and walk_forward are new: they let the test count the folds itself.
import itertools
from typing import ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from industry_ml.db import read_sql
from industry_ml.evaluation import Fold, load_panel, walk_forward
from industry_ml.models import (
    FEATURES,
    MACRO,
    SPECS,
    RidgeRegression,
    Spec,
    build_lasso,
    expanding_zscore,
    load_data,
    run_fold,
)


@pytest.fixture(scope="module")
def regression_data():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(500, 10))
    # Only the first two inputs matter; the other eight are pure noise.
    y = 3.0 + 2.0 * X[:, 0] - 1.0 * X[:, 1] + rng.normal(size=500)
    return X, y


def test_ridge_matches_scikit_learn(regression_data):
    # An independent implementation must agree to 10 significant figures.
    X, y = regression_data
    mine = RidgeRegression(alpha=50.0).fit(X, y)
    theirs = Ridge(alpha=50.0).fit(X, y)
    np.testing.assert_allclose(mine.coef, theirs.coef_, rtol=1e-10)
    assert mine.intercept == pytest.approx(theirs.intercept_, rel=1e-10)


def test_ridge_shrinks_towards_zero_as_alpha_grows(regression_data):
    X, y = regression_data
    norms = [
        np.linalg.norm(RidgeRegression(a).fit(X, y).coef) for a in (0.0, 10.0, 1e3, 1e5)
    ]
    assert all(a > b for a, b in itertools.pairwise(norms))
    # With no penalty, ridge is ordinary least squares.
    ols_coef = np.linalg.lstsq(np.column_stack([np.ones(len(y)), X]), y, rcond=None)[0][
        1:
    ]
    np.testing.assert_allclose(RidgeRegression(0.0).fit(X, y).coef, ols_coef, rtol=1e-8)


def test_lasso_sets_useless_inputs_exactly_to_zero(regression_data):
    # The lasso's defining property: with enough penalty, inputs that don't
    # help are dropped completely, while the two that matter survive.
    X, y = regression_data
    coef = build_lasso({"alpha": 0.2}, 0).fit(X, y).coef_
    assert np.all(coef[:2] != 0)
    assert np.sum(coef[2:] == 0) >= 6

def test_zscores_use_only_the_past():
    # The truncation idea from: z-scores for the first 120 rows must be
    # identical whether or not the later 80 rows exist.
    rng = np.random.default_rng(2)
    frame = pd.DataFrame({"x": rng.normal(size=200).cumsum()})
    full = expanding_zscore(frame)
    truncated = expanding_zscore(frame.iloc[:120])
    pd.testing.assert_frame_equal(full.iloc[:120], truncated)


def test_interactions_are_products():
    data = load_data()
    row = data.dropna(subset=["mom_12_1_x_credit_spread"]).iloc[0]
    assert row["mom_12_1_x_credit_spread"] == pytest.approx(
        row["mom_12_1"] * row["credit_spread_z"]
    )

class Spy:
    """A fake model that records the latest month it was trained on."""

    seen: ClassVar[list] = []

    def fit(self, X, y):
        Spy.seen.append(X[:, 0].max())
        return self

    def predict(self, X):
        return np.random.default_rng(0).normal(size=len(X))


def test_a_fold_never_trains_on_its_validation_or_test_years():
    # Synthetic data: 20 years, 5 "industries", random targets. The only input
    # is the month itself (as year * 12 + month), so the Spy can see which
    # months each fit used.
    months = pd.date_range("1980-01-01", "1999-12-01", freq="MS")
    data = pd.DataFrame(
        {
            "month": np.repeat(months, 5),
            "target": np.random.default_rng(3).normal(size=len(months) * 5),
        }
    )
    data["target_cs"] = data["target"]
    data["month_number"] = data["month"].dt.year * 12 + data["month"].dt.month
    spec = Spec(
        "spy", ["month_number"], [{"a": 1}, {"a": 2}], lambda params, seed: Spy()
    )
    fold = Fold(test_year=1995, validation_start=pd.Timestamp("1990-01-01"))

    Spy.seen = []
    # Two candidate settings, so two tuning fits, then one refit (seeds=1).
    run_fold(spec, data, fold)
    tuning_fits, refit = Spy.seen[:2], Spy.seen[2]
    assert max(tuning_fits) == 1989 * 12 + 12  # December 1989: the last training month
    assert refit == 1994 * 12 + 12  # December 1994: the last month before the test year

def test_results_are_complete():
    models = read_sql("SELECT DISTINCT model FROM results.predictions")["model"]
    assert {"ridge", "lasso", "gbrt", "nn", "ensemble", "mom_12_1", "hist_mean"} <= set(
        models
    )

    tuning = read_sql(
        "SELECT model, test_year, sum(chosen::int) AS n FROM results.model_tuning GROUP BY 1, 2"
    )
    assert (tuning["n"] == 1).all()  # exactly one winning setting per model and year
    # One fold per test year. Counted from the data, not typed in, because a new
    # fold appears every January.
    n_folds = len(walk_forward(load_panel()))
    assert len(tuning) == len(SPECS) * n_folds

    importance = read_sql("SELECT count(*) AS n FROM results.feature_importance")["n"][
        0
    ]
    assert importance == len(SPECS) * len(FEATURES + MACRO)



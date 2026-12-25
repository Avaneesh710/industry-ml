"""Checks on the hand-written regression and PCA code, and on the saved results."""

import numpy as np
import pytest
import statsmodels.api as sm

from industry_ml.db import read_sql
from industry_ml.factors import (
    MODELS,
    load_data,
    marchenko_pastur_bounds,
    newey_west_lags,
    ols,
    pca,
    shuffled_eigenvalues,
)


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_ols_recovers_injected_coefficients():
    """Simulate data with known coefficients and check they come back out,
    within four standard errors."""
    rng = np.random.default_rng(42)
    n = 5000
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
    true = np.array([0.5, 1.2, -0.7, 0.0])
    y = X @ true + rng.normal(scale=2.0, size=n)
    res = ols(y, X)
    assert np.all(np.abs(res.coef - true) < 4 * res.se)

#  simulates 5,000 data points from coefficients we chose (0.5, 1.2, −0.7, 0.0), runs our ols, and checks every estimate lands within 4 standard errors of the truth.
#  A correct estimator fails that only about 1 time in 16,000 per coefficient, and the fixed random seed (default_rng(42)) makes the test give the same result every run.

def test_ols_matches_statsmodels(data):
    returns, factors = data
    names = MODELS["ff5_mom"]
    X = sm.add_constant(factors[names].to_numpy())
    y = returns["Food"].to_numpy()
    lags = newey_west_lags(len(y))

    mine = ols(y, X, lags=lags)
    classical = sm.OLS(y, X).fit()
    hac = sm.OLS(y, X).fit(
        cov_type="HAC", cov_kwds={"maxlags": lags, "use_correction": False}
    )

    np.testing.assert_allclose(mine.coef, classical.params, rtol=1e-10)
    np.testing.assert_allclose(mine.se, classical.bse, rtol=1e-10)
    np.testing.assert_allclose(mine.se_nw, hac.bse, rtol=1e-10)
    assert mine.r2 == pytest.approx(classical.rsquared, rel=1e-12)

# test_ols_matches_statsmodels compares the hand-written code with statsmodels on real data (Food, six-factor model) to 10 significant figures:
#  coefficients, classical standard errors, Newey-West standard errors and R².

#use_correction=False: by default statsmodels multiplies the Newey-West variance by T/(T − k), a small-sample adjustment.
#  Our formula doesn't, so the test switches it off. Without that, the two would differ by about 0.5% and the test would fail.
#  Knowing which conventions a library uses is half of using it correctly.

def test_newey_west_lag_rule():
    assert newey_west_lags(100) == 4
    assert newey_west_lags(687) == 6

# test_newey_west_lag_rule checks two values worked out by hand, including the 6 used for the full sample of 687 months.

def test_sample_is_complete(data):
    returns, factors = data
    assert returns.shape == (len(factors), 49)
    assert str(returns.index.min()) == "1969-07-01"

def test_pca_basic_properties(data):
    returns, _ = data
    values, vectors = pca(returns)
    assert values.sum() == pytest.approx(49)
    assert np.all(np.diff(values) <= 0)
    assert np.all(values > 0)
    np.testing.assert_allclose(vectors.T @ vectors, np.eye(49), atol=1e-10)
# checks three pieces of linear algebra: the eigenvalues sum to the trace (49), come out in descending order and are all positive, 
# and the eigenvectors are orthonormal (vᵀv = I). The last is a property of PCA, not of the covariance matrix itself, which can have non-orthogonal eigenvectors.

def test_marchenko_pastur_bounds():
    assert marchenko_pastur_bounds(25, 100) == pytest.approx((0.25, 2.25))


def test_shuffled_data_looks_like_noise(data):
    """With co-movement destroyed, almost every eigenvalue should fall inside
    the Marchenko-Pastur range (allowing a little for finite sample size)."""
    returns, _ = data
    lower, upper = marchenko_pastur_bounds(returns.shape[1], returns.shape[0])
    shuffled = shuffled_eigenvalues(returns)
    assert shuffled.max() < 1.15 * upper
    assert shuffled.min() > 0.85 * lower
# checks the permutation result, allowing 15% leeway because the theory is exact only for infinitely large matrices.

def test_results_tables_are_complete():
    counts = read_sql(
        "SELECT (SELECT count(*) FROM results.factor_loadings) AS loadings, "
        "(SELECT count(*) FROM results.factor_fits) AS fits, "
        "(SELECT count(*) FROM results.pca_spectrum) AS spectrum, "
        "(SELECT count(*) FROM results.pca_loadings) AS pc_loadings, "
        "(SELECT count(*) FROM results.capm_summary) AS capm"
    ).iloc[0]
    n_terms = sum(len(names) + 1 for names in MODELS.values())
    assert counts.loadings == 49 * n_terms
    assert counts.fits == 49 * len(MODELS)
    assert counts.spectrum == 49
    assert counts.pc_loadings == 49 * 49
    assert counts.capm == 49
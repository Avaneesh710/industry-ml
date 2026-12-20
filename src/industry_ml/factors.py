"""Factor-model regressions and principal component analysis of industry returns.

Usage: python -m industry_ml.factors
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from industry_ml.db import get_connection, read_sql
from industry_ml.results import replace_rows

SAMPLE_START = "1969-07-01"

MODELS = { # names the three factor models and the factors each uses
    "capm": ["mkt_rf"],
    "ff5": ["mkt_rf", "smb", "hml", "rmw", "cma"],
    "ff5_mom": ["mkt_rf", "smb", "hml", "rmw", "cma", "mom"],
}

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Industry excess returns (months x industries) and factor returns over the same months.
    params = {"start": SAMPLE_START}
    long = read_sql(
        "SELECT month, industry, ret_excess FROM features.industry_returns WHERE month >= %(start)s AND ret_excess IS NOT NULL", params,
    )

    factors = read_sql(
        "SELECT month, f.mkt_rf, f.smb, f.hml, f.rmw, f.cma, m.mom "
        "FROM raw.ff5_factors AS f JOIN raw.ff_momentum AS m USING (month) WHERE month >= %(start)s ORDER BY month",
        params,
    ).set_index("month")

    returns = long.pivot(index="month", columns="industry", values="ret_excess")
    returns = returns.loc[factors.index]  #  puts the returns in exactly the same month order as the factors, so row t of one lines up with row t of the other. 
    #                                        Misaligned rows would silently produce nonsense regressions.
    if returns.isna().any().any():
        raise ValueError("Industry returns have missing values after aligning to factors inside sample period.") # req all months with none missing
    return returns, factors

# pivot is the reverse of melt: long rows of (month, industry, return) become a data matrix with one row per month and one column per industry,

@dataclass
class OLSResult:
    coef: np.ndarray
    se: np.ndarray
    se_nw: np.ndarray
    r2: float
    n: int
    lags: int

def newey_west_lags(n: int) -> int:
    # returns the number of lags to use in Newey-West standard errors, given n observations
    return int(np.floor(4 * (n / 100) ** (2 / 9)))

def ols(y: np.ndarray, X: np.ndarray, lags: int | None = None) -> OLSResult:
    # Ordinary least squares regression of y on X, returning coefficients, standard errors, and R^2.
    # If lags is not None, also returns Newey-West standard errors with that many lags.
    n, k = X.shape
    xtx = X.T @ X
    coef = np.linalg.solve(xtx, X.T @ y)
    residuals = y - X @ coef

    xtx_inv = np.linalg.inv(xtx)
    sigma2 = residuals @ residuals / (n-k)
    se = np.sqrt(np.diag(sigma2 * xtx_inv))
    
    lags = newey_west_lags(n) if lags is None else lags
    scores = X * residuals[:, None]
    meat = scores.T @ scores 
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        gamma = scores[lag:].T @ scores[:-lag]
        meat += weight * (gamma + gamma.T)
    se_nw = np.sqrt (np.diag(xtx_inv @ meat @ xtx_inv))

    centered = y - y.mean()
    r2 = 1 - (residuals @ residuals) / (centered @ centered)
    return OLSResult(coef, se, se_nw, r2, n, lags)

def factor_regressions(returns: pd.DataFrame, factors: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    # Regress every industry on every factor model, returns one table of coeffs and one of fit stats

    loadings, fits = [], []
    for model, names in MODELS.items(): # For each model, X is built once: a column of ones (for the intercept, alpha) next to that model's factor columns. 
        # Then the same X is used for all 49 industries, with only y changing.
        X = np.column_stack([np.ones(len(factors)), factors[names].to_numpy()])
        terms = ["alpha", *names]
        for industry in returns.columns:
            res = ols(returns[industry].to_numpy(), X)
            for term, b, se, se_nw in zip(terms, res.coef, res.se, res.se_nw):
                loadings.append(
                    {
                        "model": model,
                        "industry": industry,
                        "term": term,
                        "estimate": b,
                        "se": se,
                        "se_nw": se_nw,
                        "t_nw": b / se_nw,
                    }
                )
            fits.append(
                {
                    "model": model,
                    "industry": industry,
                    "r2": res.r2,
                    "n_months": res.n,
                    "nw_lags": res.lags,
                }
            )
    return pd.DataFrame(loadings), pd.DataFrame(fits)
# Only changes to dataframe at the end as appending to a list is much faster than appending to a dataframe.
#terms = ["alpha", *names]: the * unpacks the list, so for the CAPM this is ["alpha", "mkt_rf"], 
# matching the order of X's columns and therefore of res.coef.

def pca(returns: pd.DataFrame) -> tuple[np.ndarray, pd.DataFrame]:
    # Largest Eigenvalues First and eigenvectors of correlation matrix.

    corr = np.corrcoef(returns.to_numpy(), rowvar=False) #  computes the 49 × 49 correlation matrix; rowvar=False says variables are columns, as in our matrix. Correlation rather than covariance standardises every industry to variance 1. Otherwise volatile industries like software would dominate the components simply because they move more.
    values, vectors = np.linalg.eigh(corr) # eigen-solver for symmetric (Hermitian) matrices. It's faster and more accurate than the general eig, and guarantees real eigenvalues and orthonormal eigenvectors
    order = np.argsort(values)[::-1] #  It returns them smallest first, so argsort(...)[::-1] reverses the order to put the largest first.
    values, vectors = values[order], vectors[:, order]
    
    # e-vectors sign is arbitrary; flip each so its loadings sum to a positive number, makes first component readable as the market.
    
    vectors = vectors * np.where(vectors.sum(axis=0) < 0, -1, 1) #An eigenvector's sign is arbitrary: if v is an eigenvector, so is −v. The line with np.where flips each so its loadings sum to a positive number. That's a convention, not a fact about the data, so results stay stable between runs.
    columns = [f"pc{i + 1}" for i in range(len(values))]
    return values, pd.DataFrame(vectors, index=returns.columns, columns=columns)


def marchenko_pastur_bounds(n_assets: int, n_obs: int) -> tuple[float, float]:
    # Returns of eigenvalues expected from a correlation matrix of pure noise, given n_assets and n_obs.  Eigenvalues outside these bounds are likely to be "signal" rather than "noise".
    q = n_assets / n_obs 
    return (1 - np.sqrt(q)) **2, (1 + np.sqrt(q)) **2


def shuffled_eigenvalues(returns: pd.DataFrame, seed: int=0) -> np.ndarray:
    # E-values after shuffling esch industry's months independently , which keeps evvery industry's own distribution bust destroys all co-movement
    rng = np.random.default_rng(seed)
    shuffled = np.column_stack([rng.permutation(col) for col in returns.to_numpy().T])
    return np.sort(np.linalg.eigvalsh(np.corrcoef(shuffled, rowvar=False)))[::-1]


def main() -> None: 
    returns, factors = load_data()
    loadings, fits = factor_regressions(returns, factors)

    values, vectors = pca(returns)
    lower, upper = marchenko_pastur_bounds(returns.shape[1], returns.shape[0])
    spectrum = pd.DataFrame(
        {
            "component": np.arange(1, len(values) + 1),
            "eigenvalue": values,
            "explained_share": values / values.sum(),
            "shuffled_eigenvalue": shuffled_eigenvalues(returns),
            "mp_lower": lower,
            "mp_upper": upper,
        }
    )
    pc_long = (
        vectors.rename_axis("industry").reset_index().melt(id_vars="industry", var_name="component", value_name="loading")
    )
    pc_long["component"] = pc_long["component"].str.removeprefix("pc").astype(int)

    # The PCA loadings come out as a 49 × 49 table with columns pc1 … pc49. melt makes them long (one row per industry and component), and .str.removeprefix("pc") turns "pc12" into "12", then astype(int) into the number 12.

    with get_connection() as conn:
        replace_rows(conn, "results.factor_loadings", loadings)
        replace_rows(conn, "results.factor_fits", fits)
        replace_rows(conn, "results.pca_spectrum", spectrum)
        replace_rows(conn, "results.pca_loadings", pc_long)

    # All four tables are written on one connection. Each replace_rows call is its own transaction, so a crash halfway would leave some tables updated and others not.
    #  For results that are regenerated on every run that's acceptable. The raw tables, which can't be regenerated so easily, get stricter treatment: ingest/load.py replaces each one inside a single transaction.



    above = int((values > upper).sum())
    print(
        f"{returns.shape[1]} industries x {returns.shape[0]} months; "
        f"{len(loadings)} coefficients saved; "
        f"{above} eigenvalues above the noise edge {upper:.2f}" 
    )

if __name__ == "__main__":
    main()

    # main runs everything in order: load, regress, decompose, save, and print a one-line summary for the pipeline log.
    
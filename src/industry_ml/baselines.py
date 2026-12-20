"""Simple benchmark predictors that any machine-learning model must beat.

Usage: python -m industry_ml.baselines
"""

import numpy as np
import pandas as pd

from industry_ml.db import get_connection
from industry_ml.evaluation import (
    FEATURES,
    load_panel,
    rank_transform,
    score,
    walk_forward,
)
from industry_ml.results import replace_models, replace_rows


def historical_mean(panel: pd.DataFrame, folds) -> pd.Series:
    # Each industries avg past excess return, using only months before test year
    # The historical mean is a simple benchmark predictor that any machine-learning model must beat.
    pieces = []
    for fold in folds:
        past = panel[fold.refit(panel["month"])]
        means = past.groupby("industry")["target"].mean()
        test = panel[fold.test(panel["month"])]
        pieces.append(test["industry"].map(means))
    return pd.concat(pieces)
# Baseline 1: the historical mean. 
# Predict each industry's next month as its own average excess return over all months before the test year.
#  If some industries reliably earn more than others, this should work. For each fold, 
# past.groupby("industry")["target"].mean() gives one number per industry, and .map(means) looks up each test row's industry in that table.

def feature_signal(ranked: pd.DataFrame, feature: str, folds) -> pd.Series:
    # Each industries avg past excess return, using only months before test year
    # The feature signal is a simple benchmark predictor that any machine-learning model must beat.
    # Predict that industries with a higher value of one feature do better.
    # Nothing is fitted, so there is nothing to leak.
    in_test = pd.Series(False, index=ranked.index)
    for fold in folds:
        in_test |= fold.test(ranked["month"])
    return ranked.loc[in_test, feature]
# Baselines 2 and 3: a single feature, used directly. Predict that industries with higher last-month return (rev_1m), 
# or higher 12-1 momentum (mom_12_1), do better. Nothing is fitted, so nothing can leak; the function just selects the test rows. 
# in_test |= … means "or-equals": a row is kept if it falls in any fold's test year.

def pooled_ols(panel: pd.DataFrame, ranked: pd.DataFrame, folds) -> pd.Series:
    # Fit a pooled OLS regression on the training months of each fold, and predict the test months.
    # The pooled OLS is a simple benchmark predictor that any machine-learning model must beat.
    # Linear regression of the demeaned target on all ranked features, refitted once a year on everything before the test year.
    pieces = []
    for fold in folds:
        fit_rows = fold.refit(panel["month"]) & panel["target_cs"].notna()
        X_fit = np.column_stack([np.ones(fit_rows.sum()), ranked.loc[fit_rows, FEATURES]])
        coeff, *_ = np.linalg.lstsq(X_fit, panel.loc[fit_rows, "target_cs"], rcond=None)

        test_rows = fold.test(panel["month"])
        X_test = np.column_stack([np.ones(test_rows.sum()), ranked.loc[test_rows, FEATURES]])
        pieces.append(pd.Series(X_test @ coeff, index=panel.index[test_rows]))
    return pd.concat(pieces)
# Baseline 4: pooled linear regression on all six ranked features. "Pooled" means all industries and months are stacked into one regression,
#  so one set of coefficients applies to every industry. It's refitted once a year on everything before the test year, then applied to that year's rows.
# The target is target_cs, the demeaned return
# np.linalg.lstsq solves least squares directly, ols but without the standard errors, which aren't needed for prediction. 
# coef, *_ = … keeps the first returned value and discards the rest (residuals, rank, singular values).
# pd.Series(X_test @ coef, index=…) keeps each prediction attached to its original row number, so score() in evaluation.py can line predictions up with targets.


def main():
    panel = load_panel()
    ranked = rank_transform(panel, FEATURES)
    ranked["month"] = panel["month"]
    folds = walk_forward(panel)

    # model name --> (predictions, whether they are forecasts measured in returns or just signals, whether they are ranked)
    predictions = {
        "hist_mean": (historical_mean(panel, folds), True),
        "rev_1m": (feature_signal(ranked, "rev_1m", folds), False),
        "mom_12_1": (feature_signal(ranked, "mom_12_1", folds), False),
        "pooled_ols": (pooled_ols(panel, ranked, folds), True),
    }
    # maps each name to a pair: the predictions, and whether they're forecasts measured in returns (needed for R²).
    #  for model, (pred, return_forecast) in … unpacks each pair.

    frames, scores = [], []
    for model, (pred, return_forecast) in predictions.items():
        df = panel.loc[pred.index, ["month", "industry", "target", "target_cs"]]
        df = df.assign(prediction=pred)
        frames.append(df.assign(model=model))
        for metric, value in score(df, return_forecast).items():
            scores.append({"model": model, "metric": metric, "value": float(value)})
        # panel.loc[pred.index, …] fetches the matching targets using the row numbers carried by each prediction, 
        # which is why keeping the index mattered. 
# Rows for the latest month have no target yet but still get predictions: those are the live forecasts. 
# score skips them; predictions keeps them.

    out = pd.concat(frames)[["model", "month", "industry", "prediction", "target"]]
    out["month"] = out["month"].dt.date
    scores = pd.DataFrame(scores)

    with get_connection() as conn:
        replace_rows(conn, "results.predictions", out)
        replace_rows(conn, "results.model_scores", scores)
        replace_models(conn, "results.predictions", out)
        replace_models(conn, "results.model_scores", scores)

    table = scores.pivot(index="model", columns="metric", values="value")
    print(table[["ic_mean", "ic_t", "spread_mean", "spread_t", "r2_oos_cs"]].round(4).to_string())

if __name__ == "__main__":
    main()



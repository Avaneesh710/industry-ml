"""Machine-learning models that rank industries by expected next-month return.

Every model goes through the same walk-forward folds as the baselines in baselines.py:
fit candidate settings on the training years, pick the best on the validation
years, refit on both, then predict the test year it has never seen.

Usage: python -m industry_ml.models
"""

import json
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Lasso
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from industry_ml.db import get_connection, read_sql
from industry_ml.evaluation import (
    FEATURES,
    info_coeffs,
    load_panel,
    rank_transform,
    score,
    walk_forward,
)
from industry_ml.factors import ols
from industry_ml.results import replace_models

# The three macro features. They are identical for every industry in a month, so on their own they can't rank industries.
#  They enter the linear models only multiplied by an industry feature (an "interaction"), 
# and the tree model receives them raw so it can find its own interactions.
MACRO = ["term_spread", "credit_spread", "infl_lag1"]

# One interaction column per (industry feature, macro feature) pair: 6 x 3 = 18.
# For example "mom_12_1_x_credit_spread" lets a model learn that momentum
# behaves differently when credit spreads are wide.
INTERACTIONS = [f"{f}_x_{m}" for f in FEATURES for m in MACRO]

LINEAR_INPUTS = FEATURES + INTERACTIONS  # 24 columns, for ridge, lasso and the network
TREE_INPUTS = FEATURES + MACRO  # 9 columns, for gradient boosting

def expanding_zscore(frame: pd.DataFrame, min_periods: int = 60) -> pd.DataFrame:
    # Rescale each column to 'how unusual is this month', using only the past: 
    # z_t = (x_t - mean of x up to t) / (standard deviation of x up to t)
    mean = frame.expanding(min_periods=min_periods).mean()
    std = frame.expanding(min_periods=min_periods).std()
    return (frame - mean) / std
# expanding() looks at every row from first up to and including current row, never beyond it so no zscore computed with future data
# min_periods = 60 waits for 5 years of history before producing a value

def macro_zscores() -> pd.DataFrame:
    # Past-only z-scores of macro features, from full history (1953 -> ) so already well estimated when panel starts in 1969
    macro = read_sql(f"SELECT month, {', '.join(MACRO)} FROM features.macro ORDER BY month")
    macro["month"] = pd.to_datetime(macro["month"])
    return expanding_zscore(macro.set_index("month").dropna())

def load_data():
    # panel plus ranked features, macro z-scores and interactions
    panel = load_panel()
    data = panel[["month", "industry", "target", "target_cs", *MACRO]].copy()
    data[FEATURES] = rank_transform(panel, FEATURES)
    # Attach each month's macro z-scores to all 49 industry rows of that month
    z = macro_zscores().add_suffix("_z")
    data = data.join(z, on="month")
    add_interactions(data)
    return data

def add_interactions(data: pd.DataFrame) -> None:
    # Recompute interaction columns from the ranked features and the macro z-scores
    # Kept separate so permutation importance can call it again after shuffling a feature
    for f in FEATURES:
        for m in MACRO:
            data[f"{f}_x_{m}"] = data[f] * data[f"{m}_z"]


class RidgeRegression:
    """Ridge regression written out by hand (checked against scikit-learn in the tests).

    Least squares with an L2 penalty, solved exactly:
    minimise  sum (y - a - X b)^2  +  alpha * sum b^2   over the intercept a and slopes b.
    """
    def __init__(self, alpha: float):
        self.alpha = alpha

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        # Centre X and y so intercept drops out of problem but shouldn't be penalised as shrinking it would bias predictions.
        self.x_mean = X.mean(axis=0)
        self.y_mean = y.mean()
        Xc, yc = X - self.x_mean, y - self.y_mean
        # Ridge normal equations: (X'X + alpha I) b = X'y so adding alpha to diagonal shrinks b towards zero and makes the 
        # matrix invertible even when columns are nearly collinear
        k = X.shape[1]
        self.coef = np.linalg.solve(Xc.T @ Xc + self.alpha * np.eye(k), Xc.T @ yc)
        # with slopes known, the intercept makes the fit pass through the means
        self.intercept = self.y_mean - self.x_mean @ self.coef
        return self

    def predict(self, X) -> np.ndarray:
        return self.intercept + X @ self.coef

def build_ridge(params: dict, seed: int) -> RidgeRegression:
    return RidgeRegression(alpha=params["alpha"]) # deterministic: seed unused

def build_lasso(params: dict, seed: int):
    # Scikit-learn's Lasso minimises (1 / 2n) * sum ( y -a - X b)^2 + alpha * sum |b|
    # No closed form solution so runs "coordinate descent": update one coefficient at a time, holding the others fixed until nothing changes.
    return Lasso(alpha=params["alpha"], max_iter=5000)

def build_gbrt(params: dict, seed: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_depth=params["max_depth"],  # how many questions each tree may ask in a row
        max_iter=params["trees"],  # how many trees are added, one after another
        learning_rate=0.05,  # each new tree corrects only 5% of the remaining error
        min_samples_leaf=500,  # every final group must contain at least 500 rows
        # The default, early_stopping="auto", holds back a RANDOM 10% of the
        # training rows to decide when to stop. With time series that mixes
        # months from all years, so it is switched off; the validation years do
        # the job properly instead.
        early_stopping=False,
        random_state=seed,
    )

# Depth is the order of interactions. A depth-1 tree (a "stump") uses one input, so a sum of stumps is a sum of separate effects of each input.
# A depth-2 tree can ask about the credit spread and then about momentum, which is a two-way interaction;
# depth 3 allows three-way interactions. Depths 2 and 3 were tried.
#
# The number of trees and the learning rate together set how far the model travels from the plain average.
# Too many trees and the later ones fit noise. On validation, depth 3 with 100 trees was best on average (IC 0.042),
# and 300 trees did worse: the extra trees were mostly fitting noise.
#
# min_samples_leaf=500 makes every leaf an average of at least 500 rows, about ten months of 49 industries.
# The noise in an average falls as sigma / sqrt(n): 0.0465/√500 ≈ 0.0021, or 0.21% per month.
# Effects smaller than that can't be separated from noise, so this floor stops leaves forming around a few lucky rows.
#
# "Hist" in the name means each input is first sorted into at most 255 bins,
# so finding a split means scanning 255 bin boundaries rather than every one of 33,000 values.
# That's what makes 37 folds × 4 settings run in seconds.

def build_nn(params: dict, seed: int) -> TransformedTargetRegressor:
    network = MLPRegressor(
        hidden_layer_sizes=(16, 8),  # two hidden layers of 16 and 8 neurons
        activation="relu",  # each neuron outputs max(0, weighted sum of inputs)
        alpha=params["alpha"],  # L2 penalty on the weights, as in ridge
        batch_size=256,  # each gradient step uses 256 random rows
        learning_rate_init=1e-3,  # step size for the Adam optimiser
        max_iter=20,  # passes ("epochs") through the training data
        early_stopping=False,  # same reason as for gradient boosting
        random_state=seed,  # fixes the random starting weights
    )
    # Returns are tiny numbers (a few hundredths), which makes gradient descent
    # slow. TransformedTargetRegressor rescales the target to mean 0 and standard
    # deviation 1 before training, and converts predictions back afterwards.
    return TransformedTargetRegressor(regressor=network, transformer=StandardScaler())

# Mini-batches. Each step uses the gradient on 256 random rows, not all 33,000: about 130 steps per pass through the data.
# The gradient is noisier but far cheaper, and the noise helps the weights avoid settling into sharp, over-fitted minima.
# This is stochastic gradient descent.
#
# Epochs. One epoch is one pass through the training rows; 20 epochs is about 2,600 steps. Stopping early keeps the weights close
# to their small random starting values, which acts like an extra L2 penalty.
# That's why the "did not converge" warning is muted deliberately.
#
# Adam is a gradient-descent variant that gives each weight its own step size,
# using running averages of its recent gradients and squared gradients.
# (Machine learning calls the running average of gradients "momentum", a name that has nothing to do with the finance feature.)
#
# Seeds. The starting weights are random, and different starts end in different places because
# the loss surface is not bowl-shaped like ridge's or lasso's.
# Averaging three networks from three seeds cancels part of that randomness: it reduces the variance term
#
# Target scaling. Monthly relative returns have a standard deviation of 0.0465.
# The default initial weights and learning rate assume targets of order 1, so the target is
# standardised to mean 0 and standard deviation 1 for training, and predictions are converted back.

@dataclass(frozen=True)
class Spec:
    """Everything needed to tune and run one kind of model."""

    name: str
    inputs: list[str]  # which columns of the data the model sees
    grid: list[dict]  # candidate hyperparameter settings to try on validation
    build: Callable[[dict, int], object]  # (settings, random seed) -> unfitted model
    seeds: int = 1  # how many differently-seeded copies to average at the end


# The candidate settings ("grids") are spaced by factors of about 3 or 10,
# because a penalty's effect depends on its order of magnitude, not on small
# changes: 1e3 versus 1e4 matters, 1e3 versus 1.1e3 doesn't.
SPECS = [
    Spec(
        "ridge",
        LINEAR_INPUTS,
        [{"alpha": a} for a in [1e1, 1e2, 1e3, 1e4, 1e5, 1e6]],  # 6 penalties
        build_ridge,
    ),
    Spec(
        "lasso",
        LINEAR_INPUTS,
        # Lasso's alpha is on a different scale (its loss is divided by 2n);
        # above about 3e-3 it removes every input, so the grid stops at 1e-3.
        [{"alpha": a} for a in [1e-5, 3e-5, 1e-4, 3e-4, 1e-3]],
        build_lasso,
    ),
    Spec(
        "gbrt",
        TREE_INPUTS,
        # 2 depths x 2 tree counts = 4 combinations.
        [{"max_depth": d, "trees": n} for d in (2, 3) for n in (100, 300)],
        build_gbrt,
    ),
    Spec(
        "nn",
        LINEAR_INPUTS,
        [{"alpha": a} for a in [1e-4, 1e-3, 1e-2]],
        build_nn,
        seeds=3,  # three networks from different random starts, averaged
    ),
]


def mean_ic(frame: pd.DataFrame, prediction: np.ndarray) -> float:
    """Average monthly IC of a set of predictions (the headline score in evaluation.py)."""
    return info_coeffs(frame.assign(prediction=prediction)).mean()


def run_fold(
    spec: Spec, data: pd.DataFrame, fold
) -> tuple[pd.Series, list[dict], list]:
    """Tune on validation, refit, and predict one test year. Returns the test
    predictions, a record of the tuning, and the fitted models."""
    months = data["month"]
    has_target = data["target_cs"].notna()
    train = fold.train(months) & has_target
    validation = fold.validation(months) & has_target

    # Tuning: fit every candidate on the training years only, score each on the
    # validation years, and remember the best. The test year is not touched.
    tuning = []
    for params in spec.grid:
        model = spec.build(params, 0).fit(
            data.loc[train, spec.inputs].to_numpy(),
            data.loc[train, "target_cs"].to_numpy(),
        )
        ic = mean_ic(
            data[validation],
            model.predict(data.loc[validation, spec.inputs].to_numpy()),
        )
        # A lasso penalised hard enough sets every coefficient to zero, so all
        # predictions are equal and the IC is undefined (NaN). Score it as the
        # worst possible candidate so it can never be chosen.
        tuning.append({"params": params, "val_ic": -1.0 if np.isnan(ic) else ic})
    best = max(tuning, key=lambda t: t["val_ic"])["params"]

    # Refitting: fit the winning settings again on training + validation years (more
    # data, same settings). Models with random starting points are fitted
    # several times with different seeds and their predictions averaged.
    refit = fold.refit(months) & has_target
    test = fold.test(months)
    X_refit = data.loc[refit, spec.inputs].to_numpy()
    y_refit = data.loc[refit, "target_cs"].to_numpy()
    fitted = [
        spec.build(best, seed).fit(X_refit, y_refit) for seed in range(spec.seeds)
    ]
    X_test = data.loc[test, spec.inputs].to_numpy()
    prediction = np.mean([m.predict(X_test) for m in fitted], axis=0)

    records = [
        {
            "model": spec.name,
            "test_year": fold.test_year,
            "params": json.dumps(t["params"]),
            "val_ic": t["val_ic"],
            "chosen": t["params"] == best,
        }
        for t in tuning
    ]
    return pd.Series(prediction, index=data.index[test]), records, fitted

def permutation_importance(
    spec: Spec, data: pd.DataFrame, fold, fitted: list, rng
) -> dict[str, float]:
    """For each input, how much does the test-year IC fall when that input is
    scrambled? A big fall means the model relies on it."""
    test = data[fold.test(data["month"])].copy()
    # The IC with nothing scrambled: the benchmark each scrambled version is
    # compared against. Predictions are averaged over seeds, as in run_fold.
    base = mean_ic(
        test, np.mean([m.predict(test[spec.inputs].to_numpy()) for m in fitted], axis=0)
    )
    drops = {}
    for feature in FEATURES + MACRO:
        shuffled = test.copy()
        if feature in FEATURES:
            # Shuffle the feature among the 49 industries within each month, so
            # its values keep their monthly distribution but lose their link
            # to each industry.
            shuffled[feature] = shuffled.groupby("month")[feature].transform(
                lambda s: rng.permutation(s.to_numpy())
            )
        else:
            # A macro value is shared by a whole month, so swap whole months:
            # each month borrows the macro value (raw and z-score) of another.
            months = shuffled["month"].drop_duplicates().to_numpy()
            source = shuffled["month"].map(dict(zip(months, rng.permutation(months))))
            per_month = shuffled.groupby("month")[[feature, f"{feature}_z"]].first()
            shuffled[feature] = source.map(per_month[feature])
            shuffled[f"{feature}_z"] = source.map(per_month[f"{feature}_z"])
        add_interactions(shuffled)
        drops[feature] = base - mean_ic(
            shuffled,
            np.mean(
                [m.predict(shuffled[spec.inputs].to_numpy()) for m in fitted], axis=0
            ),
        )
    return drops


# Momentum dominates everywhere. Scrambling it removes 0.017 to 0.031 of IC, most of each model's total.
# Every model has, in effect, rediscovered the momentum baseline.
#
# Last month's return is a solid second for all four models (about 0.006).
#
# Negative values are informative. Scrambling beta raised ridge's IC by 0.015.
# Ridge learned a beta effect from its training years that worked against it in the test years,
# so destroying that input helped. This is overfitting made visible: a relationship that held in the past and did not persist.
#
# The macro variables matter little, and mainly through the credit spread.
# The lasso's 5.8 for the credit spread comes through its two credit-spread interactions.
#
# Each number is an average over 37 noisy test years, so differences of one or two thousandths shouldn't be read as meaningful.

def compare_with_momentum(frame: pd.DataFrame, data: pd.DataFrame) -> dict[str, float]:
    """Paired test: the model's monthly IC minus momentum's IC in the same month.
    Pairing cancels the noise both share (a month that is hard for one is
    usually hard for the other)."""
    model_ic = info_coeffs(frame)
    # Momentum's prediction for each row is just its ranked mom_12_1 value looked up by the same row numbers.
    momentum = frame.assign(prediction=data.loc[frame.index, "mom_12_1"])
    difference = (model_ic - info_coeffs(momentum)).dropna().to_numpy()
    # Regressing the differences on a constant gives their mean, and an ols() supplies a Newey-West standard error for it.
    res = ols(difference, np.ones((len(difference), 1)))
    return {
        "ic_vs_momentum": res.coef[0],
        "ic_vs_momentum_t": res.coef[0] / res.se_nw[0],
    }

def main() -> None:
    # The network may stop before fully converging after 20 passes; that is
    # deliberate (fewer passes act as extra regularisation), so the warning is muted.
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    data = load_data()
    folds = walk_forward(data)  # the same 37 folds that baselines.py uses
    rng = np.random.default_rng(0)  # one seeded generator makes the shuffles repeatable

    predictions, tuning, importance = {}, [], []
    for spec in SPECS:
        # pieces: one Series of test-year predictions per fold, joined at the end.
        # drops: one dictionary of importance values per fold, averaged at the end.
        pieces, drops = [], []
        for fold in folds:
            prediction, records, fitted = run_fold(spec, data, fold)
            pieces.append(prediction)
            tuning.extend(records)
            drops.append(permutation_importance(spec, data, fold, fitted, rng))
        predictions[spec.name] = pd.concat(pieces)
        mean_drop = pd.DataFrame(drops).mean()
        importance += [
            {"model": spec.name, "feature": f, "ic_drop": v}
            for f, v in mean_drop.items()
        ]
        print(f"{spec.name}: done")

    # The ensemble averages the four models' within-month ranks, so no single
    # model's scale dominates. pd.DataFrame lines the four Series up by row
    # number, and rank_transform ranks each column within each month.
    table = pd.DataFrame(predictions)
    table["month"] = data.loc[table.index, "month"]
    predictions["ensemble"] = rank_transform(table, list(predictions)).mean(axis=1)

    # Score every model with the metrics plus the paired comparison.
    # The ensemble's prediction is an average rank, not a return, so R^2 is skipped.
    frames, scores = [], []
    for name, prediction in predictions.items():
        frame = data.loc[
            prediction.index, ["month", "industry", "target", "target_cs"]
        ].assign(prediction=prediction)
        frames.append(frame.assign(model=name))
        metrics = score(frame, return_forecast=name != "ensemble")
        metrics.update(compare_with_momentum(frame, data))
        scores += [
            {"model": name, "metric": k, "value": float(v)} for k, v in metrics.items()
        ]

    out = pd.concat(frames)[["model", "month", "industry", "prediction", "target"]]
    out["month"] = out["month"].dt.date  # pandas timestamps -> plain dates for Postgres
    scores = pd.DataFrame(scores)
    # replace_models touches only these models' rows, so the baselines survive.
    with get_connection() as conn:
        replace_models(conn, "results.predictions", out)
        replace_models(conn, "results.model_scores", scores)
        replace_models(conn, "results.model_tuning", pd.DataFrame(tuning))
        replace_models(conn, "results.feature_importance", pd.DataFrame(importance))

    summary = scores.pivot(index="model", columns="metric", values="value")
    print(
        summary[
            ["ic_mean", "ic_t", "spread_mean", "ic_vs_momentum", "ic_vs_momentum_t"]
        ]
        .round(4)
        .to_string()
    )


if __name__ == "__main__":
    main()
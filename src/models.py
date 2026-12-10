# Code written with Claude (Anthropic, claude.ai); see the paper's appendix for what it was asked to produce.
"""Models and evaluation for the house-price cycles project."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LassoCV, LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

CYCLES = {"cycle1": ("1985-01-01", "1996-12-31"),
          "cycle2": ("2005-01-01", "2012-12-31")}


def select_cycle(table, name):
    """Rows whose prediction date falls in the cycle."""
    start, end = CYCLES[name]
    return table[(table["date"] >= start) & (table["date"] <= end)]


def metrics(y_true, y_pred):
    """RMSE, MAE, out-of-sample R2 and rank correlation.

    R2 is measured against the mean of y_true (the test cycle), so it can be negative.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    errors = y_true - y_pred
    ss_res = (errors ** 2).sum()
    ss_tot = ((y_true - y_true.mean()) ** 2).sum()
    rank = pd.Series(y_true).corr(pd.Series(y_pred), method="spearman")
    return {"rmse": float(np.sqrt((errors ** 2).mean())),
            "mae": float(np.abs(errors).mean()),
            "r2_oos": float(1 - ss_res / ss_tot),
            "spearman": float(rank)}


def naive_prediction(train, test):
    """Baseline of the baseline: always predict the mean target of the training cycle."""
    return np.full(len(test), train["target"].mean())


def fit_linear(train, features):
    """Linear regression on the training cycle. Returns the fitted model."""
    return LinearRegression().fit(train[features].values, train["target"].values)

def bootstrap_states(train, test, features, n=500, seed=0):
    """Resample whole states (with replacement), refit on train, evaluate on test.

    Returns a DataFrame with the slope on the first feature and the RMSE gain over the naive
    prediction (positive = the model beats the naive one).
    """
    rng = np.random.default_rng(seed)
    states = train["state"].unique()
    train_by_state = {s: g for s, g in train.groupby("state")}
    test_by_state = {s: g for s, g in test.groupby("state")}
    rows = []
    for _ in range(n):
        picked = rng.choice(states, size=len(states), replace=True)
        tr = pd.concat([train_by_state[s] for s in picked])
        te = pd.concat([test_by_state[s] for s in picked])
        model = fit_linear(tr, features)
        rmse_model = np.sqrt(((te["target"].values - model.predict(te[features].values)) ** 2).mean())
        rmse_naive = np.sqrt(((te["target"].values - tr["target"].mean()) ** 2).mean())
        rows.append({"slope": model.coef_[0], "rmse_gain": rmse_naive - rmse_model})
    return pd.DataFrame(rows)


def fit_lasso(train, features, n_splits=5, seed=0):
    """Lasso with the penalty chosen by cross-validation GROUPED BY STATE, on the training cycle only.

    Features are standardised with the training mean and standard deviation.
    Returns (model, mean, std).
    """
    X = train[features].values
    mean, std = X.mean(axis=0), X.std(axis=0)
    Xs = (X - mean) / std
    cv = list(GroupKFold(n_splits=n_splits).split(Xs, groups=train["state"].values))
    model = LassoCV(cv=cv, random_state=seed, max_iter=20000).fit(Xs, train["target"].values)
    return model, mean, std


def predict_lasso(fitted, data, features):
    model, mean, std = fitted
    return model.predict((data[features].values - mean) / std)


def fit_polynomial(train, feature, degrees=(1, 2, 3), n_splits=5):
    """Polynomial regression on one feature; the degree is chosen by cross-validation grouped by state.

    Returns (fitted model, chosen degree, dict of CV scores by degree).
    """
    X, y, groups = train[[feature]].values, train["target"].values, train["state"].values
    cv = list(GroupKFold(n_splits=n_splits).split(X, groups=groups))
    scores = {}
    for d in degrees:
        pipe = make_pipeline(StandardScaler(), PolynomialFeatures(d, include_bias=False), LinearRegression())
        scores[d] = -cross_val_score(pipe, X, y, cv=cv, scoring="neg_root_mean_squared_error").mean()
    best = min(scores, key=scores.get)
    final = make_pipeline(StandardScaler(), PolynomialFeatures(best, include_bias=False), LinearRegression()).fit(X, y)
    return final, best, scores

def _rmse(y_true, y_pred):
    return float(np.sqrt(((np.asarray(y_true) - np.asarray(y_pred)) ** 2).mean()))


def transfer_summary(table, cycles, feature="f1_past_change"):
    """Fit a line on one cycle, test on the other, in both directions.

    rmse_gain = RMSE of the naive prediction minus RMSE of the model (positive = the model is better).
    """
    parts = {name: table[(table["date"] >= a) & (table["date"] <= b)] for name, (a, b) in cycles.items()}
    names = list(parts)
    out = {}
    for a, b in [(names[0], names[1]), (names[1], names[0])]:
        train, test = parts[a], parts[b]
        model = fit_linear(train, [feature])
        rmse_model = _rmse(test["target"], model.predict(test[[feature]].values))
        rmse_naive = _rmse(test["target"], np.full(len(test), train["target"].mean()))
        out[f"{a}->{b}"] = {"slope": model.coef_[0], "rmse_gain": rmse_naive - rmse_model,
                            "n_train": len(train), "n_test": len(test)}
    return out

ALL_FEATURES = ["f1_past_change", "f2_price_minus_income", "f3_relative_to_country"]


def split_cycles(table, cycles):
    """Dictionary {cycle name: rows whose prediction date falls in that cycle}."""
    return {name: table[(table["date"] >= a) & (table["date"] <= b)] for name, (a, b) in cycles.items()}


def model_comparison(table, cycles):
    """All models, fitted on one cycle and tested on the other, in both directions."""
    parts = split_cycles(table, cycles)
    names = list(parts)
    rows = []
    for a, b in [(names[0], names[1]), (names[1], names[0])]:
        train, test = parts[a], parts[b]
        direction = f"{a}->{b}"
        y = test["target"]

        rows.append({"direction": direction, "model": "naive (training-cycle mean)",
                     **metrics(y, naive_prediction(train, test))})

        linear = fit_linear(train, ["f1_past_change"])
        rows.append({"direction": direction, "model": "linear, feature 1",
                     **metrics(y, linear.predict(test[["f1_past_change"]].values))})

        lasso = fit_lasso(train, ALL_FEATURES)
        rows.append({"direction": direction, "model": "Lasso, 3 features",
                     **metrics(y, predict_lasso(lasso, test, ALL_FEATURES))})

        poly, degree, _ = fit_polynomial(train, "f1_past_change")
        rows.append({"direction": direction, "model": f"polynomial (degree {degree}), feature 1",
                     **metrics(y, poly.predict(test[["f1_past_change"]].values))})
    return pd.DataFrame(rows)

def state_residuals(table, cycles, feature="f1_past_change"):
    """Mean residual per state within each cycle (fit and residuals on the same cycle).

    Residual = actual target minus the value predicted by the line.
    Negative = the state fell more (or rose less) than the line predicts.
    """
    parts = split_cycles(table, cycles)
    out = {}
    for name, part in parts.items():
        model = fit_linear(part, [feature])
        resid = part["target"].values - model.predict(part[[feature]].values)
        out[name] = pd.Series(resid, index=part["state"].values).groupby(level=0).mean()
    return pd.DataFrame(out)
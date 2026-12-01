"""Models and evaluation for the house-price cycles project."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

CYCLES = {"cycle1": ("1985-01-01", "1996-12-31"),
          "cycle2": ("2005-01-01", "2012-12-31")}


def select_cycle(table, name):
    """Rows whose prediction date falls in the cycle."""
    start, end = CYCLES[name]
    return table[(table["date"] >= start) & (table["date"] <= end)]


def metrics(y_true, y_pred):
    """RMSE, MAE, out-of-sample R2 (can be negative) and rank correlation."""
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

from sklearn.linear_model import LassoCV, Lasso
from sklearn.model_selection import GroupKFold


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

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.model_selection import cross_val_score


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
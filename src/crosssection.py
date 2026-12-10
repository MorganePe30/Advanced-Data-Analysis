# Code written with Claude (Anthropic, claude.ai); see the paper's appendix for what it was asked to produce.
"""Cross-sectional version of the analysis.

Pooled regressions mix two sources of variation: the common national cycle (all states move together over time)
and the differences between states at a given date. The research question is about the second one:
does a state that rose MORE THAN THE OTHERS fall MORE THAN THE OTHERS?
Here the target and the feature are measured relative to the cross-sectional mean at each date.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LassoCV
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.tree import DecisionTreeRegressor

from . import features as feat
from .models import split_cycles


def demean_by_date(table, columns):
    """Subtract the cross-state mean at each date from the given columns."""
    out = table.copy()
    for c in columns:
        out[c] = out[c] - out.groupby("date")[c].transform("mean")
    return out


def newey_west_se(values, lags):
    """Standard error of the mean of an autocorrelated series (Bartlett weights)."""
    e = np.asarray(values, dtype=float)
    e = e - e.mean()
    n = len(e)
    s = (e @ e) / n
    for lag in range(1, lags + 1):
        weight = 1 - lag / (lags + 1)
        s += 2 * weight * (e[lag:] @ e[:-lag]) / n
    return float(np.sqrt(s / n))


def per_date_slopes(part, feature="f1_past_change"):
    """One cross-state regression per date: slope of the target on the feature."""
    slopes = {}
    for date, g in part.groupby("date"):
        x = g[feature].values - g[feature].mean()
        y = g["target"].values - g["target"].mean()
        slopes[date] = float(x @ y / (x @ x))
    return pd.Series(slopes).sort_index()


def fama_macbeth(part, feature="f1_past_change", lags=8):
    """Average of the per-date slopes, with an autocorrelation-robust standard error.

    lags=8 matches the 8-quarter overlap of the target.
    """
    s = per_date_slopes(part, feature)
    se = newey_west_se(s.values, lags)
    return {"mean_slope": float(s.mean()), "nw_se": se, "t_stat": float(s.mean() / se),
            "n_dates": int(len(s)), "share_negative": float((s < 0).mean())}


def _within_date_spearman(test, pred):
    target = test["target"].values
    values = []
    for _, idx in test.groupby("date").indices.items():
        if np.std(pred[idx]) > 0:
            values.append(pd.Series(target[idx]).corr(pd.Series(pred[idx]), method="spearman"))
    return float(np.mean(values))


def cross_section_transfer(table, cycles, feature="f1_past_change"):
    """Fit a slope on the relative data of one cycle, test on the relative data of the other.

    Prediction = slope * (feature - mean of the feature at that date).
    Naive prediction = 0, i.e. every state moves like the average state.
    rmse_gain > 0 means the model beats the naive prediction.
    """
    demeaned = demean_by_date(table, ["target", feature])
    parts = split_cycles(demeaned, cycles)
    names = list(parts)
    out = {}
    for a, b in [(names[0], names[1]), (names[1], names[0])]:
        train, test = parts[a], parts[b]
        x, y = train[feature].values, train["target"].values
        slope = float(x @ y / (x @ x))
        xt, yt = test[feature].values, test["target"].values
        pred = slope * xt
        rmse_model = float(np.sqrt(((yt - pred) ** 2).mean()))
        rmse_naive = float(np.sqrt((yt ** 2).mean()))
        out[f"{a}->{b}"] = {"slope": slope, "rmse_naive": rmse_naive, "rmse_gain": rmse_naive - rmse_model,
                            "r2_oos": float(1 - ((yt - pred) ** 2).sum() / (yt ** 2).sum()),
                            "spearman_within_date": _within_date_spearman(test, pred)}
    return out

def block_bootstrap_slope(part, feature="f1_past_change", block=8, n=2000, seed=0):
    """Resample blocks of consecutive dates (keeps the overlap of the 8-quarter target).

    Returns the percentile interval of the mean per-date slope and the share of draws below zero.
    """
    slopes = per_date_slopes(part, feature).values
    rng = np.random.default_rng(seed)
    m = len(slopes)
    n_blocks = int(np.ceil(m / block))
    starts_max = m - block
    draws = np.empty(n)
    for i in range(n):
        starts = rng.integers(0, starts_max + 1, size=n_blocks)
        sample = np.concatenate([slopes[s:s + block] for s in starts])[:m]
        draws[i] = sample.mean()
    low, high = np.percentile(draws, [2.5, 97.5])
    return {"mean_slope": float(slopes.mean()), "ci_low": float(low), "ci_high": float(high),
            "share_below_zero": float((draws < 0).mean())}


def permutation_test_slope(part, feature="f1_past_change", n=2000, seed=0):
    """Shuffle the target across states within each date: what does chance give?

    Returns the observed mean per-date slope and the share of shuffled slopes at least as negative.
    """
    rng = np.random.default_rng(seed)
    groups = [(g[feature].values - g[feature].values.mean(), g["target"].values) for _, g in part.groupby("date")]
    observed = np.mean([x @ (y - y.mean()) / (x @ x) for x, y in groups])
    draws = np.empty(n)
    for i in range(n):
        vals = [x @ (rng.permutation(y) - y.mean()) / (x @ x) for x, y in groups]
        draws[i] = np.mean(vals)
    return {"observed": float(observed), "p_one_sided": float((draws <= observed).mean()),
            "perm_sd": float(draws.std())}


def multi_window_table(hpi, income, cpi, windows=(3, 5, 8), future_q=8, start=feat.START):
    """One row per (date, state): target plus the rise over several windows, the price-minus-income gap
    and the growth relative to the country, each computed on the 5-year window."""
    base = feat.make_table(hpi, income, cpi, past_q=20, future_q=future_q, start=start)
    base = base.rename(columns={"f1_past_change": "rise_5y"})
    base = base[["date", "state", "target", "rise_5y", "f2_price_minus_income", "f3_relative_to_country"]]
    for years in windows:
        if years == 5:
            continue
        t = feat.make_table(hpi, income, cpi, past_q=4 * years, future_q=future_q, start=start)
        t = t[["date", "state", "f1_past_change"]].rename(columns={"f1_past_change": f"rise_{years}y"})
        base = base.merge(t, on=["date", "state"], how="inner")
    return base


def lasso_cross_section(table, cycles, features, n_splits=5, seed=0):
    """Lasso on data measured relative to the cross-state mean at each date.

    The penalty is chosen by cross-validation grouped by state on the training cycle only.
    Returns one row per direction and the standardised coefficients.
    """
    demeaned = demean_by_date(table, ["target"] + features)
    parts = split_cycles(demeaned, cycles)
    names = list(parts)
    rows, coefs = [], {}
    for a, b in [(names[0], names[1]), (names[1], names[0])]:
        train, test = parts[a], parts[b]

        mean = train[features].mean().values
        std = train[features].std().values
        Xs = (train[features].values - mean) / std

        cv = list(GroupKFold(n_splits=n_splits).split(Xs, groups=train["state"].values))
        model = LassoCV(cv=cv, random_state=seed, max_iter=50000).fit(Xs, train["target"].values)

        pred = model.predict((test[features].values - mean) / std)
        yt = test["target"].values
        rmse_model = float(np.sqrt(((yt - pred) ** 2).mean()))
        rmse_naive = float(np.sqrt((yt ** 2).mean()))

        rows.append({"direction": f"{a}->{b}", "alpha": float(model.alpha_),
                     "rmse_naive": rmse_naive, "rmse_gain": rmse_naive - rmse_model,
                     "r2_oos": float(1 - ((yt - pred) ** 2).sum() / (yt ** 2).sum())})
        coefs[f"{a}->{b}"] = dict(zip(features, model.coef_.round(4)))
    return pd.DataFrame(rows), pd.DataFrame(coefs)

NONLINEAR = {
    "decision tree": (DecisionTreeRegressor(random_state=0),
                      {"max_depth": [2, 3, 4], "min_samples_leaf": [50, 100, 200]}),
    "random forest": (RandomForestRegressor(n_estimators=200, random_state=0, n_jobs=-1),
                      {"max_depth": [3, 5], "min_samples_leaf": [50, 100]}),
    "gradient boosting": (GradientBoostingRegressor(random_state=0),
                          {"max_depth": [1, 2], "n_estimators": [50, 150], "learning_rate": [0.05, 0.1]}),
}


def nonlinear_cross_section(table, cycles, features, n_splits=5):
    """Tree models on data measured relative to the cross-state mean at each date.

    Hyperparameters chosen by cross-validation grouped by state on the training cycle only.
    rmse_gain > 0: the model beats the naive prediction (zero).
    """
    demeaned = demean_by_date(table, ["target"] + features)
    parts = split_cycles(demeaned, cycles)
    names = list(parts)
    rows, importances = [], {}
    for a, b in [(names[0], names[1]), (names[1], names[0])]:
        train, test = parts[a], parts[b]
        cv = list(GroupKFold(n_splits=n_splits).split(train[features].values, groups=train["state"].values))
        yt = test["target"].values
        rmse_naive = float(np.sqrt((yt ** 2).mean()))
        for label, (model, grid) in NONLINEAR.items():
            search = GridSearchCV(model, grid, cv=cv, scoring="neg_root_mean_squared_error")
            search.fit(train[features].values, train["target"].values)
            pred = search.predict(test[features].values)
            rmse_model = float(np.sqrt(((yt - pred) ** 2).mean()))
            rows.append({"direction": f"{a}->{b}", "model": label, "best_params": str(search.best_params_),
                         "rmse_naive": rmse_naive, "rmse_gain": rmse_naive - rmse_model,
                         "r2_oos": float(1 - ((yt - pred) ** 2).sum() / (yt ** 2).sum())})
            importances[(f"{a}->{b}", label)] = dict(zip(features, search.best_estimator_.feature_importances_.round(3)))
    return pd.DataFrame(rows), pd.DataFrame(importances)
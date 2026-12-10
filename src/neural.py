# Code written with Claude (Anthropic, claude.ai); see the paper's appendix for what it was asked to produce.
"""Small neural network (multi-layer perceptron) on the same footing as the tree models.

Same procedure as crosssection.nonlinear_cross_section: data measured relative
to the cross-state mean at each date, hyperparameters chosen by cross-validation
grouped by state on the training cycle only, test on the other cycle, both
directions. The grid is fixed in advance and not changed after seeing results.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .crosssection import demean_by_date
from .models import split_cycles

MLP_GRID = {
    "mlp__hidden_layer_sizes": [(4,), (8,), (8, 4)],
    "mlp__alpha": [1e-3, 1e-1, 1.0],
}


def make_mlp(seed=0):
    return Pipeline([
        ("scale", StandardScaler()),
        ("mlp", MLPRegressor(max_iter=2000, early_stopping=True,
                             validation_fraction=0.15, n_iter_no_change=20,
                             random_state=seed)),
    ])


def mlp_cross_section(table, cycles, features, n_splits=5, seeds=(0, 1, 2)):
    """Neural network, relative-to-mean data. rmse_gain > 0: beats the naive prediction (zero).

    The network is refitted with several random seeds and the predictions are
    averaged, because a single fit depends on the random initialisation.
    """
    demeaned = demean_by_date(table, ["target"] + features)
    parts = split_cycles(demeaned, cycles)
    names = list(parts)
    rows = []
    for a, b in [(names[0], names[1]), (names[1], names[0])]:
        train, test = parts[a], parts[b]
        x_tr, y_tr = train[features].values, train["target"].values
        x_te, yt = test[features].values, test["target"].values
        cv = list(GroupKFold(n_splits=n_splits).split(x_tr, groups=train["state"].values))
        rmse_naive = float(np.sqrt((yt ** 2).mean()))
        preds, best = [], []
        for seed in seeds:
            search = GridSearchCV(make_mlp(seed), MLP_GRID, cv=cv,
                                  scoring="neg_root_mean_squared_error")
            search.fit(x_tr, y_tr)
            preds.append(search.predict(x_te))
            best.append(str(search.best_params_))
        pred = np.mean(preds, axis=0)
        rmse_model = float(np.sqrt(((yt - pred) ** 2).mean()))
        rows.append({"direction": f"{a}->{b}", "model": "neural network (MLP)",
                     "best_params_by_seed": " | ".join(best),
                     "rmse_naive": rmse_naive, "rmse_gain": rmse_naive - rmse_model,
                     "r2_oos": float(1 - ((yt - pred) ** 2).sum() / (yt ** 2).sum())})
    return pd.DataFrame(rows)
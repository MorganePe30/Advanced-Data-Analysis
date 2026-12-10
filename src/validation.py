# Code written with Claude (Anthropic, claude.ai); see the paper's appendix for what it was asked to produce.
"""Leave-one-state-out validation of the transfer between the two cycles.

For each state s: the slope is estimated on the other states in the training
cycle, then used to predict state s in the test cycle. All quantities are
measured relative to the average of the other states at the same date, so
the naive prediction is zero and nothing from state s is used to fit.
"""
import numpy as np
import pandas as pd


def _window(table, start, end):
    d = pd.to_datetime(table["date"])
    return table[(d >= pd.Timestamp(start)) & (d <= pd.Timestamp(end))].copy()


def _demean_by_date(part, columns):
    out = part.copy()
    for c in columns:
        out[c] = out[c] - out.groupby("date")[c].transform("mean")
    return out


def loso_transfer(table, train_range, test_range, feature="f1_past_change"):
    """One row per held-out state: squared errors of the rule and of the naive prediction."""
    train = _window(table, *train_range)
    test = _window(table, *test_range)
    states = sorted(set(train["state"]) & set(test["state"]))
    rows = []
    for s in states:
        # slope from the other states, training cycle
        other = _demean_by_date(train[train["state"] != s], [feature, "target"])
        x, y = other[feature].values, other["target"].values
        slope = float(x @ y / (x @ x))
        # held-out state, test cycle, relative to the other states' mean at each date
        t_other = test[test["state"] != s]
        mean_f = t_other.groupby("date")[feature].mean()
        mean_y = t_other.groupby("date")["target"].mean()
        t_s = test[test["state"] == s].copy()
        t_s = t_s[t_s["date"].isin(mean_f.index)]
        xs = t_s[feature].values - t_s["date"].map(mean_f).values
        ys = t_s["target"].values - t_s["date"].map(mean_y).values
        pred = slope * xs
        rows.append({"state": s, "slope": slope, "n_dates": len(t_s),
                     "sse_rule": float(((ys - pred) ** 2).sum()),
                     "sse_naive": float((ys ** 2).sum())})
    return pd.DataFrame(rows)


def loso_summary(per_state):
    """Out-of-sample R2 against the naive prediction, and share of states where the rule wins."""
    r2 = 1 - per_state["sse_rule"].sum() / per_state["sse_naive"].sum()
    wins = float((per_state["sse_rule"] < per_state["sse_naive"]).mean())
    return {"r2_vs_naive": float(r2), "share_states_rule_better": wins,
            "n_states": int(len(per_state)),
            "slope_min": float(per_state["slope"].min()),
            "slope_max": float(per_state["slope"].max())}
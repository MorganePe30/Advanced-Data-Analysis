# Code written with Claude (Anthropic, claude.ai); see the paper's appendix for what it was asked to produce.
"""Clustering of the states by the path of their real house prices."""
import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def cycle_paths(real, start, end, extra_quarters=8):
    """Real price path of each state from `start` to `end` (+ extra quarters), rebased to 100 at `start`."""
    window = real.loc[start:]
    last = window.index.get_indexer([pd.Timestamp(end)], method="nearest")[0] + extra_quarters
    window = window.iloc[:last + 1]
    return (window / window.iloc[0] * 100).T          # rows = states, columns = quarters


def cluster_states(paths, k_values=(3, 4, 5, 6), seed=0):
    """k-means and Ward hierarchical clustering; k chosen by the silhouette coefficient."""
    X = np.log(paths.values)
    out = {}
    for name in ("kmeans", "ward"):
        scores, labels = {}, {}
        for k in k_values:
            model = KMeans(n_clusters=k, n_init=20, random_state=seed) if name == "kmeans" \
                else AgglomerativeClustering(n_clusters=k, linkage="ward")
            lab = model.fit_predict(X)
            scores[k], labels[k] = float(silhouette_score(X, lab)), lab
        best = max(scores, key=scores.get)
        out[name] = {"scores": scores, "k": best, "labels": pd.Series(labels[best], index=paths.index)}
    return out


def agreement(labels_a, labels_b):
    """Adjusted Rand index between two partitions of the same states (1 = identical, 0 = chance)."""
    return float(adjusted_rand_score(labels_a.loc[labels_b.index], labels_b))

def slope_by_group(table, labels, start, end, feature="f1_past_change"):
    """Cross-state slope of the target on the feature, computed within each group (relative to the group's own mean)."""
    part = table[(table["date"] >= start) & (table["date"] <= end)].copy()
    part["group"] = part["state"].map(labels)
    rows = []
    for g, sub in part.groupby("group"):
        slopes = []
        for _, d in sub.groupby("date"):
            if len(d) < 3:
                continue
            x = d[feature].values - d[feature].mean()
            y = d["target"].values - d["target"].mean()
            if (x @ x) > 0:
                slopes.append(float(x @ y / (x @ x)))
        rows.append({"group": g, "n_states": sub["state"].nunique(),
                     "mean_slope": float(np.mean(slopes)), "n_dates": len(slopes)})
    return pd.DataFrame(rows)

def group_paths_plot(paths, labels, title, path=None):
    """Mean path (base 100 at the first quarter) of each group, with the
    min-max band of its states. Groups are shown by number only."""
    import matplotlib.pyplot as plt
    groups = sorted(labels.unique())
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for g in groups:
        members = labels.index[labels == g]
        sub = paths.loc[paths.index.intersection(members)]
        ax.fill_between(sub.columns, sub.min(), sub.max(), alpha=0.12)
        ax.plot(sub.columns, sub.mean(), linewidth=2,
                label=f"Group {g} ({len(sub)} states)")
    ax.axhline(100, color="grey", linewidth=0.8, linestyle=":")
    ax.set_xlabel("Quarter")
    ax.set_ylabel("Real house price (base 100 at start)")
    ax.set_title(title)
    ax.legend(frameon=False)
    fig.tight_layout()
    if path is not None:
        fig.savefig(path, dpi=200)
    return fig
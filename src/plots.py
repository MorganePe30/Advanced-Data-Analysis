"""Figures for the paper (all saved in figures/)."""
import matplotlib.pyplot as plt

FIGURES = None  # set by the notebook


def save(fig, name, folder):
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / name, dpi=200, bbox_inches="tight")
    return folder / name


def nominal_vs_real(hpi, real, states, folder):
    """Nominal and real house price indexes for a few states (1980 = 100)."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharex=True)
    nominal = hpi.loc[real.index[0]:, states]
    (nominal / nominal.iloc[0] * 100).plot(ax=axes[0], title="Nominal")
    (real[states] / real[states].iloc[0] * 100).plot(ax=axes[1], title="Real (deflated by the CPI)")
    for ax in axes:
        ax.set_xlabel("")
        ax.set_ylabel("Index, 1980Q1 = 100")
    fig.tight_layout()
    return save(fig, "fig1_nominal_vs_real.png", folder)


def sweep_plot(sweep, column, ylabel, name, folder):
    """One line per direction (cycle 1 -> cycle 2, cycle 2 -> cycle 1) against the rise window."""
    fig, ax = plt.subplots(figsize=(4.8, 3.2))
    for direction, group in sweep.groupby("direction"):
        ax.plot(group["rise window (years)"], group[column], marker="o", label=direction)
    ax.axhline(0, color="grey", linewidth=0.8)
    ax.axvline(5, color="black", linestyle=":", linewidth=0.8)   # pre-announced 5-year window
    ax.set_xlabel("Rise window (years)")
    ax.set_ylabel(ylabel)
    ax.legend()
    fig.tight_layout()
    return save(fig, name, folder)

def block_ci_plot(block_ci, name, folder):
    """Mean cross-state slope by rise window with block-bootstrap intervals, one panel per cycle."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    for ax, (cycle, group) in zip(axes, block_ci.groupby("cycle")):
        x = group["window (years)"]
        ax.plot(x, group["mean_slope"], marker="o")
        ax.fill_between(x, group["ci_low"], group["ci_high"], alpha=0.25)
        ax.axhline(0, color="grey", linewidth=0.8)
        ax.axvline(5, color="black", linestyle=":", linewidth=0.8)
        ax.set_title(cycle.replace("cycle", "Cycle "))
        ax.set_xlabel("Rise window (years)")
    axes[0].set_ylabel("Mean cross-state slope")
    fig.tight_layout()
    return save(fig, name, folder)
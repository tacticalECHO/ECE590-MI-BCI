"""Figures for paired few-shot calibration; no test-set model selection."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_calibration_figures(summary, subject, out):
    zero = summary.loc[summary.k_per_class == 0].iloc[0]
    styles = {"classifier_only": "tab:blue", "full": "tab:orange"}
    for metric, low, high, filename, ylabel in (
        ("mean_ba", "ba_ci95_low", "ba_ci95_high", "calibration_learning_curve.png", "Balanced accuracy"),
        ("mean_delta_ba", "delta_ci95_low", "delta_ci95_high", "calibration_gain.png", "Balanced accuracy change (percentage points)"),
    ):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        factor = 100 if metric == "mean_delta_ba" else 1
        for method, group in summary.loc[summary.k_per_class > 0].groupby("method"):
            group = group.sort_values("k_per_class")
            x = np.r_[0, group.k_per_class.to_numpy()]
            y = np.r_[zero[metric], group[metric].to_numpy()] * factor
            lower = np.r_[zero[low], group[low].to_numpy()] * factor
            upper = np.r_[zero[high], group[high].to_numpy()] * factor
            ax.plot(x, y, "o-", label=method.replace("_", " "), color=styles[method])
            ax.fill_between(x, lower, upper, alpha=.15, color=styles[method])
        ax.axhline(zero[metric]*factor, color="gray", linestyle="--", label="zero-shot")
        if metric == "mean_ba":
            ax.axhline(.5, color="gray", linestyle=":", label="chance")
            ax.set_ylim(0, 1)
        ax.set_xticks(sorted(summary.k_per_class.unique()))
        ax.set(xlabel="Calibration trials per class", ylabel=ylabel)
        ax.legend(frameon=False)
        fig.tight_layout(); fig.savefig(out / filename, dpi=180); plt.close(fig)
    # Predefined display at the largest requested K, not the best observed K.
    k = subject.k_per_class.max()
    selected = subject[subject.k_per_class == k]
    fig, ax = plt.subplots(figsize=(6, 5.5))
    ax.plot([0, 1], [0, 1], "--", color="gray")
    for method, g in selected.groupby("method"):
        ax.scatter(g.baseline_ba, g.balanced_accuracy, alpha=.65, s=22,
                   label=method.replace("_", " "), color=styles[method])
    ax.set(xlim=(0, 1), ylim=(0, 1), aspect="equal", xlabel="Zero-shot balanced accuracy",
           ylabel="Few-shot balanced accuracy", title=f"Paired subject results: {k} trials/class")
    ax.legend(frameon=False); fig.tight_layout(); fig.savefig(out / "paired_comparison.png", dpi=180); plt.close(fig)
    methods = list(selected.method.unique())
    fig, axes = plt.subplots(len(methods), 1, figsize=(9, 3.1*len(methods)), squeeze=False)
    for method, ax in zip(methods, axes.flat):
        g = selected[selected.method == method].sort_values("delta_ba")
        ax.bar(np.arange(len(g)), 100*g.delta_ba, color=np.where(g.delta_ba >= 0, "tab:blue", "tab:orange"))
        ax.axhline(0, color="gray", linewidth=1)
        ax.set(title=f"{method.replace('_', ' ')} ({k} trials/class)", ylabel="Change (pp)", xlabel="Subjects (sorted within method)")
    fig.tight_layout(); fig.savefig(out / "subject_improvement.png", dpi=180); plt.close(fig)

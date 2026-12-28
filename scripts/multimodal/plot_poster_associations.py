"""Generate the HR–theta and HR–learning figures for the VR stress poster."""

# Shared project modules
import sys as _pipeline_sys
from pathlib import Path as _PipelinePath
_pipeline_scripts = _PipelinePath(__file__).resolve().parents[2] / "scripts"
_pipeline_sys.path[:0] = [str(_pipeline_scripts / "setup"), str(_pipeline_scripts)]


import numpy as np
import pandas as pd
from scipy import stats

# This module configures the non-interactive Matplotlib backend.
from multimodal_associations import MIN_N, OUT, build
from learning_rate.reward_value_alpha import prepare_behavior_data
from project_paths import PLEARNING_DIR
from heart_rate.reactivity import MEAN_REACTIVITY_LABEL

import matplotlib.pyplot as plt


def learning_gain_change():
    """Compare late-minus-early optimal-choice gain across sessions."""
    rows = []
    for path in sorted(PLEARNING_DIR.glob("*_plearning_*.csv")):
        subject, _, session = path.stem.partition("_plearning_")
        if not subject.isdecimal() or session not in {"1", "2"}:
            continue
        trials = prepare_behavior_data(path)
        optimal = trials["chosen"].eq(trials["winner"]).where(
            trials["winner"].isin(["face", "house"])
        )
        early = optimal[trials["trialNumber"].between(1, 6)].mean()
        late = optimal[trials["trialNumber"].between(13, 18)].mean()
        rows.append((subject.zfill(3), session, 100 * (late - early)))

    gains = pd.DataFrame(rows, columns=["subject_id", "session", "gain"])
    gains = gains.pivot(index="subject_id", columns="session", values="gain")
    gains = gains.reindex(columns=["1", "2"])
    return (gains["2"] - gains["1"]).rename("gain_change")


def plot_panel(ax, hr, outcome, title, ylabel):
    pair = pd.concat([hr.rename("hr"), outcome.rename("outcome")], axis=1)
    pair = pair.replace([np.inf, -np.inf], np.nan).dropna()
    label = f"n = {len(pair)}"
    if len(pair) >= MIN_N and pair.nunique().min() > 1:
        rho = stats.spearmanr(pair["hr"], pair["outcome"]).statistic
        draws = np.random.default_rng(122).integers(
            len(pair), size=(3000, len(pair))
        )
        ranks = stats.rankdata(pair.to_numpy()[draws], axis=1)
        ranks -= ranks.mean(axis=1, keepdims=True)
        numerator = (ranks[:, :, 0] * ranks[:, :, 1]).sum(axis=1)
        denominator = np.linalg.norm(ranks, axis=1).prod(axis=1)
        valid = denominator > 0
        label += f"   ρ = {rho:+.2f}"
        if valid.any():
            low, high = np.quantile(
                numerator[valid] / denominator[valid], [0.025, 0.975]
            )
            label += f"   95% CI [{low:+.2f}, {high:+.2f}]"
    else:
        label += "   Insufficient data to estimate ρ"

    ax.scatter(pair["hr"], pair["outcome"], color="#167A78", s=42)
    ax.axvline(0, color="0.6", lw=0.8)
    ax.axhline(0, color="0.6", lw=0.8)
    ax.set_title(f"{title}\n{label}", loc="left", fontsize=11)
    ax.set_xlabel(MEAN_REACTIVITY_LABEL)
    ax.set_ylabel(ylabel)


def main():
    data = build().set_index("subject_id")
    hr = data["hr_mean_vr_vs_pre"]
    theta = data["eeg_post_minus_pre_frontal_theta"]
    gain = learning_gain_change()
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), layout="constrained")
    plot_panel(
        axes[0], hr, theta.abs(), "Magnitude of frontal theta change",
        "|Post − pre theta| (log₁₀ power)",
    )
    plot_panel(
        axes[1], hr, theta, "Direction of frontal theta change",
        "Post − pre theta (log₁₀ power)",
    )
    fig.savefig(folder / "hr_reactivity_vs_frontal_theta.png", dpi=300)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4.3), layout="constrained")
    plot_panel(
        ax, hr, gain, "Change in optimal-choice learning gain",
        "Post − pre learning gain (percentage points)",
    )
    fig.savefig(folder / "hr_reactivity_vs_learning_gain.png", dpi=300)
    plt.close(fig)
    print(f"Saved both poster figures to {folder}")


if __name__ == "__main__":
    main()
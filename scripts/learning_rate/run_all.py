"""Run routine learning rate steps in order."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup"))
from run_pipeline import run_pipeline


STEPS = [

    "run_engagement_learning_pipeline.py",
    "calculate_learning_rates.py",
    "reward_value_alpha.py",
    "all_individuals_with_curve.py",
    "learning_summary_statistics.py",
    "plot_individual_learning_curves.py",
    "plot_group_average_curve.py",
    "group_average_by_winner.py",
    "individual_first_vs_second_halves.py",
    "first_half_vs_second_half.py",
    "learning_rate_analysis.py",
    "learning_slope_analysis.py",
    "winstay_loseswitch_analysis.py",
    "group_winstay_loseswitch_sessions.py",
    "professor_individual_learning_curves.py"
]
OPTIONS = {}


if __name__ == "__main__":
    run_pipeline(__file__, STEPS, OPTIONS)

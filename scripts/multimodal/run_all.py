"""Run routine multimodal steps in order."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup"))
from run_pipeline import run_pipeline


STEPS = [
    "build_multimodal_dataset.py",
    "heart_rate_learning_correlations.py",
    "multimodal_associations.py",
    "plot_poster_associations.py",
]
OPTIONS = {}


if __name__ == "__main__":
    run_pipeline(__file__, STEPS, OPTIONS)

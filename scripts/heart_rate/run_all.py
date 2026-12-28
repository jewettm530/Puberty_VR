"""Run routine heart rate steps in order."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup"))
from run_pipeline import run_pipeline


STEPS = [
    "summarize_heart_rate.py",
]
OPTIONS = {}


if __name__ == "__main__":
    run_pipeline(__file__, STEPS, OPTIONS)

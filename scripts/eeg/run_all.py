"""Run routine eeg steps in order."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "setup"))
from run_pipeline import run_pipeline


STEPS = [
    "summarize_eeg.py",
    "run_reviewed_eeg.py",
]
OPTIONS = {'summarize_eeg.py': ('--availability-only',), 'run_reviewed_eeg.py': ('--skip-associations', '--tiff')}


if __name__ == "__main__":
    run_pipeline(__file__, STEPS, OPTIONS)

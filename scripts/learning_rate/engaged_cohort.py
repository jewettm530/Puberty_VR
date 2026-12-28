from pathlib import Path
import re

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ELIGIBILITY_FILE = (
    PROJECT_ROOT
    / "outputs/learning_rate/task_engagement_screen_rt200"
    / "participant_eligibility.csv"
)
TRIAL_FILENAME = re.compile(
    r"(?P<subject>\d+)_plearning_[12]\.csv", re.IGNORECASE
)


def load_engaged_ids():
    if not ELIGIBILITY_FILE.is_file():
        raise FileNotFoundError(
            "Run the RT200 engagement screen before running learning analyses."
        )

    eligibility = pd.read_csv(ELIGIBILITY_FILE, dtype="string")
    ids = eligibility["subject_id"].str.strip().str.zfill(3)
    passed = (
        eligibility["eligible_for_paired_analysis"].str.strip().str.lower()
    )

    if not ids.str.fullmatch(r"\d+").fillna(False).all() or ids.duplicated().any():
        raise ValueError(f"Invalid or duplicate subject IDs in {ELIGIBILITY_FILE}")
    if not passed.isin(["true", "false"]).all():
        raise ValueError(f"Invalid eligibility flags in {ELIGIBILITY_FILE}")

    engaged_ids = set(ids[passed.eq("true")])
    if not engaged_ids:
        raise ValueError("No participants passed engagement screening in both sessions.")
    return engaged_ids


def engaged_trial_files(paths, engaged_ids):
    for path in paths:
        match = TRIAL_FILENAME.fullmatch(path.name)
        if match and match["subject"].zfill(3) in engaged_ids:
            yield path
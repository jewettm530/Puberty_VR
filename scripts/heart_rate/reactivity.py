"""Canonical HR task reactivity for analyses and reporting."""
import pandas as pd

TASK_HR_COLUMNS = ["vr_prep_mean_hr", "vr_speech_mean_hr", "vr_math_mean_hr"]
MEAN_REACTIVITY_LABEL = "Mean prep, speech, and math HR − pre-VR HR (bpm)"


def task_hr_summary(data):
    """Return complete-stage mean HR, mean reactivity and peak reactivity."""
    values = data.reindex(columns=["pre_vr_mean_hr", *TASK_HR_COLUMNS])
    values = values.apply(pd.to_numeric, errors="coerce")
    values = values.replace([float("inf"), float("-inf")], float("nan"))
    task = values[TASK_HR_COLUMNS]
    pre = values["pre_vr_mean_hr"]
    mean_task = task.mean(axis=1, skipna=False)
    return mean_task, mean_task - pre, task.max(axis=1, skipna=False) - pre

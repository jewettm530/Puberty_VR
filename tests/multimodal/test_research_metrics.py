"""Regression checks for the shared research endpoint definitions."""

# Shared project modules
import sys as _pipeline_sys
from pathlib import Path as _PipelinePath
_pipeline_scripts = _PipelinePath(__file__).resolve().parents[2] / "scripts"
_pipeline_sys.path[:0] = [str(_pipeline_scripts / "setup"), str(_pipeline_scripts)]

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts'))
from eeg.metrics import BANDS, frontal_log10_power, log_beta_alpha, log_beta_alpha_from_log10
from heart_rate.reactivity import task_hr_summary


class ResearchMetricsTests(unittest.TestCase):
    def test_theta_and_frontal_log_ratio(self):
        self.assertEqual(BANDS['theta'], (4., 7.))
        beta = frontal_log10_power(np.log10(9.), np.log10(3.))
        alpha = frontal_log10_power(np.log10(1.), np.log10(3.))
        self.assertAlmostEqual(beta, np.log10(6.))
        self.assertAlmostEqual(log_beta_alpha_from_log10(beta, alpha), np.log(3.))
        self.assertAlmostEqual(log_beta_alpha(6., 2.), np.log(3.))
        self.assertTrue(np.isnan(frontal_log10_power(2., np.nan)))

    def test_heart_rate_uses_three_task_phase_means_and_pre(self):
        data = pd.DataFrame({'pre_vr_mean_hr':[70,70,np.nan],
                             'vr_prep_mean_hr':[72,np.nan,72],
                             'vr_speech_mean_hr':[84,84,84], 'vr_math_mean_hr':[90,90,90]})
        mean, reactivity, peak = task_hr_summary(data)
        np.testing.assert_allclose(mean, [82,np.nan,82], equal_nan=True)
        np.testing.assert_allclose(reactivity, [12,np.nan,np.nan], equal_nan=True)
        np.testing.assert_allclose(peak, [20,np.nan,np.nan], equal_nan=True)

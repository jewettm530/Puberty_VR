"""Check that multimodal inputs and poster figures use the shared endpoints."""

# Shared project modules
import sys as _pipeline_sys
from pathlib import Path as _PipelinePath
_pipeline_scripts = _PipelinePath(__file__).resolve().parents[2] / "scripts"
_pipeline_sys.path[:0] = [str(_pipeline_scripts / "setup"), str(_pipeline_scripts)]

from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

SCRIPTS = Path(__file__).resolve().parents[2] / 'scripts'
sys.path[:0] = [str(SCRIPTS), str(SCRIPTS / 'multimodal')]
import multimodal_associations as associations
import plot_poster_associations as poster
from eeg.metrics import VERSION


class ReportingIntegrationTests(unittest.TestCase):
    def test_multimodal_and_poster_share_reviewed_power_and_complete_task_hr(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            eeg_dir = root / 'data/analysis_data/eeg'
            hr_dir = root / 'data/analysis_data/heart_rate'
            combined_dir = root / 'data/analysis_data/multimodal'
            selection = root / 'data/metadata/eeg_analysis_selection.csv'
            for folder in (eeg_dir, hr_dir, combined_dir, selection.parent):
                folder.mkdir(parents=True)
            ids = ['038', '040']
            pd.DataFrame([{'subject_id': sid, 'phase': phase, 'include': True,
                           'recording': f'{sid}_{phase}_eeg.csv'}
                          for sid in ids for phase in ('pre_vr', 'post_vr')]).to_csv(selection, index=False)
            pd.DataFrame({'subject_id': ids, 'delta_k': [.1, .2]}).to_csv(
                combined_dir / 'heart_rate_learning_subject_summary.csv', index=False)
            pd.DataFrame({'subject_id': ids, 'pre_vr_mean_hr': [70, 70],
                          'vr_prep_mean_hr': [72, np.nan], 'vr_speech_mean_hr': [84, 84],
                          'vr_math_mean_hr': [90, 90]}).to_csv(hr_dir / 'heart_rate_summary_wide.csv', index=False)
            pd.DataFrame({'subject_id': ids, 'pipeline_version': VERSION}).to_csv(
                eeg_dir / 'eeg_frontal_log_bandpower_long.csv', index=False)

            pre = {'af7': (1., 2., 4.), 'af8': (3., 4., 8.)}
            post = {'af7': (2., 2., 8.), 'af8': (6., 4., 16.)}
            wide = {'subject_id': ids}
            for phase, channels in [('anticipation', pre), ('acute_stress_response', post)]:
                for channel, values in channels.items():
                    for band, power in zip(('theta', 'alpha', 'beta'), values):
                        wide[f'{phase}_{channel}_{band}_log10_power'] = np.log10(power)
            pd.DataFrame(wide).to_csv(eeg_dir / 'eeg_frontal_log_bandpower_wide.csv', index=False)

            with patch.multiple(associations, EEG_ANALYSIS_DATA_DIR=eeg_dir,
                                HEART_RATE_ANALYSIS_DATA_DIR=hr_dir, MULTIMODAL_ANALYSIS_DATA_DIR=combined_dir):
                data = associations.build().set_index('subject_id')
                np.testing.assert_allclose(data.hr_mean_vr_vs_pre, [12., np.nan], equal_nan=True)
                np.testing.assert_allclose(data.eeg_post_minus_pre_frontal_theta, np.log10(2.))
                np.testing.assert_allclose(data.eeg_post_minus_pre_frontal_log_beta_alpha_ratio, np.log(2.))
                with patch.object(poster, 'OUT', root / 'poster'),                      patch.object(poster, 'PLEARNING_DIR', root / 'missing_learning'),                      patch.object(poster, 'plot_panel', wraps=poster.plot_panel) as panels:
                    poster.main()
                    first_panel = panels.call_args_list[0].args
                    np.testing.assert_allclose(first_panel[1], [12., np.nan], equal_nan=True)
                    np.testing.assert_allclose(first_panel[2], np.log10(2.))
            self.assertEqual(len(list((root / 'poster/figures').glob('*.png'))), 2)

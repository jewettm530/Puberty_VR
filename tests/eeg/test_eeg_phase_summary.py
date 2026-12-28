"""Subject-weighted descriptive summaries of reviewed log-power phase values."""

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

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts/eeg'))
import eeg_phase_report as report
from metrics import VERSION


def table(**updates):
    result = {name: np.full(4, np.nan) for name in [*report.PHASES, *report.CONTRASTS]}
    result.update(updates)
    return result


def phase_rows(sid, phase, alpha, beta, theta, channel_scale=1):
    return [{'subject_id': sid, 'phase': phase, 'channel': channel,
             'band': band, 'power': value * scale, 'pipeline_version': VERSION,
             'n_windows': 1 if sid == '038' else 1000}
            for channel, scale in [('AF7', 1), ('AF8', channel_scale)]
            for band, value in [('alpha', alpha), ('beta', beta), ('theta', theta)]]


class PhaseSummaryTests(unittest.TestCase):
    def test_summary_averages_subject_logs_with_equal_weights(self):
        a = pd.DataFrame(phase_rows('038', 'pre_vr', 1, 1, 1))
        b = pd.DataFrame(phase_rows('040', 'pre_vr', 100, 100, 100))
        subjects = {'038': report.subject_rows(a, ['AF7', 'AF8']),
                    '040': report.subject_rows(b, ['AF7', 'AF8'])}
        cell = report.summary_statistics(subjects)['Pre-VR'][0]
        self.assertEqual(cell['n'], 2)
        self.assertAlmostEqual(cell['mean'], 1)
        self.assertAlmostEqual(cell['sd'], np.sqrt(2))
        # log10 of pooled raw powers would be log10(50.5), not 1.
        self.assertNotAlmostEqual(cell['mean'], np.log10(50.5))

    def test_contrast_is_paired_before_summary(self):
        complete = pd.DataFrame(phase_rows('038', 'baseline', 10, 10, 10) +
                                phase_rows('038', 'pre_vr', 1000, 1000, 1000))
        missing_pre = pd.DataFrame(phase_rows('040', 'baseline', 1e10, 1e10, 1e10))
        stats = report.summary_statistics({'038': report.subject_rows(complete, ['AF7']),
                                          '040': report.subject_rows(missing_pre, ['AF7'])})
        self.assertEqual(stats['Baseline'][0]['n'], 2)
        self.assertEqual(stats['Pre-VR'][0]['n'], 1)
        anticipation = next(name for name in report.CONTRASTS if name.startswith('Anticipation'))
        self.assertEqual(stats[anticipation][0]['n'], 1)
        self.assertAlmostEqual(stats[anticipation][0]['mean'], 2)
        self.assertTrue(np.isnan(stats[anticipation][0]['sd']))

    def test_missing_and_infinite_values_have_per_measure_counts(self):
        stats = report.summary_statistics({'a': table(**{'Baseline': np.array([1., np.nan, 0., np.inf])}),
                                          'b': table(**{'Baseline': np.array([3., 5., 0., np.nan])})})
        self.assertEqual([x['n'] for x in stats['Baseline']], [2, 1, 2, 0])
        self.assertEqual(stats['Baseline'][2]['mean'], 0)
        self.assertEqual(stats['Baseline'][2]['sd'], 0)
        self.assertEqual(report.summary_cell(stats['Baseline'][3]), 'N/A (n=0)')
        self.assertEqual(report.summary_cell(stats['Baseline'][1]), '5.000000 (N/A); n=1')

    def test_empty_cohort_is_well_defined(self):
        summary = report.summary_statistics({})
        self.assertEqual(len(summary), 7)
        self.assertTrue(all(cell['n'] == 0 for cells in summary.values() for cell in cells))

    def test_frontal_and_ratio_conventions_are_preserved(self):
        rows = pd.DataFrame(phase_rows('038', 'pre_vr', 10, 100, 1000, channel_scale=3))
        v = report.subject_rows(rows, ['AF7', 'AF8'])['Pre-VR']
        np.testing.assert_allclose(v, [np.log10(20), np.log10(200), np.log(10), np.log10(2000)])

    def test_main_refreshes_overall_and_subject_tables_and_excludes_unselected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'data/analysis_data/eeg/eeg_reviewed_phase_bandpower_long.csv'
            source.parent.mkdir(parents=True)
            data = pd.DataFrame(phase_rows('038', 'pre_vr', 10, 100, 1000) +
                                phase_rows('040', 'pre_vr', 1000, 10000, 100000) +
                                phase_rows('999', 'pre_vr', 1e12, 1e12, 1e12))
            data.to_csv(source, index=False)
            selection = pd.DataFrame({'subject_id': ['038', '040', '999'], 'include': [True, True, False]})
            with patch.object(report, 'PROJECT', root), patch.object(report, 'load_selection', return_value=selection):
                report.main()
                target = root / 'outputs/eeg/phase_report/EEG_Phase_Power_Report.txt'
                first = target.read_text()
                self.assertIn('OVERALL SUMMARY', first)
                self.assertIn('2.000000 (1.414214); n=2', first)
                self.assertEqual(first.count('Subject 038'), 1)
                self.assertNotIn('Subject 999', first)
                self.assertIn('Recovery | N/A | N/A | N/A | N/A', first)
                self.assertEqual(first.count('Phase / contrast | Alpha log10'), 9)
                data.loc[data.subject_id.eq('040') & data.band.eq('alpha'), 'power'] = 10
                data.to_csv(source, index=False)
                report.main()
                second = target.read_text()
                self.assertIn('1.000000 (0.000000); n=2', second)
                self.assertNotEqual(first, second)

    def test_stale_exports_still_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root / 'data/analysis_data/eeg/eeg_reviewed_phase_bandpower_long.csv'
            source.parent.mkdir(parents=True)
            data = pd.DataFrame(phase_rows('038', 'pre_vr', 10, 10, 10))
            data['pipeline_version'] = 'old'
            data.to_csv(source, index=False)
            selection = pd.DataFrame({'subject_id': ['038'], 'include': [True]})
            with patch.object(report, 'PROJECT', root), patch.object(report, 'load_selection', return_value=selection):
                with self.assertRaisesRegex(ValueError, 'stale'):
                    report.main()


if __name__ == '__main__':
    unittest.main()

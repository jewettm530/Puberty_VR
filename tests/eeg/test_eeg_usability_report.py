"""Matched-pair report regression checks using audit outputs, without raw EEG."""

# Shared project modules
import sys as _pipeline_sys
from pathlib import Path as _PipelinePath
_pipeline_scripts = _PipelinePath(__file__).resolve().parents[2] / "scripts"
_pipeline_sys.path[:0] = [str(_pipeline_scripts / "setup"), str(_pipeline_scripts)]

from pathlib import Path
import sys
import tempfile
import unittest
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'scripts/eeg'))
from summarize_eeg import write_eeg_usability_report


def row(sid, phase, **changes):
    return {'subject':sid,'phase':phase,'recording':f'{sid}_{phase}_eeg.csv',
            'status':'AUDITED','preprocessing_status':'COMPLETED',
            'windows_total':10,'paired_pass_windows':5,'af7_pass':5,'af8_pass':5,**changes}


class MatchedReportTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def windows(self, records):
        rows=[]
        for rec in records:
            for index in range(rec['windows_total']):
                for channel in ('AF7','AF8'):
                    passed=index<rec['paired_pass_windows']
                    rows.append({**{k:rec[k] for k in ('subject','phase','recording')},
                        'channel':channel,'window_index':index,'hard_pass':passed,
                        'hard_reasons':'' if passed else 'missing_samples','warning_reasons':'',
                        **{k:rec[k] for k in ('preprocessing_id','analysis_id') if k in rec}})
        return pd.DataFrame(rows)

    def write(self, records, windows=None):
        pd.DataFrame(records).to_csv(self.root/'eeg_recording_qc.csv',index=False)
        if windows is None:
            windows=self.windows(records)
        windows.to_csv(self.root/'eeg_window_qc_and_power.csv',index=False)
        return write_eeg_usability_report(self.root).read_text()

    def test_only_matching_passing_prepost_are_reported(self):
        records=[row('029','pre_vr'),row('029','post_vr'),row('029','baseline'),row('029','recovery'),
                 row('032','pre_vr'),  # Missing post.
                 row('035','pre_vr'),row('035','post_vr',paired_pass_windows=4),
                 row('056','pre_vr'),row('056','post_vr',windows_total=11),  # Below 50%.
                 row('057','pre_vr'),row('057','post_vr',status='FAILED'),
                 row('058','pre_vr'),row('058','post_vr',preprocessing_status='FAILED'),
                 row('059','baseline'),row('059','post_vr')]
        report=self.write(records)
        self.assertIn('Matched subjects with passing pre/post pairs: 1',report)
        self.assertIn('Passing pre/post recordings included: 2',report)
        self.assertIn('029_pre_vr_eeg.csv',report)
        self.assertIn('029_post_vr_eeg.csv',report)
        for sid in ('032','035','056','057','058','059'):
            self.assertNotIn(f'Subject {sid}',report)
            self.assertNotIn(f'{sid}_',report)
        self.assertNotIn('029_baseline_eeg.csv',report)
        self.assertNotIn('029_recovery_eeg.csv',report)

    def test_non_rejecting_diagnostic_warning_does_not_change_quality(self):
        records=[row('029','pre_vr'),row('029','post_vr')]
        pd.DataFrame([{'subject':'sub029','phase':'pre_vr','recording':'029_pre_vr_eeg.csv',
                       'top_warnings':'possible_muscle_artifact'}]).to_csv(
                           self.root/'eeg_review_priorities.csv',index=False)
        q=self.windows(records)
        q.loc[0,'warning_reasons']='possible_muscle_artifact'
        report=self.write(records,q)
        self.assertIn('Matched subjects with passing pre/post pairs: 1',report)
        self.assertIn('Audit warnings (report-only quality screen): possible_muscle_artifact',report)
        self.assertIn('AF7 automatic quality flags/unavailable windows: missing_samples (5)',report)

    def test_automatic_quality_flags_screen_pairs_without_changing_calculations(self):
        records=[row(sid,phase,paired_pass_windows=10,af7_pass=10,af8_pass=10)
                 for sid in ('029','032') for phase in ('pre_vr','post_vr')]
        q=self.windows(records)
        bad=q.subject.eq('032') & q.phase.eq('post_vr') & q.channel.eq('AF8') & q.window_index.lt(6)
        q.loc[bad,'warning_reasons']='amplitude_exceeds_limit_uv'
        pd.DataFrame(records).to_csv(self.root/'eeg_recording_qc.csv',index=False)
        q.to_csv(self.root/'eeg_window_qc_and_power.csv',index=False)
        before={p.name:p.read_bytes() for p in self.root.glob('*.csv')}
        report=write_eeg_usability_report(self.root).read_text()
        self.assertIn('Matched subjects with passing pre/post pairs: 1',report)
        self.assertIn('Subject 029',report)
        self.assertNotIn('Subject 032',report)
        self.assertEqual(before,{p.name:p.read_bytes() for p in self.root.glob('*.csv')})
        self.assertTrue(pd.read_csv(self.root/'eeg_window_qc_and_power.csv').hard_pass.all())

    def test_each_original_artifact_flag_is_quality_only(self):
        for flag in ('amplitude_exceeds_limit_uv','flatline','constant_run','boundary_values'):
            with self.subTest(flag=flag):
                records=[row('029',phase,paired_pass_windows=10) for phase in ('pre_vr','post_vr')]
                q=self.windows(records)
                mask=q.phase.eq('post_vr') & q.channel.eq('AF7') & q.window_index.lt(6)
                q.loc[mask,'warning_reasons']=flag
                report=self.write(records,q)
                self.assertIn('Matched subjects with passing pre/post pairs: 0',report)
                self.assertTrue(q.hard_pass.all())

    def test_missing_or_incomplete_window_qc_cannot_be_treated_as_quality_pass(self):
        records=[row('029','pre_vr'),row('029','post_vr')]
        pd.DataFrame(records).to_csv(self.root/'eeg_recording_qc.csv',index=False)
        with self.assertRaisesRegex(ValueError,'Window-level audit is required'):
            write_eeg_usability_report(self.root)
        q=self.windows(records)
        report=self.write(records,q.iloc[:-1])
        self.assertIn('Matched subjects with passing pre/post pairs: 0',report)

    def test_manual_annotations_do_not_change_pre_annotation_report(self):
        # 029 remains a screening candidate, even though calculation selection
        # manually excludes that subject. All human BAD_ marks must be ignored here.
        records=[row('029',phase,paired_pass_windows=10,af7_pass=10,af8_pass=10)
                 for phase in ('pre_vr','post_vr')]
        q=self.windows(records)
        before=self.write(records,q)
        q['hard_pass']=False
        q['hard_reasons']='manual_bad_interval'
        q['manual_rejected']=True
        after=self.write(records,q)
        self.assertIn('Subject 029 - MATCHED PRE/POST CANDIDATE',after)
        self.assertIn('Paired audit-quality passes: 10/10 (100.0%)',after)
        self.assertNotIn('manual_bad_interval',after)
        strip_time=lambda text:'\n'.join(line for line in text.splitlines() if not line.startswith('Generated:'))
        self.assertEqual(strip_time(before),strip_time(after))

    def test_zero_pairs_replaces_previous_report(self):
        self.write([row('029','pre_vr'),row('029','post_vr')])
        report=self.write([row('032','pre_vr')])
        self.assertIn('Matched subjects with passing pre/post pairs: 0',report)
        self.assertIn('No subjects currently have both a passing pre-VR and post-VR recording.',report)
        self.assertNotIn('Subject 029',report)
        self.assertNotIn('Subject 032',report)

    def test_preprocessing_confirmation_is_required(self):
        records=pd.DataFrame([row('029','pre_vr'),row('029','post_vr')]).drop(columns='preprocessing_status')
        records.to_csv(self.root/'eeg_recording_qc.csv',index=False)
        with self.assertRaisesRegex(ValueError,'Rerun EEG_Audit.py'):
            write_eeg_usability_report(self.root)


if __name__=='__main__':
    unittest.main()

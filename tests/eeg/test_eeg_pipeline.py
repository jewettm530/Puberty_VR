"""Regression checks for explicitly selected, source-matched manual EEG analyses."""

# Shared project modules
import sys as _pipeline_sys
from pathlib import Path as _PipelinePath
_pipeline_scripts = _PipelinePath(__file__).resolve().parents[2] / "scripts"
_pipeline_sys.path[:0] = [str(_pipeline_scripts / "setup"), str(_pipeline_scripts)]

from pathlib import Path
import sys,tempfile,unittest,shutil,subprocess,os,json
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import signal

SCRIPTS=Path(__file__).resolve().parents[2]/'scripts'
sys.path.insert(0,str(SCRIPTS/'eeg'))
import preprocessing as prep
from eeg_selection import load_selection,is_selected,filter_windows
import process_all_eeg


class ReviewedEEGTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.root=Path(self.tmp.name)
        shutil.copytree(SCRIPTS/'eeg',self.root/'scripts/eeg',ignore=shutil.ignore_patterns('__pycache__'))
        shutil.copy2(SCRIPTS/'project_paths.py', self.root/'scripts/setup/project_paths.py')
        self.selection=self.root/'data/metadata/eeg_analysis_selection.csv'
        self.selection.parent.mkdir(parents=True)
        self.rows=[{'subject_id':sid,'phase':phase,'recording':f'{sid}_{phase}_eeg.csv',
                    'include':sid in ('038','039'),'selection_cutoff_s':0.}
                   for sid in ('029','035','036','038','039','045') for phase in ('pre_vr','post_vr')]
        self.save_selection()

    def tearDown(self):self.tmp.cleanup()

    def save_selection(self):pd.DataFrame(self.rows).to_csv(self.selection,index=False)

    def source(self,sid='038',phase='pre_vr',spike=False):
        p=self.root/f'data/raw/subject_data/sub{sid}/{sid}_{phase}_eeg.csv'
        p.parent.mkdir(parents=True,exist_ok=True)
        t=np.arange(12*256)/256
        x=725+20*np.sin(2*np.pi*10*t)
        if spike:x[512]=1100
        pd.DataFrame({'TimeStamp':pd.Timestamp('2026-01-01')+pd.to_timedelta(t,unit='s'),
                      'RAW_AF7':x,'RAW_AF8':725+15*np.cos(2*np.pi*6*t)}).to_csv(p,index=False)
        return p

    def review(self,p,marks=()):
        data=prep.process_recording(p,require_manual_review=False)
        sid,phase=prep.recording_identity(p)
        folder=self.root/f'outputs/eeg/manual_annotations/sub{sid}'
        folder.mkdir(parents=True,exist_ok=True)
        path=folder/(p.stem+'_AF7_AF8_processed_'+data['metadata']['preprocessing_id'][:12]+'_span1_intervals.csv')
        rows=[{'preprocessing_id':data['metadata']['preprocessing_id'],'label':label,
               'affected_channels':scope,'recording_start_s':a,'recording_end_s':b}
              for label,scope,a,b in marks]
        pd.DataFrame(rows,columns=['preprocessing_id','label','affected_channels',
                                   'recording_start_s','recording_end_s']).to_csv(path,index=False)
        return path,data

    def command(self,name,*args):
        result=subprocess.run([sys.executable,str(self.root/f'scripts/eeg/{name}.py'),*args],
             cwd=self.root,env={**os.environ,'MPLBACKEND':'Agg'},capture_output=True,text=True)
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_screening_never_reads_annotations_or_manual_subject_exclusions(self):
        p=self.source('029',spike=True)
        with patch.object(prep,'read_manual_intervals',side_effect=AssertionError('Must not read annotations')):
            screen=prep.process_recording(p,screening=True,manual_dir=self.root/'manual')
        self.assertEqual(screen['metadata']['manual_bad_intervals'],0)
        self.assertEqual(screen['metadata']['manual_review_files'],[])
        self.assertTrue(screen['windows'].hard_pass.all())
        self.assertFalse(screen['windows'].manual_rejected.any())
        with self.assertRaisesRegex(prep.IneligibleRecording,'NOT_SELECTED'):
            prep.process_recording(p)

    def test_fixed_two_second_welch(self):
        x=np.sin(2*np.pi*10*np.arange(512)/256)
        f,p=prep.compute_psd(x)
        ef,ep=signal.welch(x,fs=256,window=signal.windows.hann(512,sym=False),nperseg=512,
                          nfft=1024,noverlap=256,detrend=False,scaling='density')
        np.testing.assert_allclose(p,ep);np.testing.assert_array_equal(f,ef)
        with self.assertRaises(prep.IneligibleRecording):prep.compute_psd(x[:-1])

    def test_cohort_and_user_exclusions(self):
        for sid in ('029','035','045','036'):
            p=self.source(sid)
            with self.assertRaisesRegex(prep.IneligibleRecording,'NOT_SELECTED'):
                prep.process_recording(p)
        # Hard user exclusions cannot be overridden accidentally by include=True.
        for r in self.rows:
            if r['subject_id']=='029':r['include']=True
        self.save_selection()
        self.assertFalse(is_selected(self.root,'029','pre_vr'))
        self.assertFalse(is_selected(self.root,'038','baseline'))

    def test_only_manual_bad_marks_reject_artifacts_and_respect_scope(self):
        p=self.source(spike=True)
        self.review(p,[('BAD_blink','AF7',5.1,5.2),('REVIEW_note','AF8',0.,12.),
                       ('BAD_auto_rejected_window','AF8',0.,12.)])
        data=prep.process_recording(p);q=data['windows']
        expected=q.channel.eq('AF7') & q.start_s.lt(5.2) & q.end_s.gt(5.1)
        np.testing.assert_array_equal(q.manual_rejected,expected)
        self.assertTrue(q.loc[expected,'hard_pass'].eq(False).all())
        self.assertTrue(q[q.channel.eq('AF8')].hard_pass.all())
        self.assertTrue(q.loc[q.amplitude_warning,'hard_pass'].all())
        self.assertFalse(q.amplitude_rejected.any())
        self.assertEqual(data['metadata']['manual_bad_intervals'],1)

    def test_every_phase_retains_full_timeline(self):
        for sid, phase, start in [('038','baseline',0), ('039','baseline',0),
                                  ('053','baseline',0), ('039','pre_vr',0),
                                  ('052','post_vr',0), ('053','recovery',0)]:
            with self.subTest(sid=sid, phase=phase):
                data = prep.process_recording(self.source(sid, phase), screening=True)
                self.assertAlmostEqual(data['times'][0], start)
                self.assertTrue(np.isnan(data['psd']).all())
        path = self.source('039')
        for row in self.rows:
            if row['subject_id'] == '039' and row['phase'] == 'pre_vr':
                row['selection_cutoff_s'] = 6.
        self.save_selection()
        self.review(path)
        self.assertEqual(prep.process_recording(path)['times'][0], 0.)

    def test_real_screen_then_reviewed_run_with_four_phases(self):
        raw = [self.source('039', phase) for phase in ('baseline','pre_vr','post_vr','recovery')]
        self.command('EEG_Audit')
        audit_dir = self.root/'outputs/eeg/audit'
        report = audit_dir/'EEG_Usability_Report.txt'
        before = report.read_bytes()
        self.assertIn('039_baseline_eeg.csv', before.decode())
        self.assertFalse((self.root/'outputs/eeg/bandpower').exists())
        # Mimic the viewer's explicitly saved empty and nonempty review files.
        for path in raw[:3]:
            bundle = self.root/'data/processed/eeg/sub039'/(path.stem+'_Preprocessed.npz')
            meta = prep.load_preprocessed(bundle)['metadata']
            folder = self.root/'outputs/eeg/manual_annotations/sub039'
            folder.mkdir(parents=True, exist_ok=True)
            name = f"{path.stem}_AF7_AF8_processed_{meta['preprocessing_id'][:12]}_span1_intervals.csv"
            marks = ([{'preprocessing_id':meta['preprocessing_id'], 'label':'BAD_blink',
                       'affected_channels':'AF7', 'recording_start_s':2.1, 'recording_end_s':2.2}]
                     if meta['phase']=='post_vr' else [])
            pd.DataFrame(marks, columns=['preprocessing_id','label','affected_channels',
                                         'recording_start_s','recording_end_s']).to_csv(folder/name,index=False)
        self.command('batch_eeg_bad_first_half', '--apply')
        self.command('run_reviewed_eeg', '--skip-associations', '--skip-noise-plots')
        self.assertEqual(before, report.read_bytes())
        report_path = self.root/'outputs/eeg/phase_report/EEG_Phase_Power_Report.txt'
        text = report_path.read_text()
        self.assertIn('Subject 039', text)
        self.assertIn('Recovery | N/A | N/A | N/A | N/A', text)
        qc = pd.read_csv(self.root/'outputs/eeg/calculation_qc/eeg_window_qc_and_power.csv')
        self.assertTrue(qc.loc[qc.manual_rejected.eq(True), 'hard_pass'].eq(False).all())
        self.assertGreater(qc.manual_rejected.eq(True).sum(), 0)
        baseline = qc[qc.phase.eq('baseline')]
        self.assertEqual(baseline.start_s.min(), 0)
        np.testing.assert_array_equal(baseline.manual_rejected, baseline.start_s.lt(6))
        self.assertTrue(baseline.loc[baseline.start_s.ge(6), 'hard_pass'].all())

    def test_review_is_required_and_source_changes_invalidate_it(self):
        p=self.source()
        with self.assertRaisesRegex(prep.IneligibleRecording,'MISSING_MATCHING_MANUAL_REVIEW'):
            prep.process_recording(p)
        review,_=self.review(p)
        self.assertTrue(prep.process_recording(p)['windows'].hard_pass.all())
        d=pd.read_csv(p);d.loc[100,'RAW_AF7']+=1;d.to_csv(p,index=False)
        # Empty review files still bind to their processing ID in the filename.
        with self.assertRaisesRegex(prep.IneligibleRecording,'MISSING_MATCHING_MANUAL_REVIEW'):
            prep.process_recording(p)

    def test_gaps_and_missing_samples_are_not_fabricated(self):
        p=self.source();d=pd.read_csv(p);d.loc[100,'RAW_AF7']=np.nan;d.to_csv(p,index=False)
        self.review(p)
        result=prep.process_recording(p)
        self.assertTrue(np.isnan(result['filtered_uv'][100,0]))
        q=result['windows'];bad=q.channel.eq('AF7') & q.window_index.le(100)&q.stop_index.gt(100)
        self.assertTrue(q.loc[bad,'hard_pass'].eq(False).all())
        self.assertTrue(q.loc[bad,'hard_reasons'].str.contains('missing_samples').all())

    def test_audit_collect_and_manual_changes_do_not_touch_source_report(self):
        report=self.root/'outputs/eeg/audit/EEG_Usability_Report.txt'
        report.parent.mkdir(parents=True);report.write_text('Frozen source report: do not edit\n')
        for phase in ('pre_vr','post_vr'):
            p=self.source(phase=phase);self.review(p,[('BAD_','AF7|AF8',3.1,3.2)])
        self.command('calculate_reviewed_eeg','--skip-review-figures','--no-preprocessing-figures')
        self.command('process_all_eeg')
        long=pd.read_csv(self.root/'data/analysis_data/eeg/eeg_frontal_log_bandpower_long.csv',dtype={'subject_id':str})
        self.assertEqual(set(long.subject_id),{'038'})
        self.assertEqual(len(long),12)
        self.assertTrue(long.n_windows.gt(0).all())
        self.assertEqual(report.read_text(),'Frozen source report: do not edit\n')
        # Mark all of post bad: neither member of the analysis pair enters cohort outputs.
        p=self.root/'data/raw/subject_data/sub038/038_post_vr_eeg.csv'
        self.review(p,[('BAD_','AF7|AF8',0.,12.)])
        self.command('calculate_reviewed_eeg','--skip-review-figures','--no-preprocessing-figures')
        self.command('process_all_eeg')
        self.assertTrue(pd.read_csv(self.root/'data/analysis_data/eeg/eeg_frontal_log_bandpower_long.csv').empty)


if __name__=='__main__':unittest.main()

"""Describe the final selected and manually cleaned EEG analysis, without editing the usability report."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from eeg_selection import load_selection

PROJECT=Path(__file__).resolve().parents[2]


def main():
    folder=PROJECT/'outputs/eeg/reviewed_analysis'
    folder.mkdir(parents=True,exist_ok=True)
    source_report=PROJECT/'outputs/eeg/audit/EEG_Usability_Report.txt'
    (folder/'Source_EEG_Usability_Report.txt').write_bytes(source_report.read_bytes())
    selection=load_selection(PROJECT)
    selection.to_csv(folder/'eeg_analysis_selection.csv',index=False)
    audit=pd.read_csv(PROJECT/'outputs/eeg/calculation_qc/eeg_recording_qc.csv',dtype={'subject':str}, keep_default_na=False)
    windows=pd.read_csv(PROJECT/'outputs/eeg/calculation_qc/eeg_window_qc_and_power.csv',dtype={'subject':str})
    rows=[]
    for rec in audit.to_dict('records'):
        sid=rec['subject'].removeprefix('sub').zfill(3)
        q=windows[windows.subject.eq(rec['subject'])&windows.recording.eq(rec['recording'])]
        passed=q.hard_pass.astype(str).str.lower().eq('true')
        manual=q.manual_rejected.astype(str).str.lower().eq('true')
        paired=q.paired_pass.astype(str).str.lower().eq('true')
        p=Path(rec.get('preprocessed_path',''))
        if not p.is_absolute():p=PROJECT/p
        import preprocessing
        meta=preprocessing.load_preprocessed(p)['metadata'] if rec['preprocessing_status']=='COMPLETED' and p.is_file() else {}
        rows.append({'subject_id':sid,'phase':rec['phase'],'recording':rec['recording'],
          'preprocessing_status':rec.get('preprocessing_status',''),
          'error':rec.get('preprocessing_error',''),
          'analysis_start_s':meta.get('analysis_start_s',np.nan),'analysis_end_s':meta.get('analysis_end_s',np.nan),
          'selection':meta.get('selection',''),'manual_intervals':meta.get('manual_bad_intervals',0),
          'matching_review_files':'|'.join(meta.get('manual_review_files',[])),
          'ignored_review_files':'|'.join(meta.get('ignored_annotation_files',[])),
          'total_positions':q.window_index.nunique(),
          'AF7_accepted':int((q.channel.eq('AF7')&passed).sum()),
          'AF8_accepted':int((q.channel.eq('AF8')&passed).sum()),
          'paired_accepted':q.loc[paired,'window_index'].nunique(),
          'manually_rejected_channel_windows':int(manual.sum()),
          'preprocessing_id':meta.get('preprocessing_id',''),'analysis_id':meta.get('analysis_id','')})
    coverage=pd.DataFrame(rows, columns=['subject_id','phase','recording','preprocessing_status','error',
        'analysis_start_s','analysis_end_s','selection','manual_intervals','matching_review_files',
        'ignored_review_files','total_positions','AF7_accepted','AF8_accepted','paired_accepted',
        'manually_rejected_channel_windows','preprocessing_id','analysis_id'])
    coverage.to_csv(folder/'eeg_reviewed_recording_coverage.csv',index=False)
    powers=pd.read_csv(PROJECT/'data/analysis_data/eeg/eeg_frontal_log_bandpower_long.csv',dtype={'subject_id':str})
    paired=powers.pivot(index=['subject_id','channel','band'],columns='phase',values='log10_power')
    paired=paired.reindex(columns=['pre_vr','post_vr'])
    paired['post_minus_pre']=paired.post_vr-paired.pre_vr
    paired.reset_index().to_csv(folder/'eeg_reviewed_pre_post_changes.csv',index=False)
    counts={'selected_subjects':int(selection.loc[selection.include,'subject_id'].nunique()),
            'selected_recordings':int(selection.include.sum()),
            'analyzed_subjects':int(powers.subject_id.nunique()),
            'analyzed_recordings':int(powers.loc[powers.n_windows.gt(0),['subject_id','phase']].drop_duplicates().shape[0]),
            'manual_unusable':['029','035','045'],
            'manual_intervals_applied':int(coverage.manual_intervals.sum()),
            'manually_rejected_channel_windows':int(coverage.manually_rejected_channel_windows.sum())}
    (folder/'reviewed_analysis_status.json').write_text(json.dumps(counts,indent=2)+'\n')
    text=['REVIEWED EEG ANALYSIS',json.dumps(counts,indent=2),'',
          'The pre-annotation screen selects candidates; user exclusions 029,035,045 apply only to calculations.',
          'Only selected recordings with matching manual-review CSVs enter calculations.',
          'Human BAD_ marks exclude overlapping complete 2-s windows for affected channels.',
          'Automatic artifact warnings do not exclude calculation windows.',
          'Baseline from subject 039 onward uses the second elapsed half. Other EEG recordings use the full timeline.',
          'The usability report is produced before annotation cleaning and is unchanged during calculations.',
          'The analysis is conditional on the supplied reviews; unmarked intervals are retained.']
    (folder/'Reviewed_EEG_Analysis.txt').write_text('\n'.join(text)+'\n')
    print(json.dumps(counts))


if __name__=='__main__':main()

#!/usr/bin/env python3
"""Pre-annotation EEG quality screening. Never reads manual annotation files."""
from pathlib import Path
import hashlib,json,re
import pandas as pd
import preprocessing
from EEG_Audit import discover
from summarize_eeg import write_eeg_usability_report

PROJECT=Path(__file__).resolve().parents[2]


def screen(project=PROJECT):
    project=Path(project)
    folder=project/'outputs/eeg/screening'
    folder.mkdir(parents=True,exist_ok=True)
    recordings=[];windows=[]
    paths=[]
    for path in discover(project/'data/raw/subject_data'):
        try:sid,phase=preprocessing.recording_identity(path)
        except ValueError:continue
        if phase in ('pre_vr','post_vr'):paths.append(path)
    for index,path in enumerate(paths,1):
        sid,phase=preprocessing.recording_identity(path)
        base={'subject':'sub'+sid,'phase':phase,'recording':path.name,
              'source':str(path.relative_to(project)),
              'windows_total':0,'paired_pass_windows':0,'preprocessing_id':''}
        try:
            result=preprocessing.process_recording(path,screening=True)
            meta=result['metadata'];q=result['windows'].copy()
            if meta['manual_bad_intervals']!=0 or meta['manual_review_files']:
                raise RuntimeError('Manual annotations leaked into pre-annotation screening')
            for key,value in base.items():
                if key not in q:q[key]=value
            q['preprocessing_id']=meta['preprocessing_id']
            q['audit_version']=preprocessing.VERSION
            windows.append(q)
            base.update(status='AUDITED',preprocessing_status='COMPLETED',
                windows_total=int(q.window_index.nunique()),
                paired_pass_windows=int(q.loc[q.paired_pass,'window_index'].nunique()),
                preprocessing_id=meta['preprocessing_id'],
                selection_cutoff_s=meta['selection_cutoff_s'],selection=meta['selection'],
                analysis_start_s=meta['analysis_start_s'],analysis_end_s=meta['analysis_end_s'],
                manual_bad_intervals=0,error='')
        except preprocessing.IneligibleRecording as exc:
            base.update(status='NOT_FULL_RATE_OR_COMPLETE',preprocessing_status='SKIPPED',error=str(exc))
        except Exception as exc:
            base.update(status='SCREENING_FAILED',preprocessing_status='FAILED',error=f'{type(exc).__name__}: {exc}')
        recordings.append(base)
        print(f"Screen [{index}/{len(paths)}] sub{sid} {phase}: {base['status']}",flush=True)
    if not recordings:raise ValueError('No pre/post EEG inputs found')
    pd.DataFrame(recordings).to_csv(folder/'eeg_recording_qc.csv',index=False)
    columns=list(preprocessing.QC_COLUMNS)+['subject','phase','recording','source','preprocessing_id','audit_version']
    table=pd.concat(windows,ignore_index=True) if windows else pd.DataFrame(columns=columns)
    table.to_csv(folder/'eeg_window_qc_and_power.csv',index=False)
    (folder/'screening_settings.json').write_text(json.dumps({
      'stage':'before_manual_annotation','manual_annotations_read':False,
      'manual_subject_exclusions_applied':False,'pipeline_version':preprocessing.VERSION,
      'window_seconds':2,'step_seconds':1,'amplitude_warning_uv':200,
      'crop_protocol':'Prior second-half crop for 039-052; full timeline otherwise',
      'quality_flags':['amplitude_exceeds_limit_uv','flatline','constant_run','boundary_values'],
      'paired_minimum_windows':5,'paired_minimum_retention':.5},indent=2)+'\n')
    report=write_eeg_usability_report(project/'outputs/eeg/audit',folder)
    return report


def update_analysis_selection(project=PROJECT):
    """Apply manual subject overrides only AFTER the pre-annotation screen."""
    project=Path(project)
    from eeg_selection import MANUALLY_UNUSABLE
    report=project/'outputs/eeg/audit/EEG_Usability_Report.txt'
    text=report.read_text()
    match=re.search(r'^Subjects: (.*)$',text,re.M)
    subjects=set(match[1].split(', ')) if match and match[1]!='None' else set()
    path=project/'data/metadata/eeg_analysis_selection.csv'
    excluded=set(MANUALLY_UNUSABLE)
    if path.is_file():
        old=pd.read_csv(path,dtype={'subject_id':str})
        if 'manual_unusable' in old:
            excluded.update(old.loc[old.manual_unusable.astype(str).str.lower().eq('true'),'subject_id'].str.zfill(3))
    screening=pd.read_csv(project/'outputs/eeg/screening/eeg_recording_qc.csv',dtype={'subject':str}).fillna('')
    rows=[]
    for row in screening.to_dict('records'):
        sid=row['subject'].removeprefix('sub').zfill(3)
        candidate=sid in subjects
        rows.append({'subject_id':sid,'phase':row['phase'],'recording':row['recording'],
            'include':candidate and sid not in excluded,'manual_unusable':sid in excluded,
            'reason':'User: far too noisy to use' if sid in excluded else
                'Pre-annotation usability screen passed' if candidate else 'Pre-annotation screen not passed',
            'report_preprocessing_id':row.get('preprocessing_id',''),
            'selection_cutoff_s':row.get('selection_cutoff_s',0.) or 0.,
            'crop_reason':'Prior crop retained for previously unreviewed first half' if
                float(row.get('selection_cutoff_s',0.) or 0.)>0 else 'Full timeline; manual BAD_ marks apply during calculations'})
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False)
    (path.parent/'eeg_analysis_selection_source.json').write_text(json.dumps({
        'source_report_sha256':hashlib.sha256(report.read_bytes()).hexdigest(),
        'source_report':'outputs/eeg/audit/EEG_Usability_Report.txt',
        'source_report_stage':'before_manual_annotation',
        'screening_subjects':len(subjects),'manual_unusable':sorted(excluded),
        'analysis_subjects_before_window_cleaning':len(subjects-excluded),
        'manual_annotations_affect_report':False},indent=2)+'\n')
    return pd.DataFrame(rows)


if __name__=='__main__':
    screen()
    print('Pre-annotation usability report regenerated. Manual subject overrides were not applied to this report.')

#!/usr/bin/env python3
"""Pre-annotation EEG quality screening. Never reads manual annotation files."""
from pathlib import Path
import argparse
import hashlib
import json
from collections import Counter
import pandas as pd
import preprocessing
from summarize_eeg import write_eeg_usability_report

PROJECT=Path(__file__).resolve().parents[2]


def screen(project=PROJECT, *, raw_offset_uv=725.):
    project=Path(project)
    folder=project/'outputs/eeg/screening'
    folder.mkdir(parents=True,exist_ok=True)
    recordings=[];windows=[]
    paths = []
    for path in preprocessing.discover(project / 'data/raw/subject_data'):
        try:
            _, phase = preprocessing.recording_identity(path)
        except ValueError:
            continue
        if phase in ('baseline', 'pre_vr', 'post_vr', 'recovery'):
            paths.append(path)
    occurrences = Counter(preprocessing.recording_identity(path) for path in paths)
    for index,path in enumerate(paths,1):
        sid,phase=preprocessing.recording_identity(path)
        base={'subject':'sub'+sid,'phase':phase,'recording':path.name,
              'source':str(path.relative_to(project)),
              'windows_total':0,'paired_pass_windows':0,'preprocessing_id':''}
        if occurrences[sid, phase] > 1:
            if not any(row['subject'] == 'sub'+sid and row['phase'] == phase for row in recordings):
                recordings.append({**base, 'status':'AMBIGUOUS_SOURCE',
                                   'preprocessing_status':'SKIPPED',
                                   'error':'Multiple EEG sources for the same subject and phase'})
            continue
        try:
            result=preprocessing.process_recording(path, screening=True, raw_offset_uv=raw_offset_uv)
            bundle = project/'data/processed/eeg'/('sub'+sid)/(path.stem+'_Preprocessed.npz')
            preprocessing.save_preprocessed(result, bundle)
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
    if not recordings:raise ValueError('No recognizable EEG inputs found')
    pd.DataFrame(recordings).to_csv(folder/'eeg_recording_qc.csv',index=False)
    columns = ['subject','phase','recording','source','preprocessing_id','audit_version',
               'channel','window_index','start_s','end_s','hard_pass','hard_reasons','warning_reasons']
    table=pd.concat(windows,ignore_index=True) if windows else pd.DataFrame(columns=columns)
    table.reindex(columns=columns).to_csv(folder/'eeg_screening_windows.csv',index=False)
    (folder/'screening_settings.json').write_text(json.dumps({
      'stage':'before_manual_annotation','manual_annotations_read':False,
      'manual_subject_exclusions_applied':False,'pipeline_version':preprocessing.VERSION,
      'window_seconds':2,'step_seconds':1,'amplitude_warning_uv':200,
      'raw_offset_uv':raw_offset_uv,
      'crop_protocol':'Baseline from 039 onward: second elapsed half; full timeline otherwise',
      'quality_flags':['amplitude_exceeds_limit_uv','flatline','constant_run','boundary_values'],
      'paired_minimum_windows':5,'paired_minimum_retention':.5},indent=2)+'\n')
    report=write_eeg_usability_report(project/'outputs/eeg/audit',folder, include_other_phases=True)
    return report


def update_analysis_selection(project=PROJECT):
    """Apply manual subject overrides only AFTER the pre-annotation screen."""
    project=Path(project)
    from eeg_selection import MANUALLY_UNUSABLE
    report=project/'outputs/eeg/audit/EEG_Usability_Report.txt'
    folder = project/'outputs/eeg/screening'
    settings = json.loads((folder/'screening_settings.json').read_text())
    if settings['pipeline_version'] != preprocessing.VERSION:
        raise ValueError('Run EEG_Audit.py to screen recordings with the current crop policy.')
    screening = pd.read_csv(folder/'eeg_screening_decisions.csv', dtype={'subject':str}).fillna('')
    subjects = set(screening.loc[screening.matched_pre_post, 'subject'])
    path=project/'data/metadata/eeg_analysis_selection.csv'
    excluded=set(MANUALLY_UNUSABLE)
    if path.is_file():
        old=pd.read_csv(path,dtype={'subject_id':str})
        if 'manual_unusable' in old:
            excluded.update(old.loc[old.manual_unusable.astype(str).str.lower().eq('true'),'subject_id'].str.zfill(3))
    rows=[]
    for row in screening.to_dict('records'):
        sid=row['subject'].removeprefix('sub').zfill(3)
        candidate = bool(row['passes_quality_screen']) and sid in subjects
        rows.append({'subject_id':sid,'phase':row['phase'],'recording':row['recording'],
            'include':candidate and sid not in excluded,'manual_unusable':sid in excluded,
            'reason':'User: far too noisy to use' if sid in excluded else
                'Pre-annotation usability screen passed' if candidate else 'Pre-annotation screen not passed',
            'report_preprocessing_id':row.get('preprocessing_id',''),
            'selection_cutoff_s':row.get('selection_cutoff_s',0.) or 0.,
            'crop_reason':'Second-half baseline crop for subject 039 or later' if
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=PROJECT, help='Root Puberty & VR folder')
    parser.add_argument('--raw-offset-uv', type=float, default=725., help='Muse offset in µV, or zero for signed samples')
    args = parser.parse_args()
    screen(args.project.resolve(), raw_offset_uv=args.raw_offset_uv)


if __name__ == '__main__':
    main()

"""Explicit recording eligibility, frozen from the user's supplied usability report."""
from pathlib import Path
import pandas as pd
if __package__:
    from .metrics import VERSION
else:
    from metrics import VERSION

MANUALLY_UNUSABLE = {'029','035','045'}


def normalize_subject(value):
    import re
    match=re.search(r'\d+',str(value))
    return match[0].zfill(3) if match else ''


def load_selection(project):
    path=Path(project)/'data/metadata/eeg_analysis_selection.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing explicit EEG analysis selection: {path}. Run EEG_Audit.py, then run_reviewed_eeg.py.')
    table=pd.read_csv(path,dtype={'subject_id':str},keep_default_na=False)
    table['subject_id']=table.subject_id.map(normalize_subject)
    table['include']=table.include.astype(str).str.lower().eq('true')
    if 'manual_unusable' in table:
        table.loc[table.manual_unusable.astype(str).str.lower().eq('true'),'include']=False
    table.loc[table.subject_id.isin(MANUALLY_UNUSABLE),'include']=False
    if table.duplicated(['subject_id','phase']).any():
        raise ValueError('EEG selection has duplicate subject/phase rows')
    enabled=table[table.include]
    phases=enabled.groupby('subject_id').phase.agg(set)
    if any(not {'pre_vr','post_vr'}.issubset(p) for p in phases):
        raise ValueError('EEG analysis selection requires complete pre_vr/post_vr pairs')
    return table


def is_selected(project, subject, phase, recording=None):
    sid=normalize_subject(subject)
    table=load_selection(project)
    match=table[table.subject_id.eq(sid)&table.phase.eq(str(phase).lower())]
    if match.empty or not bool(match.iloc[0]['include']):
        return False
    return recording is None or str(match.iloc[0].recording).lower()==str(recording).lower()


def project_for_source(path):
    path=Path(path).resolve()
    return next((p for p in path.parents if (p/'data/metadata/eeg_analysis_selection.csv').is_file()),None)


def filter_windows(table, project):
    """Restrict derived EEG analyses, including readers that bypass cohort tables."""
    if 'audit_version' not in table or not table.audit_version.eq(VERSION).all():
        raise ValueError('Stale EEG audit: run scripts/eeg/run_reviewed_eeg.py first')
    selection=load_selection(project)
    selected=selection[selection.include]
    keys=set(zip(selected.subject_id,selected.phase,selected.recording.str.lower()))
    mask=[(normalize_subject(s),str(p).lower(),str(r).lower()) in keys
          for s,p,r in zip(table.subject,table.phase,table.recording)]
    return table.loc[mask].copy()

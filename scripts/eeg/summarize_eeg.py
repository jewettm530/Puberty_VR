#!/usr/bin/env python3
"""Summarize EEG CSVs or single-file ZIP archives from the raw-data index."""

from __future__ import annotations

# Shared project modules
import sys as _pipeline_sys
from pathlib import Path as _PipelinePath
_pipeline_scripts = _PipelinePath(__file__).resolve().parents[2] / "scripts"
_pipeline_sys.path[:0] = [str(_pipeline_scripts / "setup"), str(_pipeline_scripts)]


import sys
from pathlib import Path

import pandas as pd

sys.path.append(str(Path(__file__).resolve().parents[1]))
from project_paths import EEG_ANALYSIS_DATA_DIR, METADATA_DIR, resolve_project_path  # noqa: E402


def summarize_eeg_file(row: pd.Series) -> dict[str, object]:
    stored_path = Path(row["file_path"])
    file_path = resolve_project_path(stored_path)

    base: dict[str, object] = {
        "subject_id": str(row["subject_id"]).zfill(3),
        "file_key": row["file_key"],
        "phase": row["phase"],
        "modality": row["modality"],
        "file_path": str(stored_path),
        "storage_format": file_path.suffix.lower().lstrip("."),
        "file_exists": file_path.exists(),
        "n_rows": 0,
        "n_columns": 0,
        "column_names": "",
        "eeg_schema_valid": False,
        "read_error": "",
    }

    if not file_path.exists():
        base["read_error"] = "file_not_found"
        return base

    try:
        # pandas directly reads ZIP archives that contain exactly one CSV.
        df = pd.read_csv(file_path, low_memory=False)
    except Exception as exc:
        base["read_error"] = str(exc)
        return base

    column_names = [str(column).strip() for column in df.columns]
    has_timestamp = "TimeStamp" in column_names
    has_eeg_signal = any(
        column.startswith(("Delta_", "Theta_", "Alpha_", "Beta_", "Gamma_", "RAW_"))
        for column in column_names
    )
    schema_valid = has_timestamp and has_eeg_signal

    base.update({
        "n_rows": int(len(df)),
        "n_columns": int(len(df.columns)),
        "column_names": "; ".join(column_names),
        "eeg_schema_valid": schema_valid,
        "read_error": "" if schema_valid else "invalid_eeg_schema",
    })
    return base


def main(*, availability_only: bool = False) -> None:
    raw_index_path = METADATA_DIR / "all_raw_data.csv"
    if not raw_index_path.exists():
        raise FileNotFoundError(f"Missing {raw_index_path}. Run raw_data_inventory.py first.")

    raw = pd.read_csv(raw_index_path, dtype={"subject_id": str})
    eeg_files = raw[raw["modality"] == "eeg"].copy()
    columns = ["subject_id", "file_key", "phase", "modality", "file_path",
               "storage_format", "file_exists", "n_rows", "n_columns",
               "column_names", "eeg_schema_valid", "read_error"]
    long_df = pd.DataFrame(
        [summarize_eeg_file(row) for _, row in eeg_files.iterrows()], columns=columns
    )

    EEG_ANALYSIS_DATA_DIR.mkdir(parents=True, exist_ok=True)
    long_path = EEG_ANALYSIS_DATA_DIR / "eeg_file_summary_long.csv"
    wide_path = EEG_ANALYSIS_DATA_DIR / "eeg_file_summary_wide.csv"
    long_df.to_csv(long_path, index=False)

    if long_df.empty:
        pd.DataFrame(columns=["subject_id"]).to_csv(wide_path, index=False)
        return

    availability = long_df.copy()
    availability["available"] = (
        availability["file_exists"].astype(bool)
        & availability["eeg_schema_valid"].astype(bool)
        & availability["read_error"].fillna("").eq("")
    ).astype(int)

    wide_available = availability.pivot_table(
        index="subject_id", columns="phase", values="available", aggfunc="max", fill_value=0
    )
    wide_available.columns = [f"{phase}_eeg_available" for phase in wide_available.columns]

    wide_rows = long_df.pivot_table(index="subject_id", columns="phase", values="n_rows", aggfunc="first")
    wide_rows.columns = [f"{phase}_eeg_n_rows" for phase in wide_rows.columns]

    pd.concat([wide_available, wide_rows], axis=1).reset_index().to_csv(wide_path, index=False)
    print(f"Saved: {long_path}")
    print(f"Saved: {wide_path}")
    if not availability_only:
        write_eeg_usability_report(include_other_phases=True)


def write_eeg_usability_report(audit_dir: Path | None = None, screening_dir: Path | None = None, *, include_other_phases=False) -> Path | None:
    """Report only subjects with passing, preprocessed pre/post VR EEG pairs."""
    from collections import Counter
    from datetime import datetime
    from zoneinfo import ZoneInfo

    explicit_audit_dir = audit_dir is not None
    audit_dir = Path(audit_dir) if explicit_audit_dir else (
        Path(__file__).resolve().parents[2] / 'outputs' / 'eeg' / 'audit')
    source_dir = Path(screening_dir) if screening_dir is not None else (
        audit_dir if explicit_audit_dir else audit_dir.parent/'screening')
    audit_dir.mkdir(parents=True, exist_ok=True)
    output_file = audit_dir / 'EEG_Usability_Report.txt'
    recordings_file = source_dir / 'eeg_recording_qc.csv'
    if not recordings_file.exists():
        print(f'Cannot create usability report: {recordings_file} is missing. Run screen_eeg.py first.')
        return None

    recordings = pd.read_csv(recordings_file, dtype={'subject': str})
    required = {'subject', 'phase', 'status', 'preprocessing_status',
                'windows_total'}
    if not required.issubset(recordings.columns):
        raise ValueError('Audit is missing required preprocessing/QC fields. Rerun EEG_Audit.py: '
                         + ', '.join(sorted(required-set(recordings.columns))))

    def subject_id(value):
        return str(value).lower().removeprefix('sub').strip().zfill(3)

    def number(value):
        value = pd.to_numeric(value, errors='coerce')
        return 0 if pd.isna(value) else int(value)

    recordings['subject'] = recordings.subject.map(subject_id)
    recordings['phase'] = recordings.phase.astype(str).str.strip().str.lower()
    windows_file = source_dir/'eeg_screening_windows.csv' if include_other_phases else source_dir/'eeg_window_qc_and_power.csv'
    if not windows_file.exists():
        raise ValueError('Window-level audit is required for usability screening. Rerun EEG_Audit.py.')
    windows = pd.read_csv(windows_file, dtype={'subject': str})
    window_fields = {'subject','phase','recording','channel','window_index',
                     'hard_pass','hard_reasons','warning_reasons'}
    if not window_fields.issubset(windows.columns):
        raise ValueError('Window-level audit is missing quality-screen fields. Rerun EEG_Audit.py: '
                         + ', '.join(sorted(window_fields-set(windows.columns))))
    windows['subject'] = windows.subject.map(subject_id)
    windows['phase'] = windows.phase.astype(str).str.strip().str.lower()
    # This quality screen is report-only. Never change hard_pass, spectra, saved
    # annotations, or the calculation acceptance policy in the shared preprocessor.
    artifact_flags = {'amplitude_exceeds_limit_uv','flatline','constant_run','boundary_values'}
    def has_artifact_warning(value):
        return bool(artifact_flags.intersection(str(value).split('|')))
    def quality_reasons(row):
        # A manual BAD interval can make calculation hard_pass false, but it is
        # irrelevant to this pre-annotation screen. Technical/automatic flags remain.
        hard={v for v in str(row.hard_reasons).split('|') if v and v!='nan'}
        reasons=hard-{'manual_bad_interval'}
        reasons |= artifact_flags.intersection(str(row.warning_reasons).split('|'))
        if not hard and str(row.hard_pass).lower()!='true':
            reasons.add('unexplained_unavailable_window')
        return '|'.join(sorted(reasons))
    windows['_quality_reasons']=windows.apply(quality_reasons,axis=1) if not windows.empty else pd.Series(dtype=str)
    windows['_quality_pass']=windows._quality_reasons.eq('')
    rows = []
    for rec in recordings.to_dict('records'):
        q = windows[windows.subject.eq(rec['subject']) & windows.phase.eq(rec['phase'])
                    & windows.recording.eq(rec.get('recording',''))
                    & windows.channel.isin(['AF7','AF8'])]
        # Refuse to infer quality from calculation totals or stale audit rows.
        for identity in ('preprocessing_id',):
            if identity in recordings.columns:
                if identity not in q or not str(rec[identity]).strip() or pd.isna(rec[identity]):
                    q = q.iloc[:0]
                else:
                    q = q[q[identity].astype(str).eq(str(rec[identity]))]
        grouped = q.groupby('window_index')
        complete = grouped.channel.agg(lambda values: len(values)==2 and set(values)=={'AF7','AF8'})
        paired_quality = int((complete & grouped['_quality_pass'].all()).sum())
        total = number(rec.get('windows_total'))
        count_matches = len(complete)==total and bool(complete.all())
        rows.append({**rec, 'quality_total':total, 'quality_paired':paired_quality,
                     'quality_af7':int(q.loc[q.channel.eq('AF7'),'_quality_pass'].sum()),
                     'quality_af8':int(q.loc[q.channel.eq('AF8'),'_quality_pass'].sum()),
                     'quality_verified':count_matches})
    screened = pd.DataFrame(rows, columns=list(recordings.columns)+[
        'quality_total','quality_paired','quality_af7','quality_af8','quality_verified'])
    screened['passes_quality_screen'] = (
        screened.preprocessing_status.eq('COMPLETED') & screened.status.eq('AUDITED')
        & screened.quality_verified.eq(True) & screened.quality_total.gt(0)
        & screened.quality_paired.ge(5)
        & (screened.quality_paired/screened.quality_total).ge(.5)
    )
    passing = screened[screened.passes_quality_screen & screened.phase.isin(['pre_vr','post_vr'])].copy()
    phase_counts = passing.groupby('subject').phase.nunique()
    subjects = sorted(phase_counts[phase_counts.eq(2)].index)
    passing = passing[passing.subject.isin(subjects)].copy()
    if include_other_phases:
        screened['matched_pre_post'] = screened.subject.isin(subjects)
        screened.to_csv(source_dir/'eeg_screening_decisions.csv', index=False)
    passing['_phase_order'] = passing.phase.map({'pre_vr':0,'post_vr':1})
    passing = passing.sort_values(['subject','_phase_order'])
    priorities_file = source_dir/'eeg_review_priorities.csv'
    priorities = pd.read_csv(priorities_file, dtype={'subject': str}) if priorities_file.exists() else pd.DataFrame()
    if not priorities.empty:
        priorities['subject'] = priorities.subject.map(subject_id)

    lines = [
        'PUBERTY & VR - MATCHED PRE/POST EEG USABILITY REPORT', '='*65,
        f"Generated: {datetime.now(ZoneInfo('America/New_York')).strftime('%Y-%m-%d %H:%M:%S %Z')}",
        f'Matched subjects with passing pre/post pairs: {len(subjects)}',
        f'Passing pre/post recordings included: {len(passing)}',
        'Subjects: ' + (', '.join(subjects) or 'None'), '',
        'PAIR INCLUSION CRITERIA',
        '  Both PRE-VR and POST-VR must independently satisfy:',
        '  - Preprocessing status COMPLETED and audit status AUDITED',
        '  - >=50% paired AF7/AF8 audit-quality retention',
        '  - >=5 paired audit-quality passing 2-second windows',
        '  Report-only quality screen: no amplitude, flatline, constant-run or',
        '  boundary flags in either channel; valid data are required. Manual marks are ignored.',
        '  Calculation acceptance counts alone are NOT used to establish usability.', '',
        'Pre/post candidates are listed as matched passing pairs.', '',
        'PROCESSING',
        '  Fixed 2-s Hann Welch epochs, 1-s step, nominal 256 Hz.',
        '  All recordings use the full elapsed timeline.',
        '  This report is generated BEFORE manual annotations and subject overrides.',
        '  Human BAD_ marks and manual subject exclusions do not affect this screen.',
        '  Automatic artifact warnings affect THIS REPORT quality screen only.',
        '  Later calculations apply manual subject exclusions and human BAD_ marks.',
        '  Missing/invalid data cannot supply valid complete spectral windows.',
        '  These are provisional candidates; passing is not manual approval.', '',
        '='*65, 'MATCHED PRE/POST RECORDING RESULTS', '='*65, '',
    ]
    if not subjects:
        lines.append('No subjects currently have both a passing pre-VR and post-VR recording.')
    for sid in subjects:
        lines.extend([f'Subject {sid} - MATCHED PRE/POST CANDIDATE', ''])
        for rec in passing[passing.subject.eq(sid)].to_dict('records'):
            phase = rec['phase']
            count = number(rec['quality_total'])
            paired_count = number(rec['quality_paired'])
            lines.extend([
                f"  {phase.upper().replace('_', '-')} | {rec.get('recording', 'Unknown')}",
                '    Preprocessing: COMPLETED | Audit: AUDITED | PROVISIONAL PASS',
                f'    Total 2-second window positions: {count}',
                f"    AF7 audit-quality passes: {number(rec.get('quality_af7'))}/{count}",
                f"    AF8 audit-quality passes: {number(rec.get('quality_af8'))}/{count}",
                f'    Paired audit-quality passes: {paired_count}/{count} ({100*paired_count/count:.1f}%)',
            ])
            subset = windows
            if not subset.empty:
                subset = subset[subset.subject.eq(sid) & subset.phase.eq(phase)]
                if 'recording' in subset and 'recording' in rec:
                    subset = subset[subset.recording.eq(rec['recording'])]
            for channel in ('AF7', 'AF8'):
                reasons = Counter()
                if not subset.empty and {'channel', 'hard_pass', 'hard_reasons'}.issubset(subset.columns):
                    rejected = subset[subset.channel.eq(channel)
                                      & ~subset['_quality_pass']]
                    for text in rejected['_quality_reasons'].dropna():
                        reasons.update(reason for reason in str(text).split('|') if reason)
                description = ', '.join(f'{reason} ({n})' for reason,n in reasons.most_common(5)) or 'None reported'
                lines.append(f'    {channel} automatic quality flags/unavailable windows: {description}')
            details = priorities
            if not details.empty:
                details = details[details.subject.eq(sid) & details.phase.eq(phase)]
                if 'recording' in details and 'recording' in rec:
                    details = details[details.recording.eq(rec['recording'])]
                if not details.empty:
                    warnings = details.iloc[0].get('top_warnings', '')
                    warnings = 'None reported' if pd.isna(warnings) or not str(warnings).strip() else str(warnings).replace('|', ', ')
                    lines.append('    Audit warnings (report-only quality screen): '+warnings)
            lines.append('')
    if include_other_phases:
        lines.extend(['', 'BASELINE AND RECOVERY CANDIDATES', ''])
        candidates = screened[screened.passes_quality_screen & screened.phase.isin(['baseline','recovery'])]
        for rec in candidates.sort_values(['subject','phase']).to_dict('records'):
            lines.append(f"  {rec['recording']} | {rec['quality_paired']}/{rec['quality_total']} paired quality windows")
        if candidates.empty:
            lines.append('  None passed.')
        lines.extend(['', 'RECORDINGS WITH SOURCE OR PREPROCESSING ISSUES', ''])
        for rec in screened[~screened.status.eq('AUDITED')].to_dict('records'):
            lines.append(f"  {rec['recording']} | {rec['status']} | {rec.get('error', '')}")
    lines.extend(['', 'Counts describe overlapping channel-windows, not distinct artifact events.',
                  'Source: annotation-independent outputs/eeg/screening/ tables.',
                  'The full audit CSVs retain all recording statuses and exclusion details.'])
    output_file.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'EEG usability report saved: {output_file}')
    return output_file


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--usability-only', action='store_true',
                        help='Regenerate the matched pre/post report from existing audit outputs')
    parser.add_argument("--availability-only", action="store_true",
                        help="Refresh file availability without rewriting the usability report")
    args = parser.parse_args()
    if args.usability_only:
        write_eeg_usability_report(include_other_phases=True)
    else:
        main(availability_only=args.availability_only)

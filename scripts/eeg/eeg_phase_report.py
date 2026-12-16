#!/usr/bin/env python3
"""Recalculate four-phase EEG log-power tables and within-subject contrasts.

Run from the project root: python3 scripts/eeg/eeg_phase_report.py
Requires the current preprocessing.py and data/metadata/eeg_analysis_selection.csv.
Unreviewed baseline/recovery are provisional; pre/post require matching reviews.
Never edits the screening report, selection metadata or annotation files.
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd

import preprocessing as prep
from eeg_selection import load_selection, normalize_subject

PHASES = ('baseline', 'pre_vr', 'post_vr', 'recovery')
LABELS = {'baseline': 'Baseline phase', 'pre_vr': 'Pre-VR phase',
          'post_vr': 'Post-VR phase', 'recovery': 'Recovery phase'}
CONTRASTS = (('Anticipation (pre-baseline)', 'pre_vr', 'baseline'),
             ('Acute response (post-pre)', 'post_vr', 'pre_vr'),
             ('Recovery (recovery-post)', 'recovery', 'post_vr'))
VIEWS = ('Frontal mean (AF7/AF8)', 'AF7', 'AF8')
METRICS = ('alpha_log10', 'beta_log10', 'ln_beta_alpha', 'theta_log10')


def summarize_windows(windows: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Mean accepted linear power per channel; equal channel mean, then log.

    This matches the existing pipeline's log10(mean accepted band power).
    The frontal mean requires usable values in BOTH channels for every band.
    """
    powers = {}
    for channel in prep.CHANNELS:
        rows = windows.loc[windows.channel.eq(channel) & windows.hard_pass]
        powers[channel] = {b: float(rows[b].mean()) for b in ('alpha', 'beta', 'theta')}
    powers[VIEWS[0]] = {b: float(np.mean([powers[c][b] for c in prep.CHANNELS]))
                       for b in ('alpha', 'beta', 'theta')}
    values = {}
    for view, p in powers.items():
        values[view] = {b + '_log10': float(np.log10(p[b]))
                        if np.isfinite(p[b]) and p[b] > 0 else np.nan
                        for b in ('alpha', 'beta', 'theta')}
        a, b = p['alpha'], p['beta']
        values[view]['ln_beta_alpha'] = float(np.log(b) - np.log(a)) \
            if np.isfinite([a, b]).all() and min(a, b) > 0 else np.nan
    return values


def empty_values():
    return {view: {key: np.nan for key in METRICS} for view in VIEWS}


def find_recording(project, subject, phase, selection):
    """Require an unambiguous source; selected pre/post filenames are authoritative."""
    folder = project / 'data/raw/subject_data' / ('sub' + subject)
    names = [f'{subject}_{phase}_eeg.csv', f'{subject}_{phase}_eeg.zip']
    if phase in {'pre_vr', 'post_vr'}:
        rows = selection.loc[selection.subject_id.eq(subject) & selection.phase.eq(phase)]
        if rows.empty:
            return None
        names = [str(rows.iloc[0].recording)]
    candidates = [folder / name for name in names if (folder / name).is_file()]
    if len(candidates) > 1:
        raise ValueError('Ambiguous CSV/ZIP duplicates: ' + ', '.join(map(str, candidates)))
    return candidates[0] if candidates else None


def phase_result(project, subject, phase, selection, require_reviewed=False):
    result = {'status': 'MISSING', 'reviewed': False, 'values': empty_values(),
              'path': '', 'preprocessing_id': '', 'analysis_id': '',
              'review_files': [], 'ignored_reviews': [], 'error': '',
              'accepted': {}, 'rejected': {}, 'total': {}, 'bundle': ''}
    try:
        path = find_recording(project, subject, phase, selection)
        if path is None:
            return result
        result['path'] = str(path.relative_to(project))
        supplemental = phase in {'baseline', 'recovery'}
        data = prep.process_recording(
            path, require_manual_review=(require_reviewed or not supplemental),
            allow_supplemental_phases=supplemental, project_root=project)
        meta, windows = data['metadata'], data['windows']
        result.update(preprocessing_id=meta['preprocessing_id'], analysis_id=meta['analysis_id'],
                      reviewed=bool(meta['manual_review_files']), review_files=meta['manual_review_files'],
                      ignored_reviews=meta['ignored_annotation_files'],
                      start_s=meta['analysis_start_s'], end_s=meta['analysis_end_s'],
                      crop=meta['selection'], manual_intervals=meta['manual_bad_intervals'])
        # Make newly encountered baseline/recovery available to the existing viewer.
        # Preserve the original bundle if its waveform identity already matches.
        bundle = project / 'data/processed/eeg' / ('sub' + subject) / (path.stem + '_Preprocessed.npz')
        if supplemental:
            same = False
            if bundle.is_file():
                try:
                    same = prep.load_preprocessed(bundle)['metadata']['preprocessing_id'] == meta['preprocessing_id']
                except (ValueError, KeyError, OSError):
                    same = False
            if not same:
                prep.save_preprocessed(data, bundle)
            result['bundle'] = str(bundle.relative_to(project))
        for channel in prep.CHANNELS:
            rows = windows[windows.channel.eq(channel)]
            result['total'][channel] = len(rows)
            result['accepted'][channel] = int(rows.hard_pass.sum())
            result['rejected'][channel] = int(rows.manual_rejected.sum())
        result['values'] = summarize_windows(windows)
        if not all(result['accepted'].values()):
            result['status'] = 'NO_USABLE_WINDOWS' if not any(result['accepted'].values()) else 'PARTIAL_CHANNEL_DATA'
        else:
            result['status'] = 'REVIEWED' if result['reviewed'] else 'PROVISIONAL_UNREVIEWED'
        if result['ignored_reviews']:
            result['status'] += '; IGNORED_REVIEW_FILES'
    except Exception as exc:
        result['status'] = 'UNAVAILABLE'
        result['error'] = f'{type(exc).__name__}: {exc}'
    return result


def table_rows(results, view):
    rows = []
    for phase in PHASES:
        rows.append((LABELS[phase], results[phase]['values'][view], results[phase]['status']))
    for label, later, earlier in CONTRASTS:
        a, b = results[later], results[earlier]
        values = {key: a['values'][view][key] - b['values'][view][key] for key in METRICS}
        if not all(np.isfinite(list(values.values()))):
            status = 'INCOMPLETE'
        elif not (a['reviewed'] and b['reviewed']):
            status = 'PROVISIONAL'
        else:
            status = 'REVIEWED_INPUTS'
        rows.append((label, values, status))
    return rows


def render_table(results, view):
    headings = ['Phase / contrast', 'Alpha log10', 'Beta log10', 'ln(beta/alpha)', 'Theta log10', 'Status']
    rows = [[label] + [f'{values[key]:.6f}' if np.isfinite(values[key]) else 'N/A' for key in METRICS] + [status]
            for label, values, status in table_rows(results, view)]
    widths = [max(len(row[i]) for row in [headings] + rows) for i in range(len(headings))]
    def line(row):
        return ' | '.join(value.ljust(width) for value, width in zip(row, widths))
    return '\n'.join([line(headings), '-+-'.join('-' * width for width in widths)] + [line(row) for row in rows])


def build_report(project: Path, *, subjects=None, require_reviewed=False, output=None):
    project = project.resolve()
    selection = load_selection(project)
    selected = sorted(selection.loc[selection.include, 'subject_id'].unique())
    if subjects:
        requested = {normalize_subject(s) for s in subjects}
        invalid = requested - set(selected)
        if invalid:
            raise ValueError('Subjects not in the selected pre/post cohort: ' + ', '.join(sorted(invalid)))
        selected = [s for s in selected if s in requested]
    if not selected:
        raise ValueError('No selected EEG subjects. Run the pre-annotation screen/selection workflow first.')
    output = Path(output) if output else project / 'outputs/eeg/phase_report/EEG_Phase_Power_Report.txt'
    if not output.is_absolute():
        output = project / output
    lines = ['EEG PHASE POWER AND WITHIN-SUBJECT CONTRAST REPORT',
             'Generated: ' + datetime.now().astimezone().isoformat(timespec='seconds'),
             'Selected subjects: ' + ', '.join(selected), '',
             'Alpha, beta, theta: log10(mean accepted linear band power in uV^2).',
             'ln(beta/alpha) = ln(mean beta power) - ln(mean alpha power); natural log.',
             'Each contrast subtracts transformed phase values; no raw power differences.',
             'A log10 power contrast is log10(later power / earlier power).',
             'A ratio contrast is ln[(beta/alpha)_later / (beta/alpha)_earlier].',
             'Frontal mean: equal-weight AF7/AF8 linear channel-power means, THEN transform.',
             'Channel powers use their own accepted windows, matching the existing pipeline.',
             'Frontal values require both channels; missing values never become zero.',
             'Fixed 2-s periodic Hann Welch windows, 1-s step, 1024-point FFT at 256 Hz.',
             'Bands: theta 4-8, alpha 8-13, beta 13-30 Hz (inclusive bin edges) (existing pipeline).',
             'Only source-matched human BAD_ marks reject artifacts; automatic flags are warnings.',
             'Missing/nonfinite samples, unavailable filtering and invalid timing cannot supply PSDs.',
             'Pre/post require matching review files. Unreviewed baseline/recovery are provisional.',
             'REVIEWED means a matching saved review exists, not proof every span was inspected.',
             'Unmarked intervals are retained; explicit GOOD annotations are not required.',
             'Existing pre/post crop settings are retained; baseline/recovery use full timelines.',
             'Eligibility is read from the existing selection; 029/035/045 remain excluded.',
             'This report does not change EEG_Usability_Report.txt or the main pre/post analysis cohort.',
             'Rebuilt from raw sources and current manual annotation CSVs on every invocation.',
             'Review mode: ' + ('ALL phases require reviews' if require_reviewed else 'Unreviewed baseline/recovery allowed provisionally'), '']
    status_rows = []
    failures = 0
    for subject in selected:
        print('Recalculating subject ' + subject, flush=True)
        results = {p: phase_result(project, subject, p, selection, require_reviewed) for p in PHASES}
        lines += ['=' * 100, 'SUBJECT ' + subject, '']
        for view in VIEWS:
            lines += [view, render_table(results, view), '']
        lines += ['Recording / annotation provenance:']
        for phase, info in results.items():
            failures += int(info['status'] == 'UNAVAILABLE')
            lines += [f'  {phase}: {info["status"]}; source={info["path"] or "not found"}',
                      f'    Accepted AF7/AF8={info["accepted"]}; total={info["total"]}; manually rejected={info["rejected"]}',
                      f'    Reviews={info["review_files"]}; ignored={info["ignored_reviews"]}',
                      f'    preprocessing_id={info["preprocessing_id"]}; analysis_id={info["analysis_id"]}']
            if 'crop' in info:
                lines += [f'    Timeline={info["crop"]}: {info["start_s"]:.3f} to {info["end_s"]:.3f} s']
            if info['error']:
                lines += ['    ' + info['error']]
            status_rows.append({'subject_id': subject, 'phase': phase, 'status': info['status']})
        lines += ['']
    output.parent.mkdir(parents=True, exist_ok=True)
    # Replace only after the complete current report has been constructed.
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=output.parent, delete=False) as f:
        f.write('\n'.join(lines) + '\n')
        temp = Path(f.name)
    temp.replace(output)
    print(f'Saved {output} ({len(selected)} subjects; {failures} unavailable recordings).')
    return output, pd.DataFrame(status_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--subjects', nargs='+', help='Optional subset of selected subject IDs')
    parser.add_argument('--require-reviewed', action='store_true', help='Suppress unreviewed baseline/recovery values')
    parser.add_argument('--output', type=Path, help='Optional report path; relative paths are relative to project root')
    args = parser.parse_args()
    try:
        build_report(args.project, subjects=args.subjects, require_reviewed=args.require_reviewed, output=args.output)
    except (ValueError, FileNotFoundError) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()

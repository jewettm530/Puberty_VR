#!/usr/bin/env python3
"""Report EEG phase levels and contrasts calculated from matched manual reviews."""
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_selection import load_selection
from metrics import BANDS, VERSION, log_beta_alpha

PROJECT = Path(__file__).resolve().parents[2]
PHASES = {
    'Baseline': 'baseline', 'Pre-VR': 'pre_vr',
    'Post-VR': 'post_vr', 'Recovery': 'recovery',
}
CONTRASTS = {
    'Anticipation (Pre − Baseline)': ('Pre-VR', 'Baseline'),
    'Acute response (Post − Pre)': ('Post-VR', 'Pre-VR'),
    'Recovery (Recovery − Post)': ('Recovery', 'Post-VR'),
}


def power_row(rows, channels):
    powers = rows.pivot(index='channel', columns='band', values='power')
    mean = powers.reindex(index=channels, columns=list(BANDS)).mean(skipna=False)
    theta, alpha, beta = mean[['theta', 'alpha', 'beta']]
    log10 = np.log10(mean.where(mean.gt(0)))
    return np.array([log10.alpha, log10.beta, log_beta_alpha(beta, alpha), log10.theta])


VIEWS = {'Frontal (AF7/AF8)': ['AF7', 'AF8'], 'AF7': ['AF7'], 'AF8': ['AF8']}
METRIC_NAMES = ['Alpha log10', 'Beta log10', 'ln(beta/alpha)', 'Theta log10']


def subject_rows(subject, channels):
    """Return phase values and paired differences before any cohort averaging."""
    levels = {name: power_row(subject[subject.phase.eq(phase)], channels)
              for name, phase in PHASES.items()}
    contrasts = {name: levels[later] - levels[earlier]
                 for name, (later, earlier) in CONTRASTS.items()}
    return {**levels, **contrasts}


def summary_statistics(subject_tables):
    """Equal subject weights; finite values counted separately for each measure.

    subject_tables is keyed by subject ID, so a subject cannot receive extra
    weight because it has more accepted windows, channels, or recordings.
    """
    summary = {}
    for row in [*PHASES, *CONTRASTS]:
        values = np.asarray([table[row] for table in subject_tables.values()], dtype=float)
        values = values.reshape(-1, len(METRIC_NAMES))
        cells = []
        for column in values.T:
            finite = column[np.isfinite(column)]
            n = len(finite)
            cells.append({'n': n, 'mean': float(finite.mean()) if n else np.nan,
                          'sd': float(finite.std(ddof=1)) if n > 1 else np.nan})
        summary[row] = cells
    return summary


def summary_cell(cell):
    if cell['n'] == 0:
        return 'N/A (n=0)'
    sd = f"{cell['sd']:.6f}" if np.isfinite(cell['sd']) else 'N/A'
    return f"{cell['mean']:.6f} ({sd}); n={cell['n']}"


def render_summary(subject_tables):
    lines = ['Phase / contrast | ' + ' | '.join(METRIC_NAMES)]
    for row, cells in summary_statistics(subject_tables).items():
        lines.append(' | '.join([row, *(summary_cell(cell) for cell in cells)]))
    return lines


def main():
    selection = load_selection(PROJECT)
    ids = sorted(selection.loc[selection.include, 'subject_id'].unique())
    path = PROJECT/'data/analysis_data/eeg/eeg_reviewed_phase_bandpower_long.csv'
    if not path.is_file():
        raise FileNotFoundError(f'Missing reviewed EEG power table: {path}. Run scripts/eeg/run_reviewed_eeg.py --skip-associations.')
    long = pd.read_csv(path, dtype={'subject_id': str})
    if not long.pipeline_version.eq(VERSION).all():
        raise ValueError('EEG bandpower exports are stale. Run run_reviewed_eeg.py.')
    report = PROJECT/'outputs/eeg/phase_report/EEG_Phase_Power_Report.txt'
    report.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        'EEG phase power and contrasts — reviewed inputs',
        'Generated: ' + datetime.now().astimezone().isoformat(timespec='seconds'),
        f'Selected subjects: {len(ids)}',
        'Theta 4–7 Hz | Alpha 8–13 Hz | Beta 13–30 Hz',
        'Band powers = log10(mean accepted linear power).',
        'Frontal values require AF7 and AF8 and average linear channel power first.',
        'Ratio = ln(mean beta power) − ln(mean alpha power). Contrasts are later minus earlier.',
        'Only source-matched manual reviews contribute. N/A indicates unavailable values.',
        'Each phase is shown when reviewed and calculable. A contrast requires both phases.',
    ]
    # Keep full-precision subject values for both the summaries and subject tables.
    tables = {label: {} for label in VIEWS}
    for sid in ids:
        subject = long[long.subject_id.eq(sid)]
        for label, channels in VIEWS.items():
            tables[label][sid] = subject_rows(subject, channels)
    lines.extend([
        '', 'OVERALL SUMMARY — ALL SELECTED SUBJECTS WITH AVAILABLE REVIEWED VALUES',
        'Cells show mean (sample SD); n = contributing subjects for that measure.',
        'Each subject has equal weight; accepted window counts do not weight subjects.',
        'Summary means/SDs describe transformed subject values, not pooled raw powers.',
        'Contrasts are calculated within subject first and require both reviewed phases.',
        'Available subjects may differ by phase, contrast, channel, and measure; check n.',
        'N/A is excluded, never replaced with zero. SD is N/A when n < 2.',
        'These are descriptive summaries; no significance tests are performed.',
    ])
    for label in VIEWS:
        lines.extend(['', label, *render_summary(tables[label])])
    lines.extend(['', 'SUBJECT-LEVEL TABLES'])
    for sid in ids:
        lines.extend(['', f'Subject {sid}'])
        for label in VIEWS:
            lines.extend(['', label, 'Phase / contrast | ' + ' | '.join(METRIC_NAMES)])
            for name, values in tables[label][sid].items():
                cells = [f'{value:.6f}' if np.isfinite(value) else 'N/A' for value in values]
                lines.append(' | '.join([name, *cells]))
    report.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(f'Phase report saved: {report}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    try:
        main()
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))

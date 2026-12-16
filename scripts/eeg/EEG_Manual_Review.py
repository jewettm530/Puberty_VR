#!/usr/bin/env python3
"""Manually annotate saved, preprocessed AF7/AF8 EEG with MNE.

Run from the Puberty_VR project directory:
  python3 scripts/eeg/EEG_Manual_Review.py --subject 029 --phase pre_vr --channel ALL
  python3 scripts/eeg/EEG_Manual_Review.py --subject 029 --phase pre_vr --channel AF7 --start 195
  python3 scripts/eeg/EEG_Manual_Review.py --subject 029 --phase pre_vr --channel AF7 --list-flags

This viewer does not change the source recording or automatically classify artifacts.
Annotations are stored in MNE FIF format plus a reviewer-friendly CSV, separately
for each recording, displayed channel selection, and continuous time span.
The PDF covers every saved preprocessed sample, including unannotated sections
and all continuous spans; annotations from matching saved reviews are overlaid.
Use --export-pdf-only to regenerate it without reopening the viewer.

Important: The display assumes RAW values are microvolts. Verify the acquisition
unit definition before interpreting absolute amplitudes or PSD. Original RAW
samples (not the visual scaling) are unchanged.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import mne
import preprocessing
import numpy as np
import pandas as pd

FS = 256.0  # Nominal Muse raw EEG sample rate; do not infer from rounded timestamp dt.
CHANNEL_COLUMNS = {'AF7': 'RAW_AF7', 'AF8': 'RAW_AF8'}
CHANNEL_ORDER = list(CHANNEL_COLUMNS)
LEGACY_TIMELINE_COLUMNS = ('RAW_TP9', 'RAW_TP10')


def project_dir():
    script = Path(__file__).resolve()
    for p in script.parents:
        if (p / 'data' / 'raw' / 'subject_data').is_dir():
            return p
    return Path.cwd()


def spans_for_times(seconds):
    cuts = np.flatnonzero(np.diff(seconds) > 3.5 / FS) + 1
    starts = np.r_[0, cuts]
    ends = np.r_[cuts, len(seconds)]
    return [(int(s), int(e)) for s, e in zip(starts, ends)]


def select_span(spans, times, start):
    if start is not None:
        for i, (a, b) in enumerate(spans):
            if times[a] <= start <= times[b-1]:
                return i
        choices = ', '.join(f'{times[a]:.2f}–{times[b-1]:.2f}' for a,b in spans)
        raise ValueError(f'Requested --start={start} s falls outside available continuous spans: {choices}')
    return max(range(len(spans)), key=lambda i: spans[i][1] - spans[i][0])


def print_audit_flags(project, source, channel, audit_windows=None, limit=20):
    if audit_windows is not None:
        audit_path = audit_windows
    else:
        audit_path = project / 'outputs/eeg/screening/eeg_screening_windows.csv'
    if not audit_path.exists():
        print(f'No audit window report at: {audit_path}; pass --audit-windows if stored elsewhere')
        return
    df = pd.read_csv(audit_path, low_memory=False)
    f = df[df['recording'].astype(str) == source.name].copy()
    channels = CHANNEL_ORDER if channel in ('ALL', 'BOTH') else [channel]
    f = f[f.channel.isin(channels)]
    if f.empty:
        print(f'No audit window entries for {source.name} / {channel}')
        return
    hard = f['hard_reasons'].fillna('').astype(str).str.strip()
    warning = f['warning_reasons'].fillna('').astype(str).str.strip()
    flagged = f[(hard != '') | (warning != '')].copy()
    flagged['severity'] = np.where(flagged['hard_reasons'].fillna('').astype(str) != '', 'HARD_FLAG', 'WARNING')
    flagged['reason'] = flagged['hard_reasons'].fillna('').astype(str) + ' ' + flagged['warning_reasons'].fillna('').astype(str)
    flagged = flagged.sort_values(['severity','start_s'], ascending=[True, True])
    print(f'\nAudit flags for {source.name}: {len(flagged)} flagged channel-windows')
    if not flagged.empty:
        print(flagged[['channel','start_s','end_s','severity','reason']].head(limit).to_string(index=False))
    print('\nTo view one, use --start <start_s>. These are automated SUSPECTED artifacts.')


def recording_pdf_annotations(data, output_dir, channels, *, sidecars=False):
    """Collect current-processing manual marks from every saved review span."""
    meta = data['metadata']
    marks = []
    for path in sorted(Path(output_dir).glob(meta['recording_stem']+'_*_intervals.csv')):
        tail = path.name[len(meta['recording_stem'])+1:]
        if sidecars and not tail.startswith(('restored_review_', 'batch_first_half_')):
            continue
        table = pd.read_csv(path, keep_default_na=False)
        required = {'preprocessing_id', 'label', 'recording_start_s', 'recording_end_s'}
        if not required.issubset(table.columns):
            continue  # Legacy raw-based reviews cannot be placed on this preprocessing.
        for row in table.to_dict('records'):
            if row['preprocessing_id'] != meta['preprocessing_id'] or str(row['label']).startswith('BAD_auto_'):
                continue
            scope = tuple(c for c in str(row.get('affected_channels', 'AF7|AF8')).split('|') if c in channels)
            if not scope:
                continue
            left, right = float(row['recording_start_s']), float(row['recording_end_s'])
            if np.isfinite(left) and np.isfinite(right) and right >= left:
                marks.append((left, right, str(row['label']), scope))
    return sorted(set(marks))


def export_full_recording_pdf(data, output_dir, channels, page_seconds=3., scale_uv=200.):
    """Plot every saved selected sample, including unannotated and rejected sections.

    Pages follow each continuous span in order, with original elapsed recording
    seconds. No lines bridge timing gaps, missing samples are blank, and manual
    marks are gathered from all matching interval CSVs rather than just the open GUI.
    """
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Patch
    import matplotlib.pyplot as plt
    import textwrap

    if not np.isfinite(page_seconds) or page_seconds <= 0:
        raise ValueError('PDF page duration must be positive and finite.')
    if not np.isfinite(scale_uv) or scale_uv <= 0:
        raise ValueError('PDF scale must be positive and finite.')
    seconds = data['times']
    if not len(seconds):
        raise ValueError('No saved preprocessed samples to export.')
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    meta = data['metadata']
    suffix = '_'.join(channels)
    path = output_dir / (f"{meta['recording_stem']}_{suffix}_processed_"
                         f"{meta['preprocessing_id'][:12]}_full_annotated_eeg.pdf")
    marks = recording_pdf_annotations(data, output_dir, channels)
    pages = []
    for span_number, (a, b) in enumerate(spans_for_times(seconds), 1):
        left = a
        while left < b:
            right = min(b, max(left+1, int(np.searchsorted(seconds, seconds[left]+page_seconds))))
            pages.append((span_number, left, right))
            left = right
    labels = sorted({label for _, _, label, _ in marks if not label.startswith('BAD_auto_')})
    palette = plt.get_cmap('tab20')
    colors = {label: palette(i % 20) for i, label in enumerate(labels)}
    with PdfPages(path) as pdf:
        pdf.infodict()['Title'] = f"{meta['recording_stem']} - full annotated preprocessed EEG"
        for number, (span_number, left, right) in enumerate(pages, 1):
            begin = float(seconds[left])
            end = float(seconds[right]) if right < len(seconds) and seconds[right]-seconds[right-1] <= 3.5/FS else float(seconds[right-1]+1/FS)
            visible = [m for m in marks if m[0] < end and m[1] >= begin]
            legend_entries = sorted({(label, scope) for _, _, label, scope in visible})
            handles = [Patch(facecolor=colors[label], alpha=.35,
                       label=textwrap.fill(f'{label} ({", ".join(scope)})', 65))
                       for label, scope in legend_entries]
            legend_height = max(.65, .36*len(handles))
            height = 6.4 + legend_height
            fig, axes = plt.subplots(len(channels), 1, sharex=True,
                                     figsize=(12, height), squeeze=False)
            axes = axes.ravel()
            for channel, ax in zip(channels, axes):
                trace = data['filtered_uv'][left:right, preprocessing.CHANNELS.index(channel)]
                ax.plot(seconds[left:right], trace, lw=.65, color='#253545', rasterized=True)
                for onset, finish, label, scope in visible:
                    if channel not in scope:
                        continue
                    start, stop = max(begin, onset), min(end, finish)
                    ax.axvspan(start, stop, color=colors[label], alpha=.25)
                    ax.axvline(start, color=colors[label], lw=.8, ls='--')
                # Fixed minimum range preserves amplitudes; expand to show spikes in full.
                finite = np.abs(trace[np.isfinite(trace)])
                extent = max(scale_uv, 1.05*float(finite.max())) if len(finite) else scale_uv
                ax.set(ylim=(-extent, extent), xlim=(begin, end), ylabel=f'{channel} (µV)')
                ax.grid(alpha=.2)
            axes[-1].set_xlabel('Original recording elapsed time (seconds)')
            fig.suptitle(f"sub{meta['subject_id']} | {meta['phase']} | Full preprocessed EEG",
                         fontsize=14, fontweight='bold', y=1-.2/height)
            fig.text(.10, 1-.55/height, f"Page {number}/{len(pages)} | Span {span_number} | {begin:.3f}-{end:.3f} s", fontsize=10)
            fig.text(.10, 1-.80/height, f"Selection: {meta['selection']} | Source: {meta['recording']}", fontsize=9)
            fig.subplots_adjust(top=1-1.1/height, bottom=(legend_height+.65)/height,
                                left=.10, right=.97, hspace=.25)
            if handles:
                fig.legend(handles=handles, loc='lower left', bbox_to_anchor=(.10, .45/height),
                           fontsize=8, frameon=False)
            else:
                fig.text(.10, .75/height, 'No saved annotations in this interval.', fontsize=9)
            fig.text(.10, .20/height,
                     'All saved samples shown. Timing gaps and missing values remain blank; unmarked sections may be unreviewed.', fontsize=8)
            pdf.savefig(fig)
            plt.close(fig)
    return path

def load_span_review_csv(path, identity, span_times, channels):
    """Recover editable marks from source elapsed coordinates when FIF is missing."""
    table = pd.read_csv(path, keep_default_na=False)
    required = {'preprocessing_id', 'label', 'affected_channels',
                'recording_start_s', 'recording_end_s'}
    if not required.issubset(table.columns) or not table.preprocessing_id.eq(identity).all():
        raise ValueError(f'{path}: cannot verify this span review against the current waveform')
    for row in table.itertuples(index=False):
        if str(row.label).startswith('BAD_auto_'):
            continue
        left = float(row.recording_start_s)
        last = float(row.recording_end_s) - 1 / FS
        affected = tuple(str(row.affected_channels).split('|'))
        if (not np.isfinite([left, last]).all()
                or left < span_times[0] - 1e-8 or last > span_times[-1] + 1e-8
                or last < left - 1e-8 or not set(affected).issubset(channels)):
            raise ValueError(f'{path}: invalid annotation time or channel scope')
        first = int(np.argmin(np.abs(span_times - left)))
        stop = int(np.argmin(np.abs(span_times - last))) + 1
        yield first / FS, (stop - first) / FS, row.label, affected, getattr(row, 'reviewer_note', '')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--subject', default='029')
    p.add_argument('--phase', default='pre_vr')
    p.add_argument('--input', type=Path, help='Saved _Preprocessed.npz, or its original CSV/ZIP path')
    p.add_argument('--channel', choices=['ALL','BOTH','AF7','AF8'], default='ALL')
    p.add_argument('--start', type=float, help=argparse.SUPPRESS)
    p.add_argument('--duration', type=float, help=argparse.SUPPRESS)
    p.add_argument('--scale-uv', type=float, default=200.)
    p.add_argument('--list-flags', action='store_true')
    p.add_argument('--audit-windows', type=Path)
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--export-pdf-only', action='store_true',
                   help='Export the full saved EEG with existing annotations without opening the viewer')
    p.add_argument('--pdf-page-seconds', type=float, default=3.,
                   help='Seconds of EEG per PDF page (default: 3)')
    p.add_argument('--output-dir', type=Path)
    args = p.parse_args()
    project = project_dir()
    if args.input and args.input.suffix.lower() == '.npz':
        bundle = args.input.expanduser().resolve()
    else:
        stem = args.input.stem if args.input else f'{args.subject.zfill(3)}_{args.phase}_eeg'
        sid, _ = preprocessing.recording_identity(Path(stem+'.csv'))
        bundle = project/'data'/'processed'/'eeg'/('sub'+sid)/(stem+'_Preprocessed.npz')
    if not bundle.is_file():
        p.error(f'Preprocessed EEG not found: {bundle}. Run EEG_Audit.py first.')
    data = preprocessing.load_preprocessed(bundle)
    meta = data['metadata']
    sid, phase = meta['subject_id'], meta['phase']
    source = Path(meta['recording'])
    seconds = data['times']
    channels = list(preprocessing.CHANNELS) if args.channel in ('ALL','BOTH') else [args.channel]
    if not np.isfinite(args.pdf_page_seconds) or args.pdf_page_seconds <= 0:
        p.error('--pdf-page-seconds must be positive and finite.')
    if not np.isfinite(args.scale_uv) or args.scale_uv <= 0:
        p.error('--scale-uv must be positive and finite.')
    output = args.output_dir or project/'outputs'/'eeg'/'manual_annotations'/('sub'+sid)
    if args.export_pdf_only:
        pdf = export_full_recording_pdf(data, output, channels, args.pdf_page_seconds, args.scale_uv)
        print('Saved full annotated EEG PDF:', pdf)
        return
    if args.list_flags:
        print_audit_flags(project, source, args.channel, args.audit_windows)
        return
    spans = [tuple(map(int, pair)) for pair in data['spans']]
    if not spans:
        p.error('No saved preprocessed samples to review.')
    # MNE uses a regular sample clock. Preserve missing time as blank NaN
    # slots, and retain offsets for mapping annotations back to source rows.
    blocks = []
    cursor = 0
    review_span = 0
    for a, b in spans:
        offset = max(cursor, round(float(seconds[a]) * FS))
        cursor = offset + b - a
        if b - a >= preprocessing.WINDOW_LENGTH:
            review_span += 1
            number = review_span
        else:
            number = None
        blocks.append((a, b, offset, number))
    size = max(cursor, round(meta['original_duration_s'] * FS))
    print(f"Full recording: 0–{meta['original_duration_s']:.3f} original seconds")
    if args.dry_run:
        print('Dry run successful. Source:', bundle)
        return
    values = np.full((len(channels), size), np.nan)
    indices = [preprocessing.CHANNELS.index(channel) for channel in channels]
    for a, b, offset, _ in blocks:
        values[:, offset:offset+b-a] = data['filtered_uv'][a:b, indices].T * 1e-6
    raw = mne.io.RawArray(values, mne.create_info(channels, FS, 'eeg'), verbose=False)
    suffix = 'AF7_AF8' if len(channels) == 2 else channels[0]
    annotations = mne.Annotations(onset=[], duration=[], description=[])
    saved_spans = []
    for a, b, offset, number in blocks:
        if number is None:
            continue
        stem = f"{meta['recording_stem']}_{suffix}_processed_{meta['preprocessing_id'][:12]}_span{number}"
        fif_path = output / (stem + '-annot.fif')
        csv_path = output / (stem + '_intervals.csv')
        previous = mne.read_annotations(fif_path) if fif_path.is_file() else None
        if previous is not None:
            for entry, scope in zip(previous, previous.ch_names):
                if not str(entry['description']).startswith('BAD_auto_'):
                    annotations.append(entry['onset'] + offset / FS, entry['duration'],
                                       entry['description'], ch_names=[scope])
        recovered_notes = {}
        if previous is None and csv_path.is_file():
            for onset, duration, label, scope, note in load_span_review_csv(
                    csv_path, meta['preprocessing_id'], seconds[a:b], channels):
                annotations.append(onset + offset/FS, duration, label, ch_names=[scope])
                recovered_notes[(label, round(onset, 6), round(onset + duration, 6))] = note
            print(f"Loaded annotations from {csv_path.name}")
        saved_spans.append((a, b, offset, number, fif_path, csv_path, recovered_notes))

    batch_label = 'BAD_first_half_batch'
    overlay_labels = {batch_label}
    for left, right, label, scope in recording_pdf_annotations(data, output, channels, sidecars=True):
        # Use original elapsed bounds so the batch mark ends at the global midpoint.
        overlay = label if label == batch_label else f'{label} [restored]'
        overlay_labels.add(overlay)
        annotations.append(left, right-left, overlay, ch_names=[scope])
    raw.set_annotations(annotations)
    print('Press A and add BAD_blink, BAD_muscle or REVIEW_uncertain intervals.')
    mne.viz.set_browser_backend('matplotlib')
    raw.plot(start=0., duration=size/FS, n_channels=len(channels),
             scalings={'eeg':args.scale_uv*1e-6}, remove_dc=False, block=True,
             title=source.name+' | preprocessed | '+suffix)
    output.mkdir(parents=True, exist_ok=True)
    reviewed = raw.annotations
    columns = ['subject','recording','channel_scope','span_number','label','affected_channels',
        'display_start_s','display_end_s','recording_start_s','recording_end_s',
        'recording_start_timestamp','recording_end_timestamp','duration_s','reviewer_note',
        'preprocessing_id','pipeline_version']
    for a, b, offset, number, fif_path, csv_path, recovered_notes in saved_spans:
        local = mne.Annotations(onset=[], duration=[], description=[])
        rows = []
        notes = recovered_notes.copy()
        if csv_path.exists():
            previous = pd.read_csv(csv_path, keep_default_na=False)
            if {'label', 'display_start_s', 'display_end_s', 'reviewer_note'}.issubset(previous.columns):
                notes.update({(r.label, round(float(r.display_start_s), 6),
                               round(float(r.display_end_s), 6)): r.reviewer_note
                              for r in previous.itertuples()})
        for entry, scope in zip(reviewed, reviewed.ch_names):
            label = entry['description']
            if label in overlay_labels or label.startswith('BAD_auto_'):
                continue
            start = max(0., entry['onset'] - offset/FS)
            end = min((b-a)/FS, entry['onset'] + entry['duration'] - offset/FS)
            if start >= end:
                continue
            scope = scope or (tuple(channels) if len(channels) == 1 else ())
            local.append(start, end-start, label, ch_names=[scope])
            left = a + int(np.floor(start*FS + 1e-8))
            stop = min(b, max(left+1, a + int(np.ceil(end*FS - 1e-8))))
            rows.append({
                'subject':'sub'+sid,'recording':meta['recording'],'channel_scope':args.channel,
                'span_number':number,'label':label,'affected_channels':'|'.join(scope or channels),
                'display_start_s':start,'display_end_s':end,
                'recording_start_s':float(seconds[left]),'recording_end_s':float(seconds[stop-1]+1/FS),
                'recording_start_timestamp':str(data['timestamps'][left]),
                'recording_end_timestamp':str(data['timestamps'][stop-1]),
                'duration_s':end-start,
                'reviewer_note':notes.get((label, round(start, 6), round(end, 6)), ''),
                'preprocessing_id':meta['preprocessing_id'],'pipeline_version':preprocessing.VERSION})
        local.save(fif_path, overwrite=True)
        pd.DataFrame(rows, columns=columns).to_csv(csv_path, index=False)
    pdf = export_full_recording_pdf(data, output, channels, args.pdf_page_seconds, args.scale_uv)
    print('Saved full annotated EEG PDF:', pdf)
    print('Saved manual intervals in:', output)
    print('Run run_reviewed_eeg.py to apply matching BAD_ intervals.')


if __name__ == '__main__':
    main()

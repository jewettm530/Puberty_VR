#!/usr/bin/env python3
"""Recalculate selected, manually annotated EEG and its downstream associations."""
from pathlib import Path
import argparse
import csv
from datetime import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from eeg_selection import load_selection

PROJECT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-associations',action='store_true')
    parser.add_argument('--skip-noise-plots',action='store_true')
    parser.add_argument('--tiff',action='store_true',help='Also regenerate the large combined TIFF figures')
    args=parser.parse_args()
    from screen_eeg import update_analysis_selection
    report = PROJECT / 'outputs/eeg/audit/EEG_Usability_Report.txt'
    digest = hashlib.sha256(report.read_bytes()).hexdigest()
    settings = json.loads((PROJECT / 'outputs/eeg/screening/screening_settings.json').read_text())
    offset = str(settings['raw_offset_uv'])
    archive = PROJECT / 'outputs/eeg/archive'
    archive.mkdir(parents=True, exist_ok=True)
    backup = archive / ('eeg_previous_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    env = {**os.environ, 'MPLBACKEND': 'Agg'}

    def run(root, script, *options):
        subprocess.run([sys.executable, str(root / 'scripts' / script), *options],
                       cwd=root, env=env, check=True)

    with TemporaryDirectory(prefix='.eeg_staging_', dir=archive) as temporary:
        stage = Path(temporary)
        shutil.copytree(PROJECT / 'scripts', stage / 'scripts',
                        ignore=shutil.ignore_patterns('__pycache__'))
        for name in ('data/raw', 'outputs/eeg/audit', 'outputs/eeg/screening',
                     'outputs/eeg/manual_annotations'):
            link = stage / name
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(PROJECT / name, target_is_directory=True)

        for name in (
            'data/metadata/eeg_analysis_selection.csv',
            'data/analysis_data/eeg/eeg_file_summary_long.csv',
            'data/analysis_data/eeg/eeg_file_summary_wide.csv',
        ):
            source = PROJECT / name
            if source.is_file():
                target = stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
        processed = 'data/processed/eeg'
        if (PROJECT / processed).is_dir():
            shutil.copytree(PROJECT / processed, stage / processed)

        update_analysis_selection(stage)
        load_selection(stage)
        run(stage, 'eeg/calculate_reviewed_eeg.py', '--raw-offset-uv', offset,
            '--skip-review-figures',
            '--preprocessing-figures' if args.tiff else '--no-preprocessing-figures')
        run(stage, 'eeg/process_all_eeg.py')
        with (stage / 'data/analysis_data/eeg/eeg_batch_processing_report.csv').open(newline='') as stream:
            failed = [row for row in csv.DictReader(stream) if row['processing_status'] == 'FAILED' or row['summary_status'] == 'ERROR']
        if failed:
            raise RuntimeError(f'{len(failed)} EEG recordings failed processing; previous outputs are still current.')
        run(stage, 'eeg/report_reviewed_eeg.py')
        run(stage, 'eeg/eeg_phase_report.py')
        if not args.skip_noise_plots:
            run(stage, 'eeg/plot_eeg_noise_comparison.py', '--raw-offset-uv', offset)
        if hashlib.sha256(report.read_bytes()).hexdigest() != digest:
            raise RuntimeError('The usability report changed during calculation processing')

        targets = [
            'outputs/eeg/bandpower', 'outputs/eeg/calculation_qc',
            'outputs/eeg/reviewed_analysis', 'outputs/eeg/phase_report',
            'outputs/eeg/noise_comparison', 'data/analysis_data/eeg', processed,
            'data/metadata/eeg_analysis_selection.csv',
            'data/metadata/eeg_analysis_selection_source.json',
        ]
        # Published path references must survive removal of the staging directory.
        for directory in ('outputs/eeg', 'data/analysis_data/eeg'):
            for relative in targets:
                if not relative.startswith(directory):
                    continue
                for path in (stage / relative).rglob('*'):
                    if path.suffix in {'.csv', '.json', '.txt'}:
                        text = path.read_text(encoding='utf-8')
                        if str(stage) in text:
                            path.write_text(text.replace(str(stage), str(PROJECT)), encoding='utf-8')

        archived, published = [], []
        try:
            for relative in targets:
                current = PROJECT / relative
                staged = stage / relative
                if current.exists():
                    destination = backup / relative
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    current.rename(destination)
                    archived.append(relative)
                if staged.exists():
                    current.parent.mkdir(parents=True, exist_ok=True)
                    staged.rename(current)
                    published.append(relative)
        except BaseException:
            for relative in reversed(published):
                (PROJECT / relative).rename(stage / relative)
            for relative in reversed(archived):
                (backup / relative).rename(PROJECT / relative)
            raise

    print('Published reviewed EEG calculations. Archive location:', backup)
    if not args.skip_associations:
        run(PROJECT, 'multimodal/multimodal_associations.py')
        run(PROJECT, 'multimodal/plot_poster_associations.py')


if __name__=='__main__':main()

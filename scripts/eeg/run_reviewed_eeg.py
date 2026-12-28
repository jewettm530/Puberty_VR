#!/usr/bin/env python3
"""Recalculate selected, manually annotated EEG and its downstream associations."""
from pathlib import Path
import argparse
from datetime import datetime
import hashlib
import json
import os
import shutil
import subprocess
import sys
from eeg_selection import load_selection

PROJECT=Path(__file__).resolve().parents[2]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--skip-associations',action='store_true')
    parser.add_argument('--skip-noise-plots',action='store_true')
    parser.add_argument('--tiff',action='store_true',help='Also regenerate the large combined TIFF figures')
    args=parser.parse_args()
    from screen_eeg import update_analysis_selection
    update_analysis_selection(PROJECT)
    load_selection(PROJECT)
    report=PROJECT/'outputs/eeg/audit/EEG_Usability_Report.txt'
    digest=hashlib.sha256(report.read_bytes()).hexdigest()
    settings = json.loads((PROJECT/'outputs/eeg/screening/screening_settings.json').read_text())
    offset = str(settings['raw_offset_uv'])
    backup=PROJECT/'outputs'/'eeg'/'archive'/('eeg_previous_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f'))
    backup.mkdir(parents=True)
    # Move previous active calculations away from readers; preserve raw data,
    # preprocessing datasets, manual annotations and the supplied report.
    targets=['outputs/eeg/bandpower','outputs/eeg/noise_comparison','outputs/eeg/calculation_qc',
             'outputs/eeg/reviewed_analysis','data/analysis_data/eeg']
    if not args.skip_associations:
        targets+=['outputs/multimodal/associations']
    for relative in targets:
        source=PROJECT/relative
        if source.exists():
            destination=backup/relative
            destination.parent.mkdir(parents=True,exist_ok=True)
            shutil.move(str(source),destination)
    # Raw-file inventories describe presence, not analysis eligibility. Preserve
    # them for the project's inventory/multimodal metadata stage.
    for name in ('eeg_file_summary_long.csv','eeg_file_summary_wide.csv'):
        source=backup/'data/analysis_data/eeg'/name
        if source.is_file():
            target=PROJECT/'data/analysis_data/eeg'/name
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(source,target)
    env={**os.environ,'MPLBACKEND':'Agg'}
    def run(script,*options):
        subprocess.run([sys.executable,str(PROJECT/'scripts'/script),*options],cwd=PROJECT,env=env,check=True)
    run('eeg/calculate_reviewed_eeg.py','--raw-offset-uv',offset,'--skip-review-figures',*(['--preprocessing-figures'] if args.tiff else ['--no-preprocessing-figures']))
    run('eeg/process_all_eeg.py')
    run('eeg/report_reviewed_eeg.py')
    run('eeg/eeg_phase_report.py')
    if not args.skip_noise_plots:run('eeg/plot_eeg_noise_comparison.py', '--raw-offset-uv', offset)
    if not args.skip_associations:
        run('multimodal/multimodal_associations.py')
        run('multimodal/plot_poster_associations.py')
    if hashlib.sha256(report.read_bytes()).hexdigest()!=digest:
        raise RuntimeError('The pre-annotation usability report changed during calculation processing')
    print('Completed reviewed EEG calculations. Prior outputs preserved at:',backup)


if __name__=='__main__':main()

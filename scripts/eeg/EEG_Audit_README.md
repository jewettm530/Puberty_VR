# EEG screening, manual review, and calculations

## Screen and prepare recordings for review

From the project root, run:

```bash
python3 scripts/eeg/EEG_Audit.py
```

Open `outputs/eeg/audit/EEG_Usability_Report.txt`. This stage reads raw EEG and prepares waveform bundles in `data/processed/eeg/`. It performs timing and quality checks without reading manual annotations, applying manual subject exclusions, or calculating spectral power. The candidate screen requires at least five paired AF7/AF8 windows and at least 50% paired retention in each recording. For pre/post eligibility, both phases must pass. The report also lists separately screened baseline/recovery candidates.

Baseline recordings from subject 039 onward, inclusive, use the second half of elapsed acquisition time. Earlier baselines and all other phases use the full recording. Original elapsed times stay visible in the viewer.

## Annotate candidates

```bash
python3 scripts/eeg/EEG_Manual_Review.py --subject 039 --phase baseline
python3 scripts/eeg/EEG_Manual_Review.py --subject 039 --phase pre_vr
```

Review AF7 and AF8 in every complete continuous span. Each viewer visit opens a single span. Use `--start` to select another span. Save the review even when there are no BAD intervals. A saved review is tied to the source samples, crop and preprocessing settings. Rerun the screen and reannotate recordings with changed crops, including pre/post recordings previously cropped for 039–052 and baselines newly cropped from 039 onward. The viewer gives original elapsed coordinates. Existing review files with a different identity remain on disk for reference. Use `--export-pdf-only` for full retained waveform PDFs at three seconds per page.

## Calculate and report reviewed EEG

```bash
python3 scripts/eeg/run_reviewed_eeg.py --skip-associations
```

This stage uses the latest saved screen and applies the manual exclusion list (029, 035 and 045) in the calculation selection. It uses matching saved AF7/AF8 reviews for complete spans. A two-second epoch overlapping a human `BAD_` interval is excluded for the annotated channel(s). `BAD_auto_` and automatic artifact warnings do not exclude calculation epochs. Invalid timestamps or incomplete/nonfinite samples cannot supply valid spectra. Calculations use the eligible waveform and records the annotations refer to. Baseline and recovery contribute where they pass screening, are within the selected subject cohort and have matching reviews.

The fixed Welch window is two seconds (512 samples at 256 Hz), with a one-second step, periodic Hann, 1024-point FFT and the existing notch and PSD display conventions. Theta is **4–7 Hz**, alpha **8–13 Hz** and beta **13–30 Hz**, with inclusive endpoints. Compute log10 of mean linear band power. Compute **ln(β/α)** from mean linear beta and alpha. For frontal endpoints, average the two channel means in linear space first. Both channels must contribute. Phase contrasts subtract the same transformed endpoint in the earlier phase from the later phase.

- `outputs/eeg/screening/` contains annotation-independent QC and candidate decisions.
- `outputs/eeg/calculation_qc/` contains calculation QC and reviewed diagnostics.
- `outputs/eeg/bandpower/` contains reviewed PSDs, spectrograms and power exports. The legacy result matrix now stores ln(β/α) in its beta/alpha row.
- `outputs/eeg/reviewed_analysis/` contains review coverage, errors and paired results.
- `outputs/eeg/phase_report/EEG_Phase_Power_Report.txt` contains four phases and anticipation, acute and recovery contrasts. Missing or unreviewed entries show N/A.
- `data/analysis_data/eeg/` contains reviewed phase and paired-cohort tables for downstream jobs.

For a full refresh after review, use `python3 scripts/run_all_analyses.py`. Older EEG, multimodal and poster results should be regenerated before use with these definitions.

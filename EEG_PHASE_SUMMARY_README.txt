EEG PHASE REPORT: OVERALL SUBJECT SUMMARY

The overall summary is included in this complete source update. Merge all
files into the existing Puberty_VR project root. See
INSTALL_COMPLETE_REPORT_UPDATE.txt for the installation and review sequence.

REGENERATE WITH YOUR CURRENT ANNOTATIONS
    python3 scripts/eeg/run_reviewed_eeg.py

If the reviewed EEG calculations have already been refreshed, regenerate only
this text report with:
    python3 scripts/eeg/eeg_phase_report.py

Both workflows replace:
    outputs/eeg/phase_report/EEG_Phase_Power_Report.txt
The report-only command reads the current calculated table:
    data/analysis_data/eeg/eeg_reviewed_phase_bandpower_long.csv
Run the full reviewed EEG command after changing annotations to refresh this
input first. No participant data are bundled with this patch.

WHAT IS ADDED
An OVERALL SUMMARY section before the existing subject-level tables, with:
- Frontal AF7/AF8, AF7, and AF8 summary tables.
- The same four phases and three within-subject contrasts.
- Alpha log10, beta log10, ln(beta/alpha), and theta log10 columns.
- Each cell reports mean (sample SD); n = contributing subjects.

Subjects have equal weight, regardless of their accepted window count.
First calculate each subject's transformed phase values and paired contrasts;
then calculate means and sample SDs across subjects. Summary values use full
precision, before rounding the displayed subject tables.

N/A and nonfinite values do not enter the mean, SD, or n. Zero is a valid logged
value and is included. A contrast contributes only when both source phases are
available for the same subject. The sample size may differ between phases,
contrasts, channels, and individual measures. SD is N/A for fewer than two
subjects; all values are N/A when n=0. Check the displayed n before comparing
phase-level cohort means: their subject sets can differ.

The December 16 review-only rules continue to apply. Unreviewed baseline and
recovery remain N/A and do not contribute to a summary. This patch does not
restore the earlier provisional calculations or alter EEG bands, cropping,
selection, exclusions, transformations, or the current calculation pipeline.
These are descriptive summaries; no statistical significance is claimed.

TESTS
    python3 -m unittest discover -s tests -p test_eeg_phase_summary.py

SOURCE CHECK
The December 16 GitHub main comparison was commit
d7aba331caa756cbfb73511b55c12080ba555aa8. The supplied archive contains a newer
phase summary and reviewed EEG changes. These are preserved in this update.

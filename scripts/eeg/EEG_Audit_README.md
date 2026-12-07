# EEG processing and audit

Run from the Puberty_VR project root.

```bash
python3 scripts/eeg/EEG_Audit.py
python3 scripts/eeg/process_all_eeg.py
python3 scripts/eeg/summarize_eeg.py
```

The master runner also calls these stages in order. Preprocessing owns the
sample selection, filtering, epoch rejection and spectral computations. Audit
uses those saved results. The collector aggregates existing spectral tables.

## Selection and fixed spectral settings

- Subjects 039 through 052, inclusive, use the second half of **each EEG
  recording**. The midpoint is half the original elapsed acquisition duration.
  Selection happens before filtering or epoch construction. Every phase,
  including baseline, pre-VR, post-VR and recovery, uses this rule.
- All other subjects use their complete recording.
- Original recording seconds, timestamps and CSV row positions are preserved.
- Sampling remains nominal 256 Hz, as in the supplied project.
- Welch uses a fixed 512-sample (2-second) periodic Hann taper, the original
  1024-point FFT and detrend=False with density scaling. The FFT is zero-padded
  from 512 samples and frequency bins are 0.25 Hz apart.
  Consecutive epochs start one second apart (50% overlap).
- Each accepted epoch contributes its periodogram to the arithmetic mean PSD.
  Averaging these identically tapered periodograms is the Welch estimate.
- At least one complete 512-sample epoch is required. Short recordings, short
  selected halves and short contiguous spans never use a smaller window.
  Trailing incomplete epochs are omitted.
- Filtering is the existing zero-phase 60 Hz notch, applied once to finite
  contiguous selected spans. Missing samples and timing gaps remain explicit.
- The original source offset is retained in spectral calculations. The signed
  offset-corrected samples are used for amplitude checks and manual review.
  The existing band edges are retained at theta 4–8, alpha 8–13, beta 13–30,
  gamma 30–45 and whole 4–45 Hz. Band power integrates PSD in µV²/Hz and has
  units µV². The stored log transform is log10(mean band power).
- The time-frequency PNG contains the accepted 2-second epoch PSDs for all available RAW channels.
  Each time cell is located at the epoch start and uses a one-second display
  width. Each estimate includes two seconds of data. Rejected epochs and
  missing spans are blank. Each colorbar uses its original automatic per-channel range.

## Voltage units and manual artifact exclusions

The Muse/Mind Monitor RAW values are treated as microvolts, with the 725 µV
offset documented in the previous viewer. Subtracting that fixed acquisition
offset yields signed voltage. Both the offset-corrected input and filtered
waveform are checked against -200 to +200 µV for audit warnings only.
Crossing that threshold does not exclude a window. Only matching human BAD_
annotations exclude artifacts; REVIEW_ labels remain notes.

Confirm this acquisition convention against your recordings. For already
signed µV exports, run:

```bash
python3 scripts/eeg/EEG_Audit.py --raw-offset-uv 0
```

The same setting is available to preprocessing and the notch comparison.
The amplitude setting is --amplitude-limit-uv and defaults to 200. Data in
volts must be converted to µV before this pipeline.

Flatlines, long constant runs and native Muse boundary values are also audit
warnings only. The boundary heuristic is used only with the 725 µV offset.
The epoch table records these in warning_reasons; amplitude_warning identifies
threshold crossings. The legacy amplitude_rejected field is always false.
The automatic_pass field now means technical data availability/timing only;
hard_pass additionally applies your manual BAD_ exclusions.
Finite, correctly timed, complete two-second windows are still required: missing
samples, unavailable filtering and invalid timing have no valid PSD. Recording
gaps and incomplete terminal windows are not interpolated or shortened.

## Saved outputs

For every eligible recording:

- data/processed/eeg/sub###/<recording>_Preprocessed.npz
  contains selected offset-corrected input, filtered EEG, original elapsed
  times, source timestamps, source row positions, spans and configuration.
  The sample timeline remains intact after rejection.
- The adjacent <recording>_Preprocessed_WindowQC.csv contains every complete
  frontal channel epoch, its amplitude extrema, rejection reasons and acceptance.
- outputs/eeg/bandpower/sub_###/<recording>_PSD.csv contains mean accepted PSD
  by channel and frequency, in µV²/Hz, with accepted epoch counts.
- <recording>_FrontalLogPower.csv retains the six frontal band rows and adds
  selection and processing identity. A channel with no retained epochs has
  missing power and n_windows=0.
- <recording>_Result.csv retains the whitespace-delimited six ratio rows,
  with all available RAW channels in their original CSV column order.
- <recording>_WindowQC.csv duplicates the epoch ledger beside the spectra.
- <recording>_Processing.json records settings, crop boundaries, units,
  preprocessing identity, applied manual intervals and analysis identity.
- <recording>_PSD.png restores the original 2-by-4 figure. Top row is raw EEG
  PSD (all RAW channels overlaid), notch-filtered EEG PSD, movement PSD and
  movement magnitude. Bottom row is one spectrogram per RAW channel in CSV
  column order. TP9, AF7, AF8, TP10 and AUX are retained when available.
  A plain audit run exports this figure automatically. The frontal after-notch
  curves match _PSD.csv. Each channel uses its accepted epochs.
- <recording>_Spectrogram.png is exported by a plain audit run.
- The --preprocessing-figures option retains the supplied default of enabling
  a TIFF export. The TIFF shows the same original eight-panel diagnostic layout.
  Use --no-preprocessing-figures to omit TIFF files.

Audit continues to write its recording, epoch, review-priority, threshold,
candidate-power and pre/post comparison reports under outputs/eeg/audit/.
It also writes an audit overview per recording and optional review galleries.

Primary audit powers and collected band powers use the same accepted
epochs per channel. The compatibility strict results use the same acceptance
mask; diagnostic warnings never remove windows. BOTH/paired estimates require AF7 and AF8 to pass in the same
epoch. Pooled beta/alpha is the ratio of mean powers. The legacy ratio
matrix stores the mean of epoch ratios.

Do not sum overlapping epoch durations as independent data. Unique retained
coverage is available in the audit summaries. Participants remain the unit
for inferential tests.

## Manual review after preprocessing

Run the audit first, then open the saved dataset:

```bash
python3 scripts/eeg/EEG_Manual_Review.py --subject 039 --phase pre_vr
```

The reviewer reads the saved NPZ and epoch ledger. It shows the filtered
voltage and your saved human annotations. Press A to mark BAD_blink, BAD_muscle,
BAD_contact or a custom BAD_ label. REVIEW_ labels are notes.

For one channel use --channel AF7 or --channel AF8. With BOTH or ALL, GUI
annotations apply to both loaded frontal channels. Close the window to save
FIF and interval CSV files, then regenerate a `*_full_annotated_eeg.pdf`.
This PDF includes every saved preprocessed sample across all continuous spans,
including unannotated sections, in consecutive 3-second pages. It overlays
matching saved annotations from all spans in the output folder, respecting
channel scope. The time axis is original recording seconds; missing samples
remain blank. Subjects 039-052 have only their selected eyes-open half saved.

To regenerate a full PDF using existing saved reviews without opening MNE:

```bash
python3 scripts/eeg/EEG_Manual_Review.py --subject 039 --phase pre_vr --export-pdf-only
```

Use `--pdf-page-seconds 20` to change the page duration. `--start` selects only
the GUI span and does not restrict PDF coverage. Unmarked sections can be
unreviewed. Earlier `*_annotated_traces.pdf` exports contain annotation excerpts.

Rerun the audit and collector after review to exclude every epoch overlapping
a matching human BAD_ interval. Old BAD_auto_ labels are ignored, are not shown
in the viewer or PDF, and are dropped when that review is saved again.
The source/settings preprocessing identity remains compatible with version 4.2
because saved waveform processing did not change. Existing matching manual
annotations remain valid. The analysis identity and export version change,
so rerun the audit and collector to replace older automatically filtered powers.

The preprocessing ID binds annotations to the source samples, selected
period and preprocessing settings. The analysis ID also includes the applied
human exclusions. Recording approvals revert to PENDING if that analysis ID
changes. Existing reviewer notes are retained.

Legacy raw-based reviews and annotations from another preprocessing ID are
listed as ignored_annotation_files in metadata. Review the saved current
preprocessing before making new labels. Their different coordinate systems
are not mapped silently.

## Updating an existing project

Replace all EEG Python files from this update together and rerun the audit and
collector before using old cohort tables. Older exports fail the collector's
pipeline-version check. Existing raw-based annotation files are retained as
review records. Check affected old figures and reports when regenerating.

Dependencies are numpy, pandas, scipy and matplotlib. Install mne for manual
review. The scripts archive contains code only, so regression checks use
synthetic CSV/ZIP recordings. Run the included checks with:

```bash
MPLBACKEND=Agg python3 -m unittest discover -s tests -v
```

## Matched pre/post usability report

`EEG_Usability_Report.txt` lists only subjects with passing pre_vr AND post_vr
recordings. Each phase must have preprocessing status COMPLETED, audit status
AUDITED, at least 50% paired AF7/AF8 audit-quality window retention and at least five paired
passing 2-second windows. Baseline, recovery, unmatched and failing recordings
are omitted from this text report and retained in the full audit CSVs. The
report counts matched subjects and details only their passing pre/post files.
Candidates remain provisional until human review. Automatic artifact flags participate in this report-only quality screen;
they do not change the manual-only artifact policy for spectral calculations.

To regenerate only the report from existing audit outputs:

```bash
python3 scripts/eeg/summarize_eeg.py --usability-only
```

Usability quality screen versus calculation acceptance

The report computes paired AF7/AF8 quality retention from the window-level
audit, not from calculation acceptance totals. For report screening only, a
window must have valid data, no manual BAD_ exclusion, and no amplitude,
flatline, constant-run or boundary flag in either channel. Each phase must
retain at least 50% of paired positions and at least five paired windows.
Both phases must finish preprocessing and audit. Missing/incomplete or stale
window QC cannot establish a passing recording. Additional soft spectral
warnings are descriptive and do not enter the original hard-quality screen.

This report does not modify any annotations, window acceptance CSVs, PSD or
band-power tables. Those calculations still exclude artifacts only via human
BAD_ marks, while invalid/missing data cannot supply a valid PSD.

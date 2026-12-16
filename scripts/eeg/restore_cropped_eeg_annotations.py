#!/usr/bin/env python3
"""Restore saved annotations whose former half-crop identity can be verified."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np
import pandas as pd

import preprocessing as prep

FIELDS = ("preprocessing_id", "label", "affected_channels", "recording_start_s",
          "recording_end_s", "reviewer_note", "restored_from")


def former_identities(meta, raw):
    """Rebuild the identity of known half-crop variants using the same raw source."""
    times = raw["times"]
    base = {k: v for k, v in meta.items() if k not in {
        "preprocessing_id", "artifact_exclusion_policy", "automatic_flags_are_warnings",
        "stage", "manual_review_files", "ignored_annotation_files",
        "manual_bad_intervals", "analysis_id",
    }}

    def identity(settings):
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
        for key in ("eeg_raw", "times", "timestamps"):
            digest.update(raw[key].tobytes())
        return digest.hexdigest()

    base["version"] = prep.PREPROCESSING_ID_VERSION
    if identity(base) != meta["preprocessing_id"]:
        raise ValueError("current raw samples or settings do not match the waveform bundle")
    midpoint = meta["original_duration_s"] / 2
    first = int(np.searchsorted(times, midpoint, side="left"))
    retained = times[first:]
    if len(retained) < prep.WINDOW_LENGTH:
        return {}
    base.update(selection_cutoff_s=midpoint, analysis_start_s=float(retained[0]),
                selected_sample_rows=len(retained),
                timestamp_gaps=len(prep.identify_spans(retained, meta["gap_factor"]))-1)
    return {identity({**base, "selection": selection}): (float(retained[0]), meta["analysis_end_s"])
            for selection in ("second_half_eyes_open", "second_half_baseline")}


def restore(project, row, apply):
    sid, phase = row["subject"], row["phase"]
    source = project / row["source"]
    stem = Path(row["recording"]).stem
    folder = project / "outputs/eeg/manual_annotations" / sid
    paths = sorted(folder.glob(f"{stem}_*_intervals.csv"))
    if not paths:
        return 0
    bundle = project / "data/processed/eeg" / sid / f"{stem}_Preprocessed.npz"
    with np.load(bundle, allow_pickle=False) as stored:
        meta = json.loads(str(stored["metadata"]))
        times = stored["times"]
    if (meta["version"] != prep.VERSION or meta["selection_cutoff_s"] != 0
            or meta["preprocessing_id"] != row["preprocessing_id"]):
        raise ValueError("rebuild the full waveform with the current EEG audit")
    identity = meta["preprocessing_id"]
    midpoint = meta["original_duration_s"] / 2
    batch = folder / f"{stem}_batch_first_half_{identity[:12]}_intervals.csv"
    if batch.is_file():
        with batch.open(newline="") as stream:
            marks = list(csv.DictReader(stream))
        endpoints = ", ".join(f"{float(mark['recording_end_s']):.3f}" for mark in marks)
        fraction = 100 * np.count_nonzero(times < midpoint) / len(times)
        print(f"{sid} {phase}: batch ends at {endpoints} s, elapsed midpoint {midpoint:.3f} s, "
              f"{fraction:.1f}% of retained samples before midpoint")
        if len(marks) != 1 or not np.isclose(float(marks[0]["recording_end_s"]), midpoint, rtol=0, atol=1e-6):
            print(f"  Check this batch file: {batch}. Its endpoint differs from the intended midpoint.")

    old_files = []
    for path in paths:
        match = re.fullmatch(re.escape(stem)+r'_(?:AF7_AF8|AF7|AF8)_processed_([a-f0-9]{12})_span\d+_intervals\.csv', path.name)
        if match and match[1] != identity[:12]:
            old_files.append((path, match[1]))
    if not old_files:
        return 0
    former = former_identities(meta, prep.load_recording(source))
    restored = {}
    for path, prefix in old_files:
        table = pd.read_csv(path, keep_default_na=False)
        if table.empty:
            continue
        needed = set(FIELDS[:5])
        if not needed.issubset(table):
            print(f"  Skipping {path.name}: missing original elapsed coordinates or source identity")
            continue
        ids = table.preprocessing_id.unique()
        if len(ids) != 1 or ids[0] not in former or not ids[0].startswith(prefix):
            print(f"  Skipping {path.name}: could not verify former cropped waveform identity")
            continue
        start, end = former[ids[0]]
        for old in table.to_dict("records"):
            if old["label"].startswith("BAD_auto_") or old["label"] == "BAD_first_half_batch":
                continue
            left, right = float(old["recording_start_s"]), float(old["recording_end_s"])
            if not start <= left < right <= end or not set(old["affected_channels"].split("|")).issubset(prep.CHANNELS):
                print(f"  Skipping an interval outside the verified recording or channel scope in {path.name}")
                continue
            key = (old["label"], old["affected_channels"], left, right)
            restored.setdefault(key, dict(zip(FIELDS, (identity, *key, old.get("reviewer_note", ""), path.name))))
    if not restored:
        return 0
    destination = folder / f"{stem}_restored_review_{identity[:12]}_intervals.csv"
    if destination.exists():
        print(f"{sid} {phase}: restored sidecar already exists at {destination.name}")
        return 0
    print(f"{sid} {phase}: {len(restored)} verified old marks {'restored' if apply else 'ready to restore'}")
    if apply:
        with destination.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(restored.values())
    return len(restored)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Save verified old intervals in separate CSVs")
    args = parser.parse_args()
    project = Path(__file__).resolve().parents[2]
    audit = project / "outputs/eeg/screening/eeg_recording_qc.csv"
    if not audit.is_file():
        parser.error("Run EEG_Audit.py to build the current full waveforms first.")
    with audit.open(newline="") as stream:
        count = 0
        for row in csv.DictReader(stream):
            if row["preprocessing_status"] != "COMPLETED":
                continue
            try:
                count += restore(project, row, args.apply)
            except (ValueError, OSError, KeyError, TypeError, EOFError, BadZipFile) as exc:
                print(f"{row['subject']} {row['phase']}: skipped — {exc}")
    print(f"{count} verified old marks {'saved' if args.apply else 'found in preview'}.")


if __name__ == "__main__":
    main()
